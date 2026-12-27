import asyncio
import hashlib
import logging
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.routing import APIRoute
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_postgres import PGVectorStore
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from rag_api.auth import (
    AuthUnavailable,
    Identity,
    InvalidToken,
    build_authenticator,
)
from rag_api.auth.keys import validate_api_key
from rag_api.config import Settings, get_settings
from rag_api.database import AsyncSessionDB, SessionDB, engine_async
from rag_api.models.chat import CreateResponseRequest
from rag_api.models.db import Conversation, User
from rag_api.services.ai import (
    chat_model_general,
    chat_model_nano,
    embedding_model,
    generate_title,
)
from rag_api.services.chat import CHECKPOINT_SERDE, ChatSession, RAGAssistant
from rag_api.services.documents import DocumentService
from rag_api.services.indexing import IndexingService, seed_active_embedding_model
from rag_api.services.rate_limit import RateLimiterService
from rag_api.services.vector_store import open_vector_store

# ---------------------------------------------------------------------------
# RAGAssistant construction helper
# ---------------------------------------------------------------------------


def build_rag_assistant(
    *,
    vector_store: PGVectorStore,
    db_session_factory,
    chat_model: BaseChatModel | None = None,
    router_model: BaseChatModel | None = None,
    casual_chat_model: BaseChatModel | None = None,
    checkpointer=None,
    store=None,
    callback_handler=None,
    langfuse_client=None,
) -> RAGAssistant:
    """Single source of truth for constructing a RAGAssistant.

    Both prod (``lifespan``) and the e2e / evaluation test fixtures call this
    so their wiring cannot drift. Only the parameters that legitimately vary
    between environments are accepted; everything else is read from Settings.
    """
    settings = get_settings()
    return RAGAssistant(
        vector_store=vector_store,
        chat_model=chat_model or chat_model_general,
        db_session_factory=db_session_factory,
        checkpointer=checkpointer,
        store=store,
        callback_handler=callback_handler,
        score_threshold=settings.RAG_THRESHOLD_SCORE,
        assistant_name=settings.RAG_ASSISTANT_NAME,
        retrieval_k=settings.RAG_RETRIEVAL_K,
        bm25_min_score=settings.RAG_BM25_MIN_SCORE,
        dense_overfetch=settings.RAG_DENSE_OVERFETCH,
        final_k=settings.RAG_FINAL_K,
        langfuse_client=langfuse_client,
        router_model=router_model or chat_model_nano,
        casual_chat_model=casual_chat_model or chat_model_nano,
        router_prompt_name=settings.RAG_ROUTER_PROMPT_NAME,
        base_prompt_name=settings.RAG_BASE_PROMPT_NAME,
        context_prompt_name=settings.RAG_CONTEXT_PROMPT_NAME,
        message_window=settings.CONVERSATION_MESSAGE_WINDOW,
        active_context_max=settings.RAG_ACTIVE_CONTEXT_MAX
        or (2 * settings.RAG_FINAL_K),
        public_content_base_url=settings.PUBLIC_CONTENT_BASE_URL,
    )


# ---------------------------------------------------------------------------
# Lifespan function to set up resources on startup and clean up on shutdown
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: create the psycopg connection pool, set up LangGraph checkpoint tables,
    and wire the RAGAssistant onto app.state so all requests share one instance.
    Shutdown: drain the pool cleanly.
    """
    settings = get_settings()
    app.state.authenticate = build_authenticator(settings)

    vector_store = await open_vector_store(
        engine_async,
        embedding_model,
        settings.VECTORSTORE_COLLECTION_NAME,
        settings.AI_SERVICE_EMBEDDING_DIMENSIONS,
    )

    pool = AsyncConnectionPool(
        conninfo=settings.PG_CONNINFO,
        max_size=20,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=False,
    )
    await pool.open()

    checkpointer = AsyncPostgresSaver(pool, serde=CHECKPOINT_SERDE)
    await (
        checkpointer.setup()
    )  # Creates tables: checkpoints, checkpoint_blobs, checkpoint_writes

    store = AsyncPostgresStore(pool)
    await (
        store.setup()
    )  # Creates table: store (key-value store with namespace for long-term memory)

    async with AsyncSessionDB() as session:
        await seed_active_embedding_model(session, settings)

    if (
        settings.LANGFUSE_PUBLIC_KEY
        and settings.LANGFUSE_SECRET_KEY
        and settings.LANGFUSE_HOST
    ):
        # Must be created BEFORE any LangfuseCallbackHandler() is instantiated.
        # CallbackHandler resolves its client through langfuse.get_client(),
        # which inherits `environment` from the first Langfuse(...) registered
        # in the process-wide resource manager. Constructing the client here at
        # lifespan startup guarantees per-request handlers minted in
        # rag_api/services/chat.py inherit the correct environment tag.
        langfuse_client = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
            environment=settings.LANGFUSE_TRACING_ENVIRONMENT,
        )
        callback_handler = CallbackHandler()
    else:
        langfuse_client = None
        callback_handler = None

    app.state.assistant = build_rag_assistant(
        vector_store=vector_store,
        db_session_factory=AsyncSessionDB,
        checkpointer=checkpointer,
        store=store,
        callback_handler=callback_handler,
        langfuse_client=langfuse_client,
    )
    app.state.vector_store = vector_store
    app.state.store = store
    app.state.pg_pool = pool
    app.state.rate_limiter = RateLimiterService(
        storage_uri=settings.RATE_LIMIT_STORAGE_URI,
        limits_config={
            "llm": [
                f"{settings.RATE_LIMIT_LLM_PER_MINUTE}/minute",
                f"{settings.RATE_LIMIT_LLM_PER_DAY}/day",
            ],
            "m2m": [f"{settings.RATE_LIMIT_M2M_PER_MINUTE}/minute"],
        },
    )

    # Start the indexing worker as a background task.
    # db=None because run_worker opens its own sessions per job.
    worker_svc = IndexingService(db=None, vector_store=vector_store, settings=settings)
    worker_task = asyncio.create_task(
        worker_svc.run_worker(poll_interval=settings.INDEXING_WORKER_POLL_INTERVAL)
    )
    app.state.indexing_worker = worker_task

    yield

    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass

    if langfuse_client is not None:
        langfuse_client.shutdown()

    await pool.close()


# ---------------------------------------------------------------------------
# Database dependencies
# ---------------------------------------------------------------------------


def get_db() -> Generator[Session, None, None]:
    db = SessionDB()
    try:
        yield db
    finally:
        db.close()


async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionDB() as session:
        yield session


def get_vector_store(request: Request) -> PGVectorStore:
    return request.app.state.vector_store


# ---------------------------------------------------------------------------
# User Authentication dependencies
# ---------------------------------------------------------------------------


logger = logging.getLogger(__name__)

_MAX_USER_ID_CHARS = 255


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _bearer_token(request: Request) -> str | None:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else None


async def _verify_token(request: Request, token: str) -> Identity:
    try:
        identity = await request.app.state.authenticate(token)
    except InvalidToken as exc:
        logger.info("Token refused: %s", exc)
        raise _unauthorized("Invalid or expired token")
    except AuthUnavailable as exc:
        logger.error("Tokens cannot be verified: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Tokens cannot be verified at the moment",
        )
    user_id = identity.user_id
    if not isinstance(user_id, str) or not 0 < len(user_id) <= _MAX_USER_ID_CHARS:
        logger.info("Token refused: its user id is empty or too long")
        raise _unauthorized("Invalid or expired token")
    return identity


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """
    Identifies the caller and returns their User, created the first time.

    1. Development: AUTH_DISABLED=True returns a fixed user.
    2. Trusted service: X-Service-Key, plus X-User-Id to say who the user is.
    3. Bearer token, verified by the method in AUTH_PROVIDER (see rag_api/auth).
    """
    if settings.AUTH_DISABLED:
        external_id = "dev-user"
    elif service_key := request.headers.get("X-Service-Key", "").strip():
        if not settings.TRUSTED_SERVICE_KEY:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Trusted service key not configured",
            )
        if not validate_api_key(service_key, [settings.TRUSTED_SERVICE_KEY]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid service key",
            )
        external_id = request.headers.get("X-User-Id", "").strip()
        if not external_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing X-User-Id header",
            )
        if len(external_id) > _MAX_USER_ID_CHARS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="X-User-Id is too long",
            )
    else:
        token = _bearer_token(request)
        if not token:
            raise _unauthorized("Authentication required")
        identity = await _verify_token(request, token)
        external_id = identity.user_id
        request.state.identity = identity

    query = select(User).where(User.external_id == external_id)
    user = (await db.execute(query)).scalar_one_or_none()
    if user is None:
        user = User(external_id=external_id)
        db.add(user)
        try:
            await db.commit()
        except IntegrityError:
            # Another first request of the same user got there before.
            await db.rollback()
            return (await db.execute(query)).scalar_one()
        await db.refresh(user)
    return user


# ---------------------------------------------------------------------------
# Content management authentication
# ---------------------------------------------------------------------------


async def require_content_access(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Lets through whoever may manage documents and the indexing queue: an X-API-Key
    from M2M_API_KEYS or, when AUTH_CONTENT_SCOPE is set, a bearer token with that
    scope. Bypassed when AUTH_DISABLED=True.
    """
    if settings.AUTH_DISABLED:
        return
    valid_keys = [
        k.strip() for k in (settings.M2M_API_KEYS or "").split(",") if k.strip()
    ]
    if not valid_keys and not settings.AUTH_CONTENT_SCOPE:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="M2M API keys not configured",
        )
    if api_key := request.headers.get("X-API-Key", ""):
        if not validate_api_key(api_key, valid_keys):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
            )
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()[:16]
        request.state.content_client = key_hash
        return
    token = _bearer_token(request)
    if not settings.AUTH_CONTENT_SCOPE or not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
        )
    identity = await _verify_token(request, token)
    if settings.AUTH_CONTENT_SCOPE not in identity.scopes:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This token cannot manage content",
            headers={"WWW-Authenticate": 'Bearer error="insufficient_scope"'},
        )
    request.state.content_client = f"token:{identity.user_id}"


class KeyBeforeBodyRoute(APIRoute):
    """Check the credentials before FastAPI reads the request body.

    Dependencies run after the body is parsed, so without this anyone could fill
    the disk with uploads that end in a 401.
    """

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def check_key_first(request: Request) -> Response:
            await require_content_access(request, get_settings())
            return await handler(request)

        return check_key_first


# ---------------------------------------------------------------------------
# User profile bootstrapping
# ---------------------------------------------------------------------------

_MEMORY_NS_PREFIX = "memory"
_MAX_NAME_CHARS = 100


async def _remember_user_name(store, user: User, name: str | None) -> None:
    """Keep the name that came with the token, if any, once per user.

    Non-fatal: the assistant works without it.
    """
    if store is None or not isinstance(name, str) or not name.strip():
        return
    # One line, bounded: this text ends up in the prompt.
    name = " ".join(name.split())[:_MAX_NAME_CHARS]
    namespace = (_MEMORY_NS_PREFIX, str(user.id))
    try:
        if await store.aget(namespace, "user_name") is None:
            await store.aput(
                namespace, "user_name", {"content": f"The user's name is {name}"}
            )
    except Exception:
        logger.warning("Could not store the name of user %s", user.id, exc_info=True)


# ---------------------------------------------------------------------------
# AI assistant dependencies
# ---------------------------------------------------------------------------


def get_assistant(request: Request) -> RAGAssistant:
    return request.app.state.assistant


async def get_chat_session(
    request: Request,
    body: CreateResponseRequest,
    assistant: RAGAssistant = Depends(get_assistant),
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
) -> ChatSession:
    identity = getattr(request.state, "identity", None)
    if identity is not None:
        await _remember_user_name(assistant.store, current_user, identity.name)

    if body.previous_response_id and not body.conversation_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "previous_response_id requires conversation_id. "
                "Message-to-conversation lookup is not yet supported."
            ),
        )

    if body.conversation_id:
        try:
            conv_id = UUID(body.conversation_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation {body.conversation_id} not found",
            )
        conv = await db.get(Conversation, conv_id)
        if conv is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation {body.conversation_id} not found",
            )
        if conv.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"You have no access to conversation {body.conversation_id}",
            )
        conv.last_message_at = datetime.now(UTC)
        await db.commit()
        return ChatSession(
            assistant=assistant,
            thread_id=str(conv.id),
            title=conv.title,
            user_id=str(current_user.id),
        )

    title = await generate_title(text=body.input_text)
    conv = Conversation(user_id=current_user.id, title=title)
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return ChatSession(
        assistant=assistant,
        thread_id=str(conv.id),
        title=title,
        user_id=str(current_user.id),
    )


async def get_chat_session_by_id(
    thread_id: str,
    assistant: RAGAssistant = Depends(get_assistant),
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
) -> ChatSession:
    try:
        conv_id = UUID(thread_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread {thread_id} not found",
        )
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread {thread_id} not found",
        )
    if conv.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You have no access to thread {thread_id}",
        )
    return ChatSession(
        assistant=assistant,
        thread_id=thread_id,
        title=conv.title,
        user_id=str(current_user.id),
    )


async def list_chat_sessions(
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
) -> list[Conversation]:
    result = await db.execute(
        select(Conversation)
        .where(Conversation.user_id == current_user.id)
        .where(Conversation.is_archived == False)  # noqa: E712
        .order_by(Conversation.last_message_at.desc().nullslast())
    )
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# Indexing service dependency
# ---------------------------------------------------------------------------


def get_indexing_service(
    db: AsyncSession = Depends(get_async_db),
    vector_store=Depends(get_vector_store),
) -> IndexingService:
    return IndexingService(
        db=db,
        vector_store=vector_store,
        settings=get_settings(),
    )


def get_document_service(
    db: AsyncSession = Depends(get_async_db),
    indexing: IndexingService = Depends(get_indexing_service),
    settings: Settings = Depends(get_settings),
) -> DocumentService:
    return DocumentService(db=db, indexing=indexing, settings=settings)


# ---------------------------------------------------------------------------
# Rate limiting dependencies
# ---------------------------------------------------------------------------


def get_rate_limiter(request: Request) -> RateLimiterService:
    return request.app.state.rate_limiter


async def check_llm_rate_limit(
    current_user: User = Depends(get_current_user),
    limiter: RateLimiterService = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce LLM generation rate limits (per-minute + per-day) per user."""
    if settings.AUTH_DISABLED or not settings.RATE_LIMIT_ENABLED:
        return
    limiter.check("llm", str(current_user.id))


async def check_m2m_rate_limit(
    request: Request,
    _: None = Depends(require_content_access),
    limiter: RateLimiterService = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce M2M rate limits (per-minute) per hashed API key or token owner."""
    if settings.AUTH_DISABLED or not settings.RATE_LIMIT_ENABLED:
        return
    limiter.check("m2m", request.state.content_client)
