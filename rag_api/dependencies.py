import asyncio
import hashlib
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator, Generator
from urllib.parse import quote
from uuid import UUID

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, status
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_postgres import PGVectorStore
from langchain_postgres.v2.indexes import IVFFlatIndex
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from rag_api.config import Settings, get_settings
from rag_api.database import AsyncSessionDB, SessionDB, engine_async, pg_engine
from rag_api.models.chat import CreateResponseRequest
from rag_api.models.db import Conversation, User
from rag_api.services.ai import (
    chat_model_general,
    chat_model_nano,
    embedding_model,
    generate_title,
)
from rag_api.services.auth import (
    validate_api_key,
    validate_internal_jwt,
    validate_webhook_signature,
)
from rag_api.services.chat import CHECKPOINT_SERDE, ChatSession, RAGAssistant
from rag_api.services.indexing import IndexingService, seed_active_embedding_model
from rag_api.services.rate_limit import RateLimiterService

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

    # Create the vector store table on first run (idempotent — skipped if already exists).
    async with engine_async.connect() as _conn:
        _exists = await _conn.execute(
            text(
                f"SELECT 1 FROM information_schema.tables"
                f" WHERE table_schema = 'public' AND table_name = '{settings.VECTORSTORE_COLLECTION_NAME}'"
            )
        )
        if not _exists.scalar():
            await pg_engine.ainit_vectorstore_table(
                settings.VECTORSTORE_COLLECTION_NAME,
                settings.AI_SERVICE_EMBEDDING_DIMENSIONS,
            )

    vector_store = await PGVectorStore.create(
        pg_engine, embedding_model, settings.VECTORSTORE_COLLECTION_NAME
    )

    # Apply IVFFlat index if not already present.
    # On a fresh empty table the creation may be skipped by pgvector — areindex()
    # in the indexing worker will rebuild it once data is loaded.
    if not await vector_store.ais_valid_index():
        try:
            await vector_store.aapply_vector_index(IVFFlatIndex(lists=100))
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "IVFFlat index creation deferred (table may be empty): %s", exc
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


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """
    Extracts and validates the JWT from the Authorization header,
    then looks up or creates the corresponding User in the database.
    First time a user authenticates, a local User record is created (lazy upsert).
    If AUTH_DISABLED=True, returns a fixed dev user.
    Supports three authentication paths:
    1. Development mode: AUTH_DISABLED=True bypasses auth and returns a fixed user.
    2. Trusted service: X-Service-Key header with a valid service key, plus X-User-Id
       header for user identification.
    3. frontend gateway: Bearer token with an internal JWT signed with ASSISTANT_JWT_SECRET,
       containing the CMS user ID (external_id) in the "sub" claim.
    """
    if settings.AUTH_DISABLED:
        external_id = "dev-user"
    else:
        service_key = request.headers.get("X-Service-Key", "").strip()
        if service_key:
            # Trusted service path
            if not settings.TRUSTED_SERVICE_KEY:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="service key not configured",
                )
            if not validate_api_key(service_key, [settings.TRUSTED_SERVICE_KEY]):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid service key",
                )
            user_id = request.headers.get("X-User-Id", "").strip()
            if not user_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Missing X-User-Id header",
                )
            if not user_id.isdigit():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="X-User-Id must be a numeric CMS user ID",
                )
            if not (1 <= int(user_id) <= 2**63 - 1):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="X-User-Id out of valid range",
                )
            external_id = user_id
        else:
            # frontend gateway path (internal JWT)
            authorization = request.headers.get("Authorization")
            if not authorization or not authorization.startswith("Bearer "):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            token = authorization[len("Bearer ") :].strip()
            payload = validate_internal_jwt(token, settings)
            external_id = str(payload["sub"])

    result = await db.execute(select(User).where(User.external_id == external_id))
    user = result.scalar_one_or_none()
    if user is None:
        user = User(external_id=external_id)
        db.add(user)
        await db.commit()
        await db.refresh(user)
    return user


# ---------------------------------------------------------------------------
# M2M authentication dependencies
# ---------------------------------------------------------------------------


async def require_api_key(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Validates the X-API-Key header for machine-to-machine requests.
    Accepted keys are drawn from the M2M_API_KEYS setting (comma-separated).
    Bypassed when AUTH_DISABLED=True.
    """
    if settings.AUTH_DISABLED:
        return
    if not settings.M2M_API_KEYS:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="M2M API keys not configured",
        )
    api_key = request.headers.get("X-API-Key", "")
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
        )
    valid_keys = [k.strip() for k in settings.M2M_API_KEYS.split(",") if k.strip()]
    if not validate_api_key(api_key, valid_keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )


# ---------------------------------------------------------------------------
# CMS webhook signature verification
# ---------------------------------------------------------------------------

_webhook_sig_logger = logging.getLogger(__name__)


async def require_cms_signature(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """Verify the X-CMS-Signature HMAC over the raw request body.

    In production: the header is required and CMS_WEBHOOK_SECRET must be set.
    Outside production: enforced only if CMS_WEBHOOK_SECRET is set; otherwise
    a no-op (with a warning) so existing dev workflows still function.
    Bypassed entirely when AUTH_DISABLED=True.
    """
    if settings.AUTH_DISABLED:
        return

    secret = settings.CMS_WEBHOOK_SECRET
    if not secret:
        if settings.IS_PRODUCTION:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="CMS webhook secret not configured",
            )
        _webhook_sig_logger.warning(
            "CMS_WEBHOOK_SECRET not set — webhook signature check skipped"
        )
        return

    signature = request.headers.get("X-CMS-Signature", "").strip()
    if not signature:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-CMS-Signature header",
        )
    raw_body = await request.body()
    if not validate_webhook_signature(raw_body, signature, secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook signature",
        )


# ---------------------------------------------------------------------------
# User profile bootstrapping
# ---------------------------------------------------------------------------

_MEMORY_NS_PREFIX = "memory"

logger = logging.getLogger(__name__)


async def _ensure_user_name_in_store(store, user: User, settings: Settings) -> None:
    """Fetch user's name from CMS and save it to the memory store (once per user).

    Non-fatal: logs a warning and returns silently on any failure.
    """
    ns = (_MEMORY_NS_PREFIX, str(user.id))
    try:
        existing = await store.aget(ns, "user_name")
        if existing is not None:
            return

        url = f"{settings.CMS_URL.rstrip('/')}/api/users/{quote(str(user.external_id), safe='')}"
        headers = {"Authorization": f"Bearer {settings.CMS_API_TOKEN}"}

        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(url, headers=headers)
            r.raise_for_status()
            if not r.content:
                return
            cms_user = r.json()

        nombre = cms_user.get("Nombre", "").strip()
        apellido = cms_user.get("Apellido", "").strip()
        full_name = f"{nombre} {apellido}".strip()

        if full_name:
            await store.aput(
                ns, "user_name", {"content": f"El nombre del usuario es {full_name}"}
            )
    except Exception:
        logger.warning(
            "Failed to bootstrap user name from CMS for user %s",
            user.id,
            exc_info=True,
        )


# ---------------------------------------------------------------------------
# AI assistant dependencies
# ---------------------------------------------------------------------------


def get_assistant(request: Request) -> RAGAssistant:
    return request.app.state.assistant


async def get_chat_session(
    body: CreateResponseRequest,
    assistant: RAGAssistant = Depends(get_assistant),
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> ChatSession:
    if assistant.store is not None and current_user.external_id != "dev-user":
        await _ensure_user_name_in_store(assistant.store, current_user, settings)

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
        conv.last_message_at = datetime.now(timezone.utc)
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
    settings: Settings = Depends(get_settings),
) -> ChatSession:
    if assistant.store is not None and current_user.external_id != "dev-user":
        await _ensure_user_name_in_store(assistant.store, current_user, settings)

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
    _: None = Depends(require_api_key),
    limiter: RateLimiterService = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce M2M rate limits (per-minute) per hashed API key."""
    if settings.AUTH_DISABLED or not settings.RATE_LIMIT_ENABLED:
        return
    api_key = request.headers.get("X-API-Key", "")
    key_hash = hashlib.sha256(api_key.encode()).hexdigest()[:16]
    limiter.check("m2m", key_hash)
