import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator, Generator
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, status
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
from rag_api.models.chat import CompletionInput
from rag_api.models.db import Conversation, User
from rag_api.services.ai import chat_model, embedding_model
from rag_api.services.auth import (
    validate_api_key,
    validate_cms_token,
    verify_cms_signature,
)
from rag_api.services.chat import ChatSession, RAGAssistant
from rag_api.services.indexing import IndexingService, seed_active_embedding_model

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

    checkpointer = AsyncPostgresSaver(pool)
    await (
        checkpointer.setup()
    )  # Crea tablas: checkpoints, checkpoint_blobs, checkpoint_writes

    store = AsyncPostgresStore(pool)
    await (
        store.setup()
    )  # Crea tabla: store (clave-valor con namespace para memoria de largo plazo)

    async with AsyncSessionDB() as session:
        await seed_active_embedding_model(session, settings)

    langfuse_client = Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        host=settings.LANGFUSE_HOST,
    )

    app.state.assistant = RAGAssistant(
        vector_store=vector_store,
        chat_model=chat_model,
        checkpointer=checkpointer,
        store=store,
        callback_handler=CallbackHandler(),
        score_threshold=settings.RAG_THRESHOLD_SCORE,
        assistant_name=settings.RAG_ASSISTANT_NAME,
        db_session_factory=AsyncSessionDB,
        langfuse_client=langfuse_client,
        generate_prompt_name=settings.RAG_GENERATE_PROMPT_NAME,
    )
    app.state.vector_store = vector_store
    app.state.store = store
    app.state.pg_pool = pool

    yield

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
    """
    if settings.AUTH_DISABLED:
        external_id = "dev-user"
    else:
        authorization = request.headers.get("Authorization")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization[len("Bearer ") :].strip()

        cms_user = await validate_cms_token(token, settings)
        external_id = str(cms_user["id"])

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


async def require_cms_signature(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Validates the X-CMS-Signature header on incoming webhook requests.
    CMS signs the raw body with SHA-512(secret + body) and sends the hex
    digest in that header. Bypassed when AUTH_DISABLED=True.
    """
    if settings.AUTH_DISABLED:
        return
    if not settings.CMS_WEBHOOK_SECRET:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Webhook secret not configured",
        )
    signature = request.headers.get("X-CMS-Signature", "")
    if not signature:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-CMS-Signature header",
        )
    body = await request.body()
    if not verify_cms_signature(settings.CMS_WEBHOOK_SECRET, body, signature):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook signature",
        )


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
# AI assistant dependencies
# ---------------------------------------------------------------------------


def get_assistant(request: Request) -> RAGAssistant:
    return request.app.state.assistant


async def get_chat_session(
    input: CompletionInput,
    assistant: RAGAssistant = Depends(get_assistant),
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
) -> ChatSession:
    if input.thread_id:
        try:
            conv_id = UUID(input.thread_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Thread {input.thread_id} not found",
            )
        conv = await db.get(Conversation, conv_id)
        if conv is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Thread {input.thread_id} not found",
            )
        conv.last_message_at = datetime.now(timezone.utc)
        await db.commit()
        return ChatSession(assistant=assistant, thread_id=str(conv.id))

    conv = Conversation(user_id=current_user.id)
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return ChatSession(assistant=assistant, thread_id=str(conv.id))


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
    return ChatSession(assistant=assistant, thread_id=thread_id)


async def list_chat_sessions(
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
) -> list[Conversation]:
    result = await db.execute(
        select(Conversation)
        .where(Conversation.user_id == current_user.id)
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
