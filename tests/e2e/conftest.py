"""
E2E test fixtures — real services, no mocks.

All fixtures connect to real OpenAI, PostgreSQL with pgvector,
and Langfuse.  Documents are seeded into a dedicated "rag_e2e" collection
(via scripts/seed_e2e_database.py) so they never interfere with production
data or integration test data.

Prerequisites:
    make generate-samples      # once
    make seed-e2e-db           # once (or when content/model changes)
    uv run pytest -m e2e       # this suite

If the manifest is missing or the embedding model has changed, all e2e tests
are skipped gracefully.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langfuse.langchain import CallbackHandler
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

_MANIFEST_PATH = Path(__file__).parents[2] / "tests" / "fixtures" / "e2e_db_manifest.json"


def _has_real_credentials() -> bool:
    key = os.environ.get("AI_SERVICE_API_KEY", "")
    return bool(key) and key != "test-key"


# ---------------------------------------------------------------------------
# Override parent conftest's autouse env fixture — e2e uses real .env values
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _set_test_env():
    """No-op: e2e tests use real environment variables from .env."""
    pass


# ---------------------------------------------------------------------------
# Session-level prerequisites guard
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="session")
def _require_e2e_prerequisites():
    """Skip all e2e tests if prerequisites are not met."""
    if not _has_real_credentials():
        pytest.skip("E2E requires real AI service credentials (AI_SERVICE_API_KEY)")

    if not _MANIFEST_PATH.exists():
        pytest.skip(
            "E2E DB not seeded. Run: make seed-e2e-db\n"
            "  (requires real AI credentials and sample files: make generate-samples)"
        )

    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))

    from rag_api.config import Settings

    settings = Settings()

    if not settings.AUTH_DISABLED:
        pytest.skip(
            "E2E tests require AUTH_DISABLED=True (set OVERRIDE_AUTH_DISABLED=true "
            "in .env or ENV=development)"
        )

    if manifest.get("embedding_model") != settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME:
        pytest.skip(
            f"E2E DB was seeded with embedding model '{manifest.get('embedding_model')}' "
            f"but current config uses '{settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME}'. "
            "Re-seed: make seed-e2e-db-clean"
        )


# ---------------------------------------------------------------------------
# Session-scoped real service fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def e2e_settings():
    """Real Settings instance loaded from environment."""
    from rag_api.config import Settings

    return Settings()


@pytest.fixture(scope="session")
def e2e_manifest() -> dict:
    return json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def e2e_embedding_model(e2e_settings):
    """Real OpenAI embedding model."""
    return OpenAIEmbeddings(
        base_url=e2e_settings.AI_SERVICE_ENDPOINT,
        model=e2e_settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
        api_version=e2e_settings.AI_SERVICE_EMBEDDING_API_VERSION,
        api_key=e2e_settings.AI_SERVICE_API_KEY,
    )


@pytest.fixture(scope="session")
def e2e_chat_model(e2e_settings):
    """Real OpenAI chat model."""
    return ChatOpenAI(
        base_url=e2e_settings.AI_SERVICE_ENDPOINT,
        api_key=e2e_settings.AI_SERVICE_API_KEY,
        model=e2e_settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
        api_version=e2e_settings.AI_SERVICE_CHAT_API_VERSION,
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        streaming=True,
    )


@pytest.fixture(scope="session")
def e2e_sync_engine():
    """Sync SQLAlchemy engine; ensures pgvector extension exists."""
    from rag_api.config import Settings

    url = str(Settings().DATABASE_URI)
    engine = create_engine(url)
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def e2e_async_engine():
    """Async SQLAlchemy engine for PGVectorStore and BM25 queries."""
    from rag_api.config import Settings

    url = str(Settings().DATABASE_URI)
    engine = create_async_engine(url)
    yield engine


@pytest.fixture(scope="session")
def e2e_pg_engine(e2e_async_engine):
    """PGEngine wrapping the e2e async engine (v2 API)."""
    return PGEngine.from_engine(e2e_async_engine)


@pytest.fixture(scope="session")
def e2e_db_session_factory(e2e_async_engine):
    """Async session factory for BM25 queries in the e2e RAGAssistant."""
    return async_sessionmaker(e2e_async_engine, expire_on_commit=False)


@pytest.fixture(scope="session")
async def e2e_vector_store(e2e_pg_engine, e2e_embedding_model, e2e_manifest):
    """Real PGVectorStore connected to the dedicated rag_e2e collection."""
    collection = e2e_manifest.get("collection", "rag_e2e")
    return await PGVectorStore.create(e2e_pg_engine, e2e_embedding_model, collection)


@pytest.fixture(scope="session")
def e2e_langfuse_handler():
    """
    Real Langfuse callback handler if credentials are real, disabled otherwise.
    """
    pub_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "")
    is_real = (
        bool(pub_key)
        and pub_key != "test-public-key"
        and bool(secret_key)
        and secret_key != "test-secret-key"
    )
    if is_real:
        return CallbackHandler()
    return CallbackHandler(enabled=False)


@pytest.fixture(scope="session")
def e2e_assistant(
    e2e_vector_store,
    e2e_chat_model,
    e2e_langfuse_handler,
    e2e_db_session_factory,
    e2e_settings,
):
    """Real RAGAssistant with real LangGraph graph, real services, and rag_e2e collection."""
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=e2e_vector_store,
        chat_model=e2e_chat_model,
        db_session_factory=e2e_db_session_factory,
        callback_handler=e2e_langfuse_handler,
        score_threshold=e2e_settings.RAG_THRESHOLD_SCORE,
        retrieval_k=e2e_settings.RAG_RETRIEVAL_K,
        bm25_min_score=e2e_settings.RAG_BM25_MIN_SCORE,
        final_k=e2e_settings.RAG_FINAL_K,
    )


# ---------------------------------------------------------------------------
# Session-scoped cleanup for conversations + feedback rows
# ---------------------------------------------------------------------------

_e2e_session_start: datetime | None = None


@pytest.fixture(autouse=True, scope="session")
def _e2e_cleanup_db(e2e_sync_engine):
    """Delete conversation and feedback rows created during the e2e session."""
    global _e2e_session_start
    _e2e_session_start = datetime.now(timezone.utc)
    yield
    with e2e_sync_engine.connect() as conn:
        # Delete feedback first (references thread_id from conversations)
        conn.execute(
            text(
                "DELETE FROM feedback WHERE thread_id IN ("
                "  SELECT id::text FROM conversations WHERE created_at >= :start"
                ")"
            ),
            {"start": _e2e_session_start},
        )
        conn.execute(
            text("DELETE FROM conversations WHERE created_at >= :start"),
            {"start": _e2e_session_start},
        )
        conn.commit()


# ---------------------------------------------------------------------------
# E2E HTTP client — injects the e2e assistant into the FastAPI app
# ---------------------------------------------------------------------------


@pytest.fixture
async def e2e_client(e2e_assistant, e2e_sync_engine):
    """
    Async HTTP client backed by the real FastAPI app.

    Overrides the get_assistant dependency to return the e2e-configured
    RAGAssistant (pointing to rag_e2e collection) instead of the lifespan's
    production assistant.

    Patches generate_title to avoid extra LLM calls per conversation.
    """
    import rag_api.dependencies
    from rag_api.main import app

    # Override get_assistant so all routes use our e2e assistant (rag_e2e collection)
    async def _get_e2e_assistant():
        return e2e_assistant

    app.dependency_overrides[rag_api.dependencies.get_assistant] = _get_e2e_assistant

    with patch(
        "rag_api.dependencies.generate_title",
        new=AsyncMock(return_value="E2E Test Conversation"),
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client

    # Remove the override after the test
    app.dependency_overrides.pop(rag_api.dependencies.get_assistant, None)
