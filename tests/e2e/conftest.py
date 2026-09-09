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
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from langchain_postgres import PGEngine, PGVectorStore
from langfuse.langchain import CallbackHandler
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

_MANIFEST_PATH = (
    Path(__file__).parents[2] / "tests" / "fixtures" / "e2e_db_manifest.json"
)


def _has_real_credentials() -> bool:
    from rag_api.config import Settings

    key = str(Settings().AI_SERVICE_API_KEY or "")
    return bool(key) and key != "test-key"


# ---------------------------------------------------------------------------
# Session-level prerequisites guard
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="session")
def _override_settings_for_e2e():
    """Bind e2e-specific settings to the pytest session (not the Makefile).

    Tags all Langfuse traces with environment="e2e". Must run before any
    fixture that imports rag_api.services.ai (which builds module-level
    chat/embedding model singletons from Settings at import time), so this
    fixture is session-scoped + autouse and is ordered before
    `_require_e2e_prerequisites` by alphabetical name.
    """
    mp = pytest.MonkeyPatch()
    mp.setenv("LANGFUSE_TRACING_ENVIRONMENT", "e2e")
    from rag_api.config import get_settings

    get_settings.cache_clear()
    yield
    mp.undo()
    get_settings.cache_clear()


@pytest.fixture(autouse=True, scope="session")
def _require_e2e_prerequisites(_override_settings_for_e2e):
    """Skip all e2e tests if prerequisites are not met."""
    if not _has_real_credentials():
        pytest.skip("E2E requires real AI service credentials (AI_SERVICE_API_KEY)")

    if not _MANIFEST_PATH.exists():
        pytest.skip(
            "E2E DB not seeded. Run: make seed-e2e-db\n"
            "  (requires real AI credentials and sample files: make generate-samples)"
        )

    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))

    # E2E tests always run with auth disabled — force it via env so Settings
    # picks it up regardless of .env file contents.
    os.environ["OVERRIDE_AUTH_DISABLED"] = "true"

    from rag_api.config import Settings

    settings = Settings()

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


@pytest_asyncio.fixture
async def e2e_pg_pool(e2e_settings):
    """psycopg AsyncConnectionPool for AsyncPostgresStore (memory) in E2E."""
    pool = AsyncConnectionPool(
        conninfo=e2e_settings.PG_CONNINFO,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=False,
    )
    await pool.open()
    yield pool
    await pool.close()


@pytest_asyncio.fixture
async def e2e_store(e2e_pg_pool):
    """Real AsyncPostgresStore backed by the E2E PostgreSQL database."""
    store = AsyncPostgresStore(e2e_pg_pool)
    await store.setup()  # idempotent — creates store table if not exists
    return store


@pytest_asyncio.fixture(loop_scope="session", scope="session")
async def e2e_vector_store(e2e_pg_engine, e2e_manifest):
    """Real PGVectorStore connected to the dedicated rag_e2e collection.

    Uses the prod embedding_model singleton — only the collection name
    differs from prod.
    """
    from rag_api.services.ai import embedding_model

    collection = e2e_manifest.get("collection", "rag_e2e")
    return await PGVectorStore.create(e2e_pg_engine, embedding_model, collection)


def _e2e_has_real_langfuse() -> bool:
    pub_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "")
    return (
        bool(pub_key)
        and pub_key != "test-public-key"
        and bool(secret_key)
        and secret_key != "test-secret-key"
    )


@pytest.fixture(scope="session")
def e2e_langfuse_client(e2e_settings):
    """Real Langfuse client for RAGAssistant.generate to fetch the managed prompt.

    Returns None when credentials are absent (same fallback as prod without Langfuse).
    Environment tag comes from LANGFUSE_TRACING_ENVIRONMENT=e2e (set by the
    autouse _override_settings_for_e2e fixture), so the client is built via
    exactly the same code path as prod's lifespan.
    """
    if not _e2e_has_real_langfuse():
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=e2e_settings.LANGFUSE_PUBLIC_KEY,
        secret_key=e2e_settings.LANGFUSE_SECRET_KEY,
        host=str(e2e_settings.LANGFUSE_HOST),
        environment=e2e_settings.LANGFUSE_TRACING_ENVIRONMENT,
    )


@pytest.fixture
def e2e_assistant(
    e2e_vector_store,
    e2e_langfuse_client,
    e2e_db_session_factory,
    e2e_store,
):
    """Real RAGAssistant built through the same helper prod uses.

    Only the vector store differs from prod (rag_e2e collection). Every other
    parameter — chat model, db session factory, store, Langfuse env tag — comes
    from the prod wiring via build_rag_assistant, guaranteeing parity.
    """
    from rag_api.dependencies import build_rag_assistant

    callback_handler = CallbackHandler() if _e2e_has_real_langfuse() else None
    return build_rag_assistant(
        vector_store=e2e_vector_store,
        db_session_factory=e2e_db_session_factory,
        store=e2e_store,
        callback_handler=callback_handler,
        langfuse_client=e2e_langfuse_client,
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
async def e2e_client(e2e_assistant, e2e_store, e2e_sync_engine):
    """
    Async HTTP client backed by the real FastAPI app.

    Overrides the get_assistant dependency to return the e2e-configured
    RAGAssistant (pointing to rag_e2e collection) instead of the lifespan's
    production assistant.

    Sets app.state.store so the memory router can access the store via
    request.app.state.store (see rag_api/routers/memory.py::_get_store).

    Patches generate_title to avoid extra LLM calls per conversation.
    """
    import rag_api.dependencies
    from rag_api.main import app

    # Override get_assistant so all routes use our e2e assistant (rag_e2e collection)
    async def _get_e2e_assistant():
        return e2e_assistant

    app.dependency_overrides[rag_api.dependencies.get_assistant] = _get_e2e_assistant
    app.state.store = e2e_store

    from rag_api.services.rate_limit import RateLimiterService

    app.state.rate_limiter = RateLimiterService(
        storage_uri="memory://",
        limits_config={
            "llm": ["10000/minute", "100000/day"],
            "m2m": ["10000/minute"],
        },
    )

    with patch(
        "rag_api.dependencies.generate_title",
        new=AsyncMock(return_value="E2E Test Conversation"),
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client

    # Remove the override after the test
    app.dependency_overrides.pop(rag_api.dependencies.get_assistant, None)


@pytest.fixture
def e2e_disabled_source(e2e_sync_engine, e2e_manifest):
    """Hide a seeded rag_e2e source for the duration of one test.

    Yields a callable taking a topic name ("transfer_learning") and flipping that
    source's `available` flag; the original value is restored in teardown even
    if the test body raises.

    Scoped to the manifest's collection on purpose: the e2e database is the same
    physical database as dev, so matching on source_id alone would let a typo
    mutate production rows.
    """
    collection = e2e_manifest.get("collection", "rag_e2e")
    restore: list[tuple[str, bool]] = []

    def _disable(topic: str) -> str:
        source_id = f"e2e-{topic}"
        with e2e_sync_engine.connect() as conn:
            previous = conn.execute(
                text(
                    "SELECT available FROM document_sources "
                    "WHERE source_id = :sid AND pgvector_table_name = :col"
                ),
                {"sid": source_id, "col": collection},
            ).scalar_one_or_none()
            if previous is None:
                pytest.fail(
                    f"No seeded document_sources row for {source_id} in {collection} — "
                    "run `make seed-e2e-db` first."
                )
            result = conn.execute(
                text(
                    "UPDATE document_sources SET available = false "
                    "WHERE source_id = :sid AND pgvector_table_name = :col"
                ),
                {"sid": source_id, "col": collection},
            )
            conn.commit()
            # A zero-row update would make the assertions pass vacuously.
            assert result.rowcount == 1, (
                f"Expected to hide exactly one row for {source_id}, "
                f"updated {result.rowcount}"
            )
        restore.append((source_id, previous))
        return source_id

    yield _disable

    with e2e_sync_engine.connect() as conn:
        for source_id, previous in restore:
            conn.execute(
                text(
                    "UPDATE document_sources SET available = :v "
                    "WHERE source_id = :sid AND pgvector_table_name = :col"
                ),
                {"v": previous, "sid": source_id, "col": collection},
            )
        conn.commit()
