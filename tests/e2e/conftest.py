"""
E2E test fixtures — real services, no mocks.

All fixtures connect to real Azure OpenAI, PostgreSQL with pgvector,
and Langfuse.  Documents are seeded into a dedicated e2e collection
so they don't interfere with production data.

If real AI credentials are missing, all e2e tests are skipped gracefully.
"""

import os

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langfuse.callback import CallbackHandler
from langchain_postgres import PGVector
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker

from tests.fixtures.sample_documents import get_sample_documents, SAMPLE_DOCUMENTS


# ---------------------------------------------------------------------------
# Skip guard — skip all e2e tests if no real credentials
# ---------------------------------------------------------------------------

def _has_real_credentials() -> bool:
    key = os.environ.get("AI_SERVICE_API_KEY", "")
    return bool(key) and key != "test-key"


@pytest.fixture(autouse=True, scope="session")
def _skip_without_credentials():
    """Skip every e2e test when real AI credentials are not available."""
    if not _has_real_credentials():
        pytest.skip("E2E requires real AI service credentials")


# ---------------------------------------------------------------------------
# Override parent conftest's autouse env fixture — e2e uses real .env values
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _set_test_env():
    """No-op: e2e tests use real environment variables from .env."""
    pass


# ---------------------------------------------------------------------------
# E2E environment helpers
# ---------------------------------------------------------------------------

def _e2e_env(key: str, default: str | None = None) -> str:
    """Read E2E_<key> with fallback to <key> from env."""
    val = os.getenv(f"E2E_{key}")
    if val:
        return val
    val = os.getenv(key, default)
    if val is None:
        raise ValueError(f"Missing env var: E2E_{key} or {key}")
    return val


def _e2e_db_url() -> str:
    host = _e2e_env("POSTGRES_HOST", default="localhost")
    port = _e2e_env("POSTGRES_PORT", default="5432")
    user = _e2e_env("POSTGRES_USER", default="postgres")
    password = _e2e_env("POSTGRES_PASSWORD", default="postgres")
    db = _e2e_env("POSTGRES_DB", default="rag_e2e_db")
    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{db}"


E2E_COLLECTION_NAME = os.getenv("E2E_COLLECTION_NAME", "e2e_test_documents")


# ---------------------------------------------------------------------------
# Session-scoped real service fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def e2e_settings():
    """Fresh Settings instance reading from .env (bypasses lru_cache)."""
    from rag_api.config import Settings
    return Settings()


@pytest.fixture(scope="session")
def e2e_embedding_model(e2e_settings):
    """Real Azure OpenAI embedding model."""
    return AzureOpenAIEmbeddings(
        azure_endpoint=e2e_settings.AI_SERVICE_ENDPOINT,
        azure_deployment=e2e_settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
        openai_api_version=e2e_settings.AI_SERVICE_EMBEDDING_API_VERSION,
        openai_api_key=e2e_settings.AI_SERVICE_API_KEY,
    )


@pytest.fixture(scope="session")
def e2e_chat_model(e2e_settings):
    """Real Azure OpenAI chat model."""
    return AzureChatOpenAI(
        azure_endpoint=e2e_settings.AI_SERVICE_ENDPOINT,
        openai_api_key=e2e_settings.AI_SERVICE_API_KEY,
        azure_deployment=e2e_settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
        api_version=e2e_settings.AI_SERVICE_CHAT_API_VERSION,
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        streaming=True,
        model_version=e2e_settings.AI_SERVICE_CHAT_MODEL_VERSION,
    )


@pytest.fixture(scope="session")
def e2e_sync_engine():
    """Sync SQLAlchemy engine; ensures pgvector extension exists."""
    url = _e2e_db_url()
    engine = create_engine(url)
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def e2e_async_engine():
    """Async SQLAlchemy engine for PGVector."""
    url = _e2e_db_url()
    engine = create_async_engine(url)
    yield engine


@pytest.fixture(scope="session")
def e2e_vector_store(e2e_async_engine, e2e_embedding_model):
    """Real PGVector store with a dedicated e2e collection."""
    return PGVector(
        collection_name=E2E_COLLECTION_NAME,
        embeddings=e2e_embedding_model,
        connection=e2e_async_engine,
        use_jsonb=True,
    )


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
def e2e_assistant(e2e_vector_store, e2e_chat_model, e2e_langfuse_handler, e2e_settings):
    """Real RAGAssistant with real LangGraph graph and real services."""
    from rag_api.services.chat import RAGAssistant
    return RAGAssistant(
        vector_store=e2e_vector_store,
        chat_model=e2e_chat_model,
        callback_handler=e2e_langfuse_handler,
        score_threshold=e2e_settings.RAG_THRESHOLD_SCORE,
    )


# ---------------------------------------------------------------------------
# Document seeding — once per test session
# ---------------------------------------------------------------------------

_seeded = False


@pytest.fixture(autouse=True)
async def _ensure_e2e_documents_seeded(e2e_vector_store):
    """Seed the e2e collection with sample documents (once per session)."""
    global _seeded
    if _seeded:
        return

    docs = get_sample_documents()
    ids = [d["metadata"]["documentId"] for d in SAMPLE_DOCUMENTS]

    # Clean up any leftover docs from a previous run
    try:
        await e2e_vector_store.adelete(ids=ids)
    except Exception:
        pass

    await e2e_vector_store.aadd_documents(docs, ids=ids)
    _seeded = True


@pytest.fixture(scope="session", autouse=True)
def _cleanup_e2e_documents(request, e2e_sync_engine):
    """Delete seeded documents after all e2e tests complete."""
    def cleanup():
        try:
            with e2e_sync_engine.connect() as conn:
                conn.execute(
                    text(
                        "DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                        "(SELECT uuid FROM langchain_pg_collection WHERE name = :name)"
                    ),
                    {"name": E2E_COLLECTION_NAME},
                )
                conn.execute(
                    text("DELETE FROM langchain_pg_collection WHERE name = :name"),
                    {"name": E2E_COLLECTION_NAME},
                )
                conn.commit()
        except Exception:
            pass

    request.addfinalizer(cleanup)


# ---------------------------------------------------------------------------
# E2E HTTP client — wires real assistant into the FastAPI app
# ---------------------------------------------------------------------------

@pytest.fixture
async def e2e_client(e2e_assistant, e2e_sync_engine):
    """
    Async HTTP client backed by the real FastAPI app with real services.

    Swaps the module-level assistant and chat_sessions in rag_api.dependencies
    with the e2e-configured real assistant, then restores originals on teardown.
    """
    import rag_api.dependencies
    from rag_api.main import app

    # Save originals
    original_assistant = rag_api.dependencies.assistant
    original_sessions = rag_api.dependencies.chat_sessions.copy()

    # Inject real e2e assistant and clear sessions for test isolation
    rag_api.dependencies.assistant = e2e_assistant
    rag_api.dependencies.chat_sessions.clear()

    # Override get_db to use the e2e sync engine (for health check endpoint)
    e2e_session_factory = sessionmaker(
        autocommit=False, autoflush=False, bind=e2e_sync_engine
    )

    def _e2e_get_db():
        db = e2e_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[rag_api.dependencies.get_db] = _e2e_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    # Restore originals
    app.dependency_overrides.pop(rag_api.dependencies.get_db, None)
    rag_api.dependencies.assistant = original_assistant
    rag_api.dependencies.chat_sessions.clear()
    rag_api.dependencies.chat_sessions.update(original_sessions)
