"""
Shared fixtures for the RAG API test suite.

IMPORTANT: The rag_api modules execute side effects at import time
(get_settings(), model instantiation, DB engine creation). All fixtures
that touch application code must ensure environment variables are set
BEFORE importing those modules, or must mock the relevant objects.
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

# ---------------------------------------------------------------------------
# Environment – set test defaults BEFORE any rag_api import can trigger
# get_settings().  Fixtures that need the real app must use these or
# override them.
# ---------------------------------------------------------------------------

_TEST_ENV = {
    "AI_SERVICE_API_KEY": "test-key",
    "AI_SERVICE_ENDPOINT": "https://test.openai.azure.com/",
    "AI_SERVICE_CHAT_DEPLOYMENT_NAME": "gpt-4o-mini",
    "AI_SERVICE_CHAT_API_VERSION": "2024-08-01-preview",
    "AI_SERVICE_CHAT_MODEL_VERSION": "0718",
    "AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME": "text-embedding-3-small",
    "AI_SERVICE_EMBEDDING_API_VERSION": "2023-05-15",
    "LANGFUSE_PUBLIC_KEY": "test-public-key",
    "LANGFUSE_SECRET_KEY": "test-secret-key",
    "LANGFUSE_HOST": "http://localhost:3000",
    "CMS_URL": "http://localhost:1400",
    "CMS_API_TOKEN": "test-token",
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USER": "postgres",
    "POSTGRES_PASSWORD": "postgres",
    "POSTGRES_DB": "rag_unit_test",
    "API_PORT": "8000",
    "RAG_THRESHOLD_SCORE": "0.3",
    "RAG_ASSISTANT_NAME": "Asistente",
    "ENV": "testing",
}


@pytest.fixture(autouse=True)
def _set_test_env(monkeypatch):
    """Inject test environment variables for every test."""
    for key, value in _TEST_ENV.items():
        monkeypatch.setenv(key, value)


# ---------------------------------------------------------------------------
# Sample data fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_documents() -> list[Document]:
    """A small corpus of sample documents for retrieval tests."""
    return [
        Document(
            page_content="Neural networks combine layers with activation functions such as softmax.",
            metadata={
                "source": "https://example.com/neural-networks",
                "documentId": "cms-doc-1",
                "title": "Neural Networks",
            },
        ),
        Document(
            page_content="The gradient points in the direction in which the loss grows fastest.",
            metadata={
                "source": "https://example.com/gradient",
                "documentId": "cms-doc-2",
                "title": "The Gradient",
            },
        ),
        Document(
            page_content="Classical methods, such as linear regression, are easy to interpret.",
            metadata={
                "source": "https://example.com/classical-methods",
                "documentId": "cms-doc-3",
                "title": "Classical methods",
            },
        ),
    ]


@pytest.fixture
def sample_documents_with_scores(sample_documents) -> list[tuple[Document, float]]:
    """Documents paired with relevance scores, as returned by pgvector."""
    return [
        (sample_documents[0], 0.92),
        (sample_documents[1], 0.85),
        (sample_documents[2], 0.45),
    ]


# ---------------------------------------------------------------------------
# LangChain / LangGraph message fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_human_message() -> HumanMessage:
    return HumanMessage(content="What neural networks does the model use?")


@pytest.fixture
def sample_ai_message() -> AIMessage:
    return AIMessage(
        content="Machine learning uses layers such as attention and softmax.",
        id=f"msg-{uuid4()}",
    )


@pytest.fixture
def settings():
    """Settings instance populated with test environment values."""
    from rag_api.config import Settings

    return Settings(**_TEST_ENV)


@pytest.fixture
def sample_system_message(settings) -> SystemMessage:
    return SystemMessage(
        content=f"Your name is {settings.RAG_ASSISTANT_NAME}, a joyful and helpful assistant."
    )


@pytest.fixture
def langgraph_state(sample_human_message, sample_ai_message, sample_documents):
    """A representative LangGraph RAGAssistant.State snapshot."""
    return {
        "messages": [sample_human_message, sample_ai_message],
        "context": sample_documents,
    }


# ---------------------------------------------------------------------------
# Mock services
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_vector_store(sample_documents_with_scores):
    """Mock PGVector store that returns sample documents."""
    store = MagicMock()
    store.collection_name = "documents"  # required by RAGAssistant._bm25_search
    store.asimilarity_search_with_relevance_scores = AsyncMock(
        return_value=sample_documents_with_scores
    )
    store.get_by_ids = MagicMock(
        # TODO: migrate to langchain_postgres version that uses a single table for all collections
        # Real PGVector.get_by_ids() filters by langchain_pg_embedding.id (row id),
        # not by documentId metadata. This mock returns all sample docs for any ids list.
        side_effect=lambda ids: [doc for doc, _ in sample_documents_with_scores]
    )
    store.search = MagicMock(
        return_value=[doc for doc, _ in sample_documents_with_scores]
    )
    return store


@pytest.fixture
def mock_db_session_factory(sample_documents):
    """
    Mock async_sessionmaker for BM25 search tests.

    # TODO: migrate to langchain_postgres version that uses a single table for all collections
    Simulates the document_chunks + langchain_pg_embedding join that
    RAGAssistant._bm25_search() executes.  Each row mirrors a sample document
    with a unique chunk ID so the RRF fusion treats them as distinct from the
    vector-search results (which have id=None).
    """
    mock_rows = []
    for i, doc in enumerate(sample_documents):
        row = MagicMock()
        row.id = f"chunk-id-{i}"
        row.page_content = doc.page_content
        row.metadata = doc.metadata
        mock_rows.append(row)

    mock_result = MagicMock()
    mock_result.fetchall.return_value = mock_rows

    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(return_value=mock_result)

    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
    mock_cm.__aexit__ = AsyncMock(return_value=False)

    mock_factory = MagicMock()
    mock_factory.return_value = mock_cm
    return mock_factory


@pytest.fixture
def mock_chat_model(sample_ai_message):
    """Mock OpenAI chat model."""
    model = AsyncMock()
    model.ainvoke = AsyncMock(return_value=sample_ai_message)
    # bind_tools returns a model-like object that also has ainvoke
    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=sample_ai_message)
    model.bind_tools = MagicMock(return_value=model_with_tools)
    return model


@pytest.fixture
def mock_embedding_model():
    """Mock OpenAI embedding model."""
    model = AsyncMock()
    model.aembed_documents = AsyncMock(
        return_value=[[0.1] * 1536]  # text-embedding-3-small dimensions
    )
    model.aembed_query = AsyncMock(return_value=[0.1] * 1536)
    model.embed_documents = MagicMock(return_value=[[0.1] * 1536])
    model.embed_query = MagicMock(return_value=[0.1] * 1536)
    return model


@pytest.fixture
def mock_langfuse_handler():
    """Mock Langfuse callback handler for tracing."""
    handler = MagicMock()
    handler.auth_check = MagicMock(return_value=True)
    handler.trace_id = f"trace-{uuid4()}"
    handler.session_id = None
    return handler


@pytest.fixture
def mock_langfuse_client():
    """
    Mock Langfuse client for prompt management tests.

    get_prompt() returns a mock TextPromptClient whose compile() replaces
    {{context}} with the supplied context value, mimicking real Langfuse
    behaviour without network access.
    """
    mock_prompt = MagicMock()

    def _compile(**kwargs):
        context = kwargs.get("context", "")
        return (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, just say that you don't know and ask them  "
            "if they wish to rephrase the question or ask another one. "
            "If you need more context, ask for it."
            f"\n\n{context}"
        )

    mock_prompt.compile.side_effect = _compile

    client = MagicMock()
    client.get_prompt = MagicMock(return_value=mock_prompt)
    return client


# ---------------------------------------------------------------------------
# RAGAssistant & ChatSession fixtures (unit-test level, fully mocked)
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_rag_assistant(mock_vector_store, mock_chat_model, mock_langfuse_handler):
    """
    A mocked RAGAssistant that doesn't build a real LangGraph.
    Use this for unit tests that test code *around* the assistant.
    """
    assistant = MagicMock()
    assistant.vector_store = mock_vector_store
    assistant.chat_model = mock_chat_model
    assistant.callback_handler = mock_langfuse_handler
    assistant.score_threshold = 0.3

    # Mock invoke / stream
    assistant.invoke = AsyncMock(
        return_value={
            "messages": [
                HumanMessage(content="test"),
                AIMessage(content="response", id="msg-123"),
            ],
            "context": [
                doc
                for doc, _ in mock_vector_store.asimilarity_search_with_relevance_scores.return_value[
                    :1
                ]
            ],
        }
    )

    async def _mock_stream(*args, **kwargs):
        from langchain_core.messages import AIMessageChunk

        chunks = [
            AIMessageChunk(content="In ", id="msg-123"),
            AIMessageChunk(content="the model...", id="msg-123"),
        ]
        for chunk in chunks:
            yield chunk, {"langgraph_node": "generate"}

    assistant.stream = _mock_stream
    assistant.get_context = AsyncMock(
        return_value=[
            doc
            for doc, _ in mock_vector_store.asimilarity_search_with_relevance_scores.return_value
        ]
    )
    assistant.get_last_message = AsyncMock(
        return_value=AIMessage(content="response", id="msg-123")
    )
    assistant.get_message_from_id = AsyncMock(
        return_value=AIMessage(content="response", id="msg-123")
    )
    return assistant


@pytest.fixture
def mock_chat_session(mock_rag_assistant):
    """A ChatSession wired to the mocked assistant."""
    from rag_api.services.chat import ChatSession

    session = ChatSession.__new__(ChatSession)
    session.assistant = mock_rag_assistant
    session.thread_id = str(uuid4())
    session.graph_config = {
        "configurable": {"thread_id": session.thread_id},
    }
    return session


# ---------------------------------------------------------------------------
# FastAPI TestClient (async via httpx)
# ---------------------------------------------------------------------------


@pytest.fixture
async def async_client(
    mock_vector_store,
    mock_chat_model,
    mock_embedding_model,
    mock_langfuse_handler,
    mock_rag_assistant,
):
    """
    Async test client for the FastAPI app.

    Patches all external service dependencies so the app can start
    without real OpenAI / PostgreSQL / Langfuse connections.

    Patch strategy: patch at the SOURCE module so patches survive importlib.reload.
    """
    from uuid import uuid4 as _uuid4

    mock_conversation = MagicMock()
    mock_conversation.id = _uuid4()

    mock_user = MagicMock()
    mock_user.id = _uuid4()
    mock_user.external_id = "dev-user"

    mock_db_session = AsyncMock()
    mock_db_session.get = AsyncMock(return_value=mock_conversation)
    mock_db_session.add = MagicMock()
    mock_db_session.commit = AsyncMock()
    mock_db_session.refresh = AsyncMock()
    mock_db_session.execute = AsyncMock(
        return_value=MagicMock(
            scalars=MagicMock(return_value=MagicMock(all=MagicMock(return_value=[])))
        )
    )

    async def _mock_get_async_db():
        yield mock_db_session

    async def _mock_get_current_user():
        return mock_user

    with (
        patch(
            "rag_api.services.ai.OpenAIEmbeddings", return_value=mock_embedding_model
        ),
        patch("rag_api.services.ai.ChatOpenAI", return_value=mock_chat_model),
        patch("rag_api.database.create_engine", return_value=MagicMock()),
        patch("rag_api.database.create_async_engine", return_value=MagicMock()),
        patch("rag_api.database.async_sessionmaker", return_value=MagicMock()),
        patch("rag_api.database.PGVector", return_value=mock_vector_store),
        # Patch lifespan dependencies at their source modules so reloads pick them up
        patch("psycopg_pool.AsyncConnectionPool"),
        patch("langgraph.checkpoint.postgres.aio.AsyncPostgresSaver") as mock_saver_cls,
        patch("langgraph.store.postgres.aio.AsyncPostgresStore") as mock_store_cls,
        patch("langfuse.callback.CallbackHandler", return_value=mock_langfuse_handler),
        patch("rag_api.config.get_settings") as mock_settings,
    ):
        mock_saver_cls.return_value.setup = AsyncMock()
        mock_store_cls.return_value.setup = AsyncMock()

        from rag_api.config import Settings

        mock_settings.return_value = Settings(**_TEST_ENV)

        import importlib

        import rag_api.database
        import rag_api.main
        import rag_api.services.ai
        import rag_api.services.chat

        importlib.reload(rag_api.services.ai)
        importlib.reload(rag_api.database)
        importlib.reload(rag_api.services.chat)

        # Patch RAGAssistant after chat.py is reloaded, before main.py reload
        with patch(
            "rag_api.services.chat.RAGAssistant", return_value=mock_rag_assistant
        ):
            importlib.reload(rag_api.main)

            from rag_api.dependencies import get_async_db, get_current_user
            from rag_api.main import app

            app.dependency_overrides[get_async_db] = _mock_get_async_db
            app.dependency_overrides[get_current_user] = _mock_get_current_user

            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                yield client

            app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Database fixtures (for integration tests with real pgvector)
#
# These fixtures require a running PostgreSQL instance with pgvector.
# Configure via POSTGRES_TEST_* env vars (separate from production).
# Mark tests with @pytest.mark.integration to use them.
# ---------------------------------------------------------------------------


def _test_db_url() -> str:
    """Build the test database URL from environment variables."""
    host = os.getenv("POSTGRES_TEST_HOST", "localhost")
    port = os.getenv("POSTGRES_TEST_PORT", "5432")
    user = os.getenv("POSTGRES_TEST_USER", "postgres")
    password = os.getenv("POSTGRES_TEST_PASSWORD", "postgres")
    db = os.getenv("POSTGRES_TEST_DB", "rag_api_test")
    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{db}"


@pytest.fixture(scope="session")
def pg_connection_string():
    """PostgreSQL connection string for integration tests."""
    return _test_db_url()


@pytest.fixture(scope="session")
def pg_sync_engine(pg_connection_string):
    """
    Session-scoped sync SQLAlchemy engine.
    Creates pgvector extension and langchain tables once per test run.
    """
    engine = create_engine(pg_connection_string)
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def pg_async_engine(pg_connection_string):
    """Session-scoped async SQLAlchemy engine for PGVector operations."""
    engine = create_async_engine(pg_connection_string)
    yield engine
    # Cleanup handled by event loop teardown


@pytest.fixture(scope="session")
def pg_session_factory(pg_sync_engine):
    """Session-scoped sessionmaker bound to the test engine."""
    return sessionmaker(autocommit=False, autoflush=False, bind=pg_sync_engine)


@pytest.fixture
def pg_session(pg_session_factory):
    """
    Per-test database session with transaction rollback.
    Every test gets a clean slate without needing to delete rows.
    """
    session = pg_session_factory()
    session.begin_nested()  # SAVEPOINT
    yield session
    session.rollback()
    session.close()


@pytest.fixture
async def pg_async_session(pg_async_engine):
    """
    Per-test async session with transaction rollback.
    """
    async_session_factory = async_sessionmaker(
        bind=pg_async_engine, expire_on_commit=False
    )
    async with async_session_factory() as session:
        await session.begin_nested()  # SAVEPOINT
        yield session
        await session.rollback()


@pytest.fixture(scope="session")
def create_custom_schema(pg_sync_engine):
    """
    Create all custom ORM tables (users, conversations, embedding_models,
    document_sources, document_chunks, indexing_queue, feedback) once per
    test session and drop them on teardown.

    Must be requested explicitly by integration tests that need these tables.
    """
    from rag_api.models.db import Base

    Base.metadata.create_all(pg_sync_engine)
    yield
    Base.metadata.drop_all(pg_sync_engine)


@pytest.fixture(scope="session")
def _create_pgvector_tables(pg_sync_engine):
    """
    Create the langchain pgvector tables once per test session.
    Tables: langchain_pg_collection, langchain_pg_embedding.
    """
    # TODO: Update to new version of langchain_postgres that uses a single table for all collections, so we don't need to create/destroy tables in tests.
    with pg_sync_engine.connect() as conn:
        conn.execute(
            text("""
            CREATE TABLE IF NOT EXISTS langchain_pg_collection (
                uuid UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                name VARCHAR NOT NULL UNIQUE,
                cmetadata JSON
            )
        """)
        )
        conn.execute(
            text("""
            CREATE TABLE IF NOT EXISTS langchain_pg_embedding (
                id VARCHAR PRIMARY KEY,
                collection_id UUID REFERENCES langchain_pg_collection(uuid) ON DELETE CASCADE,
                embedding vector(1536),
                document VARCHAR,
                cmetadata JSONB
            )
        """)
        )
        conn.execute(
            text("""
            CREATE INDEX IF NOT EXISTS ix_cmetadata_gin
            ON langchain_pg_embedding USING gin (cmetadata jsonb_path_ops)
        """)
        )
        conn.commit()
    yield
    # Tables persist for the session; cleaned per-test via rollback or truncate


@pytest.fixture
def pg_clean_tables(pg_sync_engine, _create_pgvector_tables):
    """
    Truncate pgvector tables before a test (for tests that can't use rollback,
    e.g. when PGVector manages its own connections).
    # TODO: Update to new version of langchain_postgres that uses a single table for all collections, so we don't need to create/destroy tables in tests.
    """
    with pg_sync_engine.connect() as conn:
        conn.execute(
            text("TRUNCATE langchain_pg_embedding, langchain_pg_collection CASCADE")
        )
        conn.commit()
    yield
    # Post-test cleanup
    with pg_sync_engine.connect() as conn:
        conn.execute(
            text("TRUNCATE langchain_pg_embedding, langchain_pg_collection CASCADE")
        )
        conn.commit()


@pytest.fixture
async def test_vector_store(pg_async_engine, pg_clean_tables, mock_embedding_model):
    """
    A real PGVector store connected to the test database.
    Tables are truncated before and after the test.
    Uses the mock embedding model to avoid OpenAI calls.
    """
    from langchain_postgres import PGVector

    store = PGVector(
        collection_name="test_documents",
        embeddings=mock_embedding_model,
        connection=pg_async_engine,
        use_jsonb=True,
    )
    yield store


@pytest.fixture
def sample_embeddings():
    """Pre-computed embeddings aligned with the full sample document set."""
    from tests.fixtures.sample_documents import get_sample_embeddings

    return get_sample_embeddings()


@pytest.fixture
def sample_documents_full():
    """The full 25-document corpus from the fixtures module."""
    from tests.fixtures.sample_documents import get_sample_documents

    return get_sample_documents()


# ---------------------------------------------------------------------------
# Evaluation fixtures (for RAG quality tests)
# ---------------------------------------------------------------------------


@pytest.fixture
def evaluation_qa_pairs() -> list[dict]:
    """
    Question-answer pairs for RAG evaluation.
    Each entry has: question, ground_truth, and expected context keywords.
    """
    return [
        {
            "question": "What neural networks are there in machine learning?",
            "ground_truth": "Machine learning uses layers such as attention and softmax.",
            "context_keywords": ["layers", "softmax", "neural"],
        },
        {
            "question": "What is the gradient used for?",
            "ground_truth": "The gradient points in the direction in which the loss grows fastest.",
            "context_keywords": ["gradient", "direction", "loss"],
        },
        {
            "question": "What makes classical methods useful?",
            "ground_truth": "Classical methods, such as linear regression, are easy to interpret.",
            "context_keywords": ["conceptos", "interpret", "datos"],
        },
    ]
