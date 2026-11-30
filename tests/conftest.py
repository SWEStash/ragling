"""
Shared fixtures for the RAG API test suite.

IMPORTANT: The rag_api modules execute side effects at import time
(get_settings(), model instantiation, DB engine creation). All fixtures
that touch application code must ensure environment variables are set
BEFORE importing those modules, or must mock the relevant objects.
"""

# ---------------------------------------------------------------------------
# Hermetic test-config bootstrap — MUST run before any rag_api import.
#
# Settings (pydantic-settings) has required fields with no defaults
# (POSTGRES_PASSWORD, AI_SERVICE_*, CMS_*). The app builds Settings() at
# import time and fixtures construct it directly, so without those values the
# suite fails to even import. When no ambient .env is present (CI, fresh
# clones), seed them from the committed tests/.env.test. setdefault means a real
# .env or a real environment variable always wins — this never shadows local
# dev config or the values integration tests need.
# ---------------------------------------------------------------------------
import os as _os
from collections import Counter
from pathlib import Path as _Path

from dotenv import dotenv_values as _dotenv_values

if not (_Path(__file__).resolve().parent.parent / ".env").exists():
    for _key, _value in _dotenv_values(_Path(__file__).parent / ".env.test").items():
        if _value is not None:
            _os.environ.setdefault(_key, _value)

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

# psycopg async requires SelectorEventLoop; Windows defaults to ProactorEventLoop.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def fake_settings():
    """
    Factory fixture: returns a Settings instance with caller-supplied overrides.
    Base values come from the environment's .env file.

    Usage::

        def test_something(fake_settings):
            s = fake_settings(ENV="production")
    """
    from rag_api.config import Settings

    def _factory(**overrides):
        return Settings(**overrides)

    return _factory


@pytest.fixture
def make_conversation():
    """
    Factory fixture for Conversation-like mock objects.

    Usage::

        def test_something(make_conversation):
            conv = make_conversation(user_id=some_uuid, is_archived=True)
    """
    from unittest.mock import MagicMock
    from uuid import uuid4 as _uuid4

    def _factory(
        user_id=None, is_archived=False, created_at=None, title="Test", metadata=None
    ):
        conv = MagicMock()
        conv.id = _uuid4()
        conv.user_id = user_id or _uuid4()
        conv.is_archived = is_archived
        conv.created_at = created_at
        conv.title = title
        conv.metadata_ = metadata
        return conv

    return _factory


@pytest.fixture
def caplog_debug(caplog):
    """caplog fixture pre-configured at DEBUG level for service log tests."""
    import logging

    with caplog.at_level(logging.DEBUG):
        yield caplog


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
                "source_url": "https://example.com/neural-networks",
                "document_id": "doc-1",
                "title": "Neural Networks",
            },
        ),
        Document(
            page_content="The gradient points in the direction in which the loss grows fastest.",
            metadata={
                "source_url": "https://example.com/gradient",
                "document_id": "doc-2",
                "title": "The Gradient",
            },
        ),
        Document(
            page_content="Classical methods, such as linear regression, are easy to interpret.",
            metadata={
                "source_url": "https://example.com/classical-methods",
                "document_id": "doc-3",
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
    """Settings instance loaded from the environment's .env file."""
    from rag_api.config import Settings

    return Settings()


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
        "sources_index": {
            sample_ai_message.id: [doc.metadata for doc in sample_documents]
        },
    }


# ---------------------------------------------------------------------------
# Mock services
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_vector_store(sample_documents_with_scores):
    """Mock PGVectorStore that returns sample documents."""
    store = MagicMock()
    store.get_table_name = MagicMock(
        return_value="rag_int_test"
    )  # required by RAGAssistant._bm25_search
    store.asimilarity_search_with_relevance_scores = AsyncMock(
        return_value=sample_documents_with_scores
    )
    store.get_by_ids = MagicMock(
        # Real PGVectorStore.get_by_ids() filters by langchain_id (the stored document id).
        # This mock returns all sample docs for any ids list.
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

    Simulates the document_chunks + rag_documents join that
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
        row.word_counts = Counter(doc.page_content.lower().split())
        row.query_words = list(row.word_counts)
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
def mock_router_model(sample_ai_message):
    """Mock for the router model (nano tier) used by route_query and respond_casual."""
    from rag_api.models.chat import RouteDecision, RouterOutput

    model = MagicMock()
    model.ainvoke = AsyncMock(return_value=sample_ai_message)
    # with_structured_output returns a new model that returns RouterOutput
    structured = MagicMock()
    structured.ainvoke = AsyncMock(
        return_value=RouterOutput(decision=RouteDecision.CASUAL, reasoning="mock")
    )
    model.with_structured_output = MagicMock(return_value=structured)
    return model


@pytest.fixture
def mock_embedding_model():
    """Mock OpenAI embedding model."""
    model = AsyncMock()
    model.aembed_documents = AsyncMock(
        side_effect=lambda texts: [
            [0.1] * 1536 for _ in texts
        ]  # text-embedding-3-small dimensions
    )
    model.aembed_query = AsyncMock(return_value=[0.1] * 1536)
    model.embed_documents = MagicMock(
        side_effect=lambda texts: [[0.1] * 1536 for _ in texts]
    )
    model.embed_query = MagicMock(return_value=[0.1] * 1536)
    # v2 PGVectorStore checks for embed_query_inline; set to None to use aembed_documents()
    model.embed_query_inline = None
    return model


@pytest.fixture
def mock_langfuse_handler():
    """Mock Langfuse callback handler for tracing.

    Mirrors the v4 handler surface: `last_trace_id` is the only Langfuse-specific
    attribute it exposes, and it is what ChatSession.get_last_trace_id() reads
    (rag_api/services/chat.py:1106, :1139). Setting it keeps that method returning
    a real `str` under test instead of an auto-created MagicMock.
    """
    handler = MagicMock()
    handler.last_trace_id = uuid4().hex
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
    mock_prompt.get_langchain_prompt.return_value = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, just say that you don't know and ask them  "
        "if they wish to rephrase the question or ask another one. "
        "If you need more context, ask for it."
        "\n\n{context}"
    )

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
            "sources_index": {
                "msg-123": [
                    doc.metadata
                    for doc, _ in mock_vector_store.asimilarity_search_with_relevance_scores.return_value[
                        :1
                    ]
                ]
            },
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
    assistant.get_sources = AsyncMock(
        return_value=[
            doc.metadata
            for doc, _ in mock_vector_store.asimilarity_search_with_relevance_scores.return_value
        ]
    )
    assistant.get_last_message = AsyncMock(
        return_value=AIMessage(content="response", id="msg-123")
    )
    assistant.get_message_from_id = AsyncMock(
        return_value=AIMessage(content="response", id="msg-123")
    )
    assistant.get_all_messages = AsyncMock(
        return_value=[
            HumanMessage(content="test", id="h-1"),
            AIMessage(content="response", id="msg-123"),
        ]
    )
    return assistant


@pytest.fixture
def mock_chat_session(mock_rag_assistant):
    """A ChatSession wired to the mocked assistant."""
    from rag_api.services.chat import ChatSession

    session = ChatSession(
        assistant=mock_rag_assistant,
        thread_id=str(uuid4()),
        title="Test session",
    )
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

    _conv_id = _uuid4()
    _user_id = _uuid4()

    mock_conversation = MagicMock()
    mock_conversation.id = _conv_id
    mock_conversation.user_id = _user_id
    mock_conversation.title = "Test conversation"
    mock_conversation.is_archived = False
    mock_conversation.metadata_ = None

    mock_user = MagicMock()
    mock_user.id = _user_id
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
        patch("rag_api.providers.build_embeddings", return_value=mock_embedding_model),
        patch("rag_api.providers.build_chat_model", return_value=mock_chat_model),
        patch("rag_api.database.create_engine", return_value=MagicMock()),
        patch("rag_api.database.create_async_engine", return_value=MagicMock()),
        patch("rag_api.database.async_sessionmaker", return_value=MagicMock()),
        patch("rag_api.database.PGEngine", MagicMock()),
        # Patch lifespan dependencies at their source modules so reloads pick them up
        patch("psycopg_pool.AsyncConnectionPool"),
        patch("langgraph.checkpoint.postgres.aio.AsyncPostgresSaver") as mock_saver_cls,
        patch("langgraph.store.postgres.aio.AsyncPostgresStore") as mock_store_cls,
        patch("langfuse.langchain.CallbackHandler", return_value=mock_langfuse_handler),
        patch("rag_api.config.get_settings") as mock_settings,
    ):
        mock_saver_cls.return_value.setup = AsyncMock()
        mock_store_cls.return_value.setup = AsyncMock()

        from rag_api.config import Settings

        mock_settings.return_value = Settings()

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

            from rag_api.dependencies import (
                check_llm_rate_limit,
                check_m2m_rate_limit,
                get_async_db,
                get_current_user,
            )
            from rag_api.main import app

            app.dependency_overrides[get_async_db] = _mock_get_async_db
            app.dependency_overrides[get_current_user] = _mock_get_current_user
            app.dependency_overrides[check_llm_rate_limit] = lambda: None
            app.dependency_overrides[check_m2m_rate_limit] = lambda: None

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
# The DB URL is read from Settings().DATABASE_URI (one DB per environment).
# Mark tests with @pytest.mark.integration to use them.
# ---------------------------------------------------------------------------


def _test_db_url() -> str:
    """Use the DATABASE_URI from Settings — one DB per environment."""
    from rag_api.config import Settings

    return str(Settings().DATABASE_URI)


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
    Guard fixture: asserts all custom ORM tables exist (created by Alembic).
    Never creates or drops tables.
    """
    from sqlalchemy import inspect as sa_inspect

    from rag_api.models.db import Base

    existing = set(sa_inspect(pg_sync_engine).get_table_names())
    required = set(Base.metadata.tables.keys())
    missing = required - existing
    if missing:
        pytest.fail(
            f"Required tables missing: {sorted(missing)}. Run: alembic upgrade head"
        )
    yield
    # No teardown — tests must never alter the schema.


@pytest.fixture(scope="session")
def pg_engine_v2(pg_async_engine, pg_sync_engine):
    """Session-scoped PGEngine wrapping the test async engine (v2 API).
    Creates the rag_int_test collection table if it doesn't exist."""
    from langchain_postgres import PGEngine

    engine = PGEngine.from_engine(pg_async_engine)

    # Create rag_int_test table if missing (mirrors rag_api/dependencies.py).
    with pg_sync_engine.connect() as conn:
        exists = conn.execute(
            text(
                "SELECT 1 FROM information_schema.tables"
                " WHERE table_schema = 'public' AND table_name = 'rag_int_test'"
            )
        ).scalar()
    if not exists:
        import asyncio

        asyncio.run(engine.ainit_vectorstore_table("rag_int_test", 1536))

    return engine


@pytest.fixture
def pg_clean_tables(pg_sync_engine):
    """
    Tracks langchain_ids inserted during a test and DELETEs them in teardown.
    Tests (or fixtures) call pg_clean_tables(*ids) to register IDs for cleanup.
    No TRUNCATE — only the registered rows are removed.
    """
    ids_to_clean: list[str] = []

    def register(*ids: str):
        ids_to_clean.extend(ids)

    yield register

    if ids_to_clean:
        with pg_sync_engine.connect() as conn:
            for doc_id in ids_to_clean:
                conn.execute(
                    text("DELETE FROM rag_int_test WHERE langchain_id::text = :id"),
                    {"id": doc_id},
                )
            conn.commit()


@pytest.fixture
async def test_vector_store(pg_engine_v2, mock_embedding_model):
    """
    A real PGVectorStore connected to the test database (v2 API).
    Uses the mock embedding model to avoid OpenAI calls.
    Callers are responsible for registering inserted IDs with pg_clean_tables.
    """
    from langchain_postgres import PGVectorStore

    return await PGVectorStore.create(
        pg_engine_v2, mock_embedding_model, "rag_int_test"
    )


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
            "question": "What are neural networks made of?",
            "ground_truth": "They combine layers with activation functions such as softmax.",
            "context_keywords": ["layers", "softmax", "neural"],
        },
        {
            "question": "What is the gradient used for?",
            "ground_truth": "The gradient points in the direction in which the loss grows fastest.",
            "context_keywords": ["gradient", "direction", "loss"],
        },
        {
            "question": "What is the advantage of classical methods?",
            "ground_truth": "Classical methods, such as linear regression, are easy to interpret.",
            "context_keywords": ["regression", "interpret", "classical"],
        },
    ]
