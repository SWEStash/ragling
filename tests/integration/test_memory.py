"""
Integration tests for the long-term memory feature.

Tests three layers:
1. Graph-level: load_memories node reads InMemoryStore → injects user_memory_context
   into state → memory appears in LLM system prompt.
2. API-level (CRUD): Memory HTTP endpoints create/list/delete via InMemoryStore.
3. Full loop: seed memory via API → graph execution uses it in system prompt.

External services (LLM, vector store, DB) are mocked. The LangGraph graph is
real — compiled and executed for every test. Store uses InMemoryStore (no DB).
"""

import importlib
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from tests.helpers import _setup_casual_path

pytestmark = pytest.mark.integration

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TEST_USER_ID = "test-user-mem-123"
_TEST_USER_B_ID = "test-user-mem-456"


def _system_contents(prompt) -> str:
    """Concatenate content of all SystemMessages in a prompt list."""
    return "\n".join(m.content for m in prompt if m.type == "system")


_MEMORY_ITEMS = [
    ("name", {"content": "The user's name is Sam", "category": "identity"}),
    ("field", {"content": "Works with sensor data", "category": "identity"}),
    (
        "interest",
        {"content": "Is interested in decision trees", "category": "preference"},
    ),
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def memory_store():
    """In-memory store for testing memory features without PostgreSQL."""
    return InMemoryStore()


@pytest.fixture
async def seeded_memory_store(memory_store):
    """InMemoryStore pre-loaded with 3 test memories for _TEST_USER_ID."""
    ns = ("memory", _TEST_USER_ID)
    for key, value in _MEMORY_ITEMS:
        await memory_store.aput(ns, key, value)
    return memory_store


@pytest.fixture
def memory_assistant(
    mock_vector_store,
    mock_chat_model,
    mock_router_model,
    mock_db_session_factory,
    seeded_memory_store,
):
    """RAGAssistant with real LangGraph, mock LLM, and seeded InMemoryStore."""
    from rag_api.services.chat import CHECKPOINT_SERDE, RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        router_model=mock_router_model,
        db_session_factory=mock_db_session_factory,
        checkpointer=MemorySaver(serde=CHECKPOINT_SERDE),
        store=seeded_memory_store,
        callback_handler=None,
        score_threshold=0.3,
    )


@pytest.fixture
def no_store_assistant(
    mock_vector_store, mock_chat_model, mock_router_model, mock_db_session_factory
):
    """RAGAssistant with store=None — no memory support."""
    from rag_api.services.chat import CHECKPOINT_SERDE, RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        router_model=mock_router_model,
        db_session_factory=mock_db_session_factory,
        checkpointer=MemorySaver(serde=CHECKPOINT_SERDE),
        store=None,
        callback_handler=None,
        score_threshold=0.3,
    )


# ---------------------------------------------------------------------------
# 1. TestLoadMemoriesNode — graph-level memory injection
# ---------------------------------------------------------------------------


class TestLoadMemoriesNode:
    """load_memories node reads store and injects user_memory_context into state."""

    async def test_load_memories_injects_context_into_state(
        self, memory_assistant, mock_router_model, mock_chat_model
    ):
        """Seeded memories appear in user_memory_context after graph invoke."""
        _setup_casual_path(mock_router_model, "Hello Sam!")
        config = {"configurable": {"thread_id": "mem-ctx-1", "user_id": _TEST_USER_ID}}

        result = await memory_assistant.invoke("Hello", config=config)

        assert "messages" in result
        # Verify state contains memory context
        state = (await memory_assistant.graph.aget_state(config)).values
        memory_ctx = state.get("user_memory_context", "")
        assert "The user's name is Sam" in memory_ctx
        assert "Works with sensor data" in memory_ctx
        assert "Is interested in decision trees" in memory_ctx

    async def test_memory_context_included_in_system_prompt(
        self, memory_assistant, mock_router_model, mock_chat_model
    ):
        """LLM receives system message containing user memory context."""
        _setup_casual_path(mock_router_model, "Hello Sam!")
        config = {
            "configurable": {"thread_id": "mem-prompt-1", "user_id": _TEST_USER_ID}
        }

        await memory_assistant.invoke("Hello", config=config)

        # Capture the args passed to the router's structured output ainvoke
        router_structured = mock_router_model.with_structured_output.return_value
        prompt = router_structured.ainvoke.call_args[0][0]
        system_text = _system_contents(prompt)
        assert "Known information about this user" in system_text
        assert "The user's name is Sam" in system_text

    async def test_no_store_returns_empty_memory_context(
        self, no_store_assistant, mock_router_model, mock_chat_model
    ):
        """Assistant with store=None produces empty user_memory_context."""
        _setup_casual_path(mock_router_model, "Hello!")
        config = {
            "configurable": {"thread_id": "mem-nostore-1", "user_id": _TEST_USER_ID}
        }

        await no_store_assistant.invoke("Hello", config=config)

        state = (await no_store_assistant.graph.aget_state(config)).values
        assert state.get("user_memory_context", "") == ""

    async def test_no_user_id_returns_empty_memory_context(
        self, memory_assistant, mock_router_model, mock_chat_model
    ):
        """Session without user_id produces empty user_memory_context."""
        _setup_casual_path(mock_router_model, "Hello!")
        config = {"configurable": {"thread_id": "mem-nouid-1"}}

        await memory_assistant.invoke("Hello", config=config)

        state = (await memory_assistant.graph.aget_state(config)).values
        assert state.get("user_memory_context", "") == ""

    async def test_memory_context_survives_multi_turn(
        self, memory_assistant, mock_router_model, mock_chat_model
    ):
        """Memory context is loaded on every turn, not just the first."""
        _setup_casual_path(mock_router_model, "Hello Sam!")
        config = {
            "configurable": {"thread_id": "mem-multi-1", "user_id": _TEST_USER_ID}
        }

        await memory_assistant.invoke("Hello", config=config)

        # Capture first turn's system prompt from router
        router_structured = mock_router_model.with_structured_output.return_value
        turn1_prompt = router_structured.ainvoke.call_args[0][0]
        assert "The user's name is Sam" in _system_contents(turn1_prompt)

        # Reset mock for second turn
        _setup_casual_path(mock_router_model, "Sure, Sam.")
        await memory_assistant.invoke("Can you repeat that?", config=config)

        # Second turn also has memory in system prompt
        turn2_prompt = router_structured.ainvoke.call_args[0][0]
        assert "The user's name is Sam" in _system_contents(turn2_prompt)

    async def test_different_users_get_different_memories(
        self,
        mock_vector_store,
        mock_router_model,
        mock_chat_model,
        mock_db_session_factory,
    ):
        """Each user sees only their own memories."""
        from rag_api.services.chat import CHECKPOINT_SERDE, RAGAssistant

        store = InMemoryStore()
        await store.aput(
            ("memory", "user-A"),
            "name",
            {"content": "Se llama Ana", "category": "identity"},
        )
        await store.aput(
            ("memory", "user-B"),
            "name",
            {"content": "Their name is Bruno", "category": "identity"},
        )

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            checkpointer=MemorySaver(serde=CHECKPOINT_SERDE),
            store=store,
            callback_handler=None,
        )

        # User A
        _setup_casual_path(mock_router_model, "Hello Ana!")
        config_a = {"configurable": {"thread_id": "iso-a", "user_id": "user-A"}}
        await assistant.invoke("Hello", config=config_a)

        state_a = (await assistant.graph.aget_state(config_a)).values
        assert "Se llama Ana" in state_a.get("user_memory_context", "")
        assert "Their name is Bruno" not in state_a.get("user_memory_context", "")

        # User B
        _setup_casual_path(mock_router_model, "Hello Bruno!")
        config_b = {"configurable": {"thread_id": "iso-b", "user_id": "user-B"}}
        await assistant.invoke("Hello", config=config_b)

        state_b = (await assistant.graph.aget_state(config_b)).values
        assert "Their name is Bruno" in state_b.get("user_memory_context", "")
        assert "Se llama Ana" not in state_b.get("user_memory_context", "")


# ---------------------------------------------------------------------------
# 2. TestMemoryAPIIntegration — HTTP CRUD endpoints
# ---------------------------------------------------------------------------


@pytest.fixture
async def memory_http_client(
    mock_vector_store,
    mock_chat_model,
    mock_router_model,
    mock_embedding_model,
    mock_langfuse_handler,
    mock_db_session_factory,
):
    """
    Async test client with InMemoryStore wired into app.state.store.

    Real LangGraph graph + mock LLM. Memory CRUD endpoints use the real
    InMemoryStore. get_current_user returns a mock user with a known ID.
    """
    _user_id = uuid4()
    mock_user = MagicMock()
    mock_user.id = _user_id
    mock_user.external_id = "mem-test-user"

    store = InMemoryStore()

    with (
        patch("rag_api.providers.build_embeddings", return_value=mock_embedding_model),
        patch("rag_api.providers.build_chat_model", return_value=mock_chat_model),
        patch("rag_api.database.create_engine", return_value=MagicMock()),
        patch("rag_api.database.create_async_engine", return_value=MagicMock()),
        patch("rag_api.database.async_sessionmaker", return_value=MagicMock()),
        patch("rag_api.database.PGEngine", MagicMock()),
        patch("psycopg_pool.AsyncConnectionPool"),
        patch("langgraph.checkpoint.postgres.aio.AsyncPostgresSaver") as mock_saver_cls,
        patch("langgraph.store.postgres.aio.AsyncPostgresStore") as mock_store_cls,
        patch("langfuse.langchain.CallbackHandler", return_value=mock_langfuse_handler),
        patch("rag_api.config.get_settings") as mock_settings_fn,
    ):
        mock_saver_cls.return_value.setup = AsyncMock()
        mock_store_cls.return_value.setup = AsyncMock()

        from rag_api.config import Settings

        mock_settings_fn.return_value = Settings()

        import rag_api.database
        import rag_api.main
        import rag_api.services.ai
        import rag_api.services.chat

        importlib.reload(rag_api.services.ai)
        importlib.reload(rag_api.database)
        importlib.reload(rag_api.services.chat)

        from rag_api.services.chat import CHECKPOINT_SERDE, ChatSession, RAGAssistant

        real_assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            checkpointer=MemorySaver(serde=CHECKPOINT_SERDE),
            store=store,
        )

        with patch("rag_api.services.chat.RAGAssistant", return_value=real_assistant):
            importlib.reload(rag_api.main)

            from rag_api.dependencies import (
                check_llm_rate_limit,
                get_chat_session,
                get_current_user,
            )
            from rag_api.main import app
            from rag_api.models.chat import CreateResponseRequest

            # Wire InMemoryStore to app.state so memory router can access it
            app.state.store = store

            async def _mock_get_current_user():
                return mock_user

            async def _mock_get_chat_session(body: CreateResponseRequest):
                thread_id = body.conversation_id or str(uuid4())
                return ChatSession(
                    assistant=real_assistant,
                    thread_id=thread_id,
                    title="Test session",
                    user_id=str(mock_user.id),
                )

            app.dependency_overrides[get_current_user] = _mock_get_current_user
            app.dependency_overrides[get_chat_session] = _mock_get_chat_session
            app.dependency_overrides[check_llm_rate_limit] = lambda: None

            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                yield client, mock_user, store

            app.dependency_overrides.clear()


class TestMemoryAPIIntegration:
    """Memory CRUD endpoints with InMemoryStore."""

    async def test_put_memory_creates_entry(self, memory_http_client):
        client, mock_user, _ = memory_http_client
        resp = await client.put(
            "/api/v1/chat/memory/name",
            json={
                "key": "name",
                "content": "The user's name is Sam",
                "category": "identity",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["key"] == "name"
        assert data["content"] == "The user's name is Sam"
        assert data["category"] == "identity"

    async def test_list_memories_returns_created_items(self, memory_http_client):
        client, mock_user, _ = memory_http_client
        for key, value in _MEMORY_ITEMS:
            await client.put(
                f"/api/v1/chat/memory/{key}",
                json={
                    "key": key,
                    "content": value["content"],
                    "category": value["category"],
                },
            )

        resp = await client.get("/api/v1/chat/memory/")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["items"]) == 3
        keys = {item["key"] for item in data["items"]}
        assert keys == {"name", "field", "interest"}

    async def test_put_memory_upserts_existing(self, memory_http_client):
        client, mock_user, _ = memory_http_client
        await client.put(
            "/api/v1/chat/memory/name",
            json={
                "key": "name",
                "content": "Their name is Sam",
                "category": "identity",
            },
        )
        await client.put(
            "/api/v1/chat/memory/name",
            json={"key": "name", "content": "Se llama Pedro", "category": "identity"},
        )

        resp = await client.get("/api/v1/chat/memory/")
        data = resp.json()
        name_items = [i for i in data["items"] if i["key"] == "name"]
        assert len(name_items) == 1
        assert name_items[0]["content"] == "Se llama Pedro"

    async def test_delete_memory_removes_entry(self, memory_http_client):
        client, mock_user, _ = memory_http_client
        await client.put(
            "/api/v1/chat/memory/name",
            json={
                "key": "name",
                "content": "Their name is Sam",
                "category": "identity",
            },
        )
        resp = await client.delete("/api/v1/chat/memory/name")
        assert resp.status_code == 204

        resp = await client.get("/api/v1/chat/memory/")
        data = resp.json()
        keys = {item["key"] for item in data["items"]}
        assert "name" not in keys

    async def test_delete_nonexistent_memory_returns_204(self, memory_http_client):
        client, _, _ = memory_http_client
        resp = await client.delete("/api/v1/chat/memory/nonexistent-key")
        assert resp.status_code == 204

    async def test_memory_store_unavailable_returns_503(self, memory_http_client):
        client, _, _ = memory_http_client
        from rag_api.main import app

        original_store = app.state.store
        app.state.store = None
        try:
            resp = await client.get("/api/v1/chat/memory/")
            assert resp.status_code == 503
        finally:
            app.state.store = original_store


# ---------------------------------------------------------------------------
# 3. TestMemoryInGraphViaAPI — full loop: seed via API → graph uses it
# ---------------------------------------------------------------------------


class TestMemoryInGraphViaAPI:
    """Seed memory via CRUD → ask question → memory appears in LLM prompt."""

    async def test_seeded_memory_appears_in_graph_execution(
        self, memory_http_client, mock_router_model
    ):
        client, mock_user, _ = memory_http_client

        # Seed memory via API
        await client.put(
            "/api/v1/chat/memory/name",
            json={
                "key": "name",
                "content": "The user's name is Sam",
                "category": "identity",
            },
        )

        # Configure mock LLM for casual answer
        _setup_casual_path(mock_router_model, "Hello Sam!")

        # Ask a question — the graph should load the seeded memory
        resp = await client.post(
            "/api/v1/chat/responses/",
            json={"input": "Hello!"},
        )
        assert resp.status_code == 200

        # Verify the router received memory in system prompt
        router_structured = mock_router_model.with_structured_output.return_value
        prompt = router_structured.ainvoke.call_args[0][0]
        system_text = _system_contents(prompt)
        assert "Known information about this user" in system_text
        assert "The user's name is Sam" in system_text
