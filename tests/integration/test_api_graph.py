"""
Integration tests: HTTP endpoint → real LangGraph execution.

Unlike the unit-level async_client fixture, here RAGAssistant is NOT replaced
with a MagicMock — the real LangGraph graph is compiled and executed for every
request.  Only the LLM, vector store, and database session are mocked.

Covers:
- POST /api/v1/chat/responses/ invokes the real graph and returns ResponseObject
- POST /api/v1/chat/responses/stream emits the 5 OpenAI-style SSE events
- Conversation continuation (conversation_id routing)
- Graph re-use across multiple turns (MemorySaver checkpointing)
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def http_integration_client(
    mock_vector_store,
    mock_chat_model,
    mock_router_model,
    mock_embedding_model,
    mock_langfuse_handler,
    mock_db_session_factory,
):
    """
    Async test client wired to a REAL RAGAssistant (real LangGraph, mock LLM/DB).

    The graph is compiled with MemorySaver so conversation state is preserved
    within a test without requiring PostgreSQL.  All external I/O is mocked:
    the LLM (mock_chat_model), vector store (mock_vector_store), and database
    session factory (mock_db_session_factory).

    get_chat_session is overridden to bypass CMS/DB title generation and
    conversation persistence — the test focuses on graph execution.
    """
    from langgraph.checkpoint.memory import MemorySaver

    _user_id = uuid4()
    mock_user = MagicMock()
    mock_user.id = _user_id
    mock_user.external_id = "dev-user"

    with (
        patch(
            "rag_api.services.ai.OpenAIEmbeddings", return_value=mock_embedding_model
        ),
        patch("rag_api.services.ai.init_chat_model", return_value=mock_chat_model),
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

        import importlib

        import rag_api.database
        import rag_api.main
        import rag_api.services.ai
        import rag_api.services.chat

        importlib.reload(rag_api.services.ai)
        importlib.reload(rag_api.database)
        importlib.reload(rag_api.services.chat)

        from rag_api.services.chat import CHECKPOINT_SERDE, ChatSession, RAGAssistant

        # Build the real assistant with MemorySaver so no PG pool is required.
        real_assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            checkpointer=MemorySaver(serde=CHECKPOINT_SERDE),
        )

        # Patch the class so lifespan() hands our pre-built instance to app.state.
        with patch("rag_api.services.chat.RAGAssistant", return_value=real_assistant):
            importlib.reload(rag_api.main)

            from rag_api.dependencies import (
                check_llm_rate_limit,
                get_chat_session,
                get_current_user,
            )
            from rag_api.main import app
            from rag_api.models.chat import CreateResponseRequest

            async def _mock_get_current_user():
                return mock_user

            # Override get_chat_session to bypass DB + title generation.
            # FastAPI injects `body` from the request body automatically.
            async def _mock_get_chat_session(body: CreateResponseRequest):
                thread_id = body.conversation_id or str(uuid4())
                return ChatSession(
                    assistant=real_assistant,
                    thread_id=thread_id,
                    title="Test session",
                )

            app.dependency_overrides[get_current_user] = _mock_get_current_user
            app.dependency_overrides[get_chat_session] = _mock_get_chat_session
            app.dependency_overrides[check_llm_rate_limit] = lambda: (
                None
            )  # Disable rate limiting for tests

            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                yield client

            app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 1. TestResponsesEndpointIntegration
# ---------------------------------------------------------------------------


class TestResponsesEndpointIntegration:
    """POST /api/v1/chat/responses/ — real graph, mock LLM."""

    async def test_post_response_returns_200_with_response_object(
        self, http_integration_client
    ):
        """Real LangGraph executes and endpoint returns a valid ResponseObject."""
        response = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={"input": "What neural networks are there?"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert "output_text" in data
        assert "conversation_id" in data
        assert isinstance(data["output"], list)
        assert len(data["output"]) == 1
        assert data["output"][0]["type"] == "message"

    async def test_post_response_output_text_matches_mock_llm(
        self, http_integration_client, sample_ai_message
    ):
        """output_text equals what the mock LLM returns."""
        response = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={"input": "What is the gradient used for?"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["output_text"] == sample_ai_message.content

    async def test_post_response_sources_is_list(self, http_integration_client):
        """sources field is a list (may be empty when mock LLM doesn't trigger retrieval)."""
        response = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={"input": "What is a kernel?"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["sources"], list)

    async def test_post_response_conversation_id_is_set(self, http_integration_client):
        """conversation_id is populated in the response."""
        response = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={"input": "What optimizers are there in machine learning?"},
        )

        assert response.status_code == 200
        assert response.json()["conversation_id"]


# ---------------------------------------------------------------------------
# 2. TestStreamingIntegration
# ---------------------------------------------------------------------------


class TestStreamingIntegration:
    """POST /api/v1/chat/responses/stream — SSE event sequence."""

    @staticmethod
    def _parse_sse(raw: bytes) -> list[dict]:
        """Parse SSE frames into a list of {event, data} dicts."""
        events = []
        current: dict = {}
        for line in raw.decode().splitlines():
            if line.startswith("event: "):
                current["event"] = line[len("event: ") :]
            elif line.startswith("data: "):
                payload = line[len("data: ") :]
                try:
                    current["data"] = json.loads(payload)
                except json.JSONDecodeError:
                    current["data"] = payload
            elif line == "" and current:
                events.append(current)
                current = {}
        if current:
            events.append(current)
        return events

    async def test_stream_emits_at_least_4_sse_events(self, http_integration_client):
        """SSE stream emits at least 4 events (created, item_added, text.done, done)."""
        response = await http_integration_client.post(
            "/api/v1/chat/responses/stream",
            json={"input": "What is pruning?"},
        )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")
        events = self._parse_sse(response.content)
        event_names = [e["event"] for e in events]
        assert "response.created" in event_names
        assert "response.output_item.added" in event_names
        assert "response.done" in event_names
        assert len(events) >= 4

    async def test_stream_response_done_has_valid_response_object(
        self, http_integration_client
    ):
        """The response.done SSE event carries a complete ResponseObject."""
        response = await http_integration_client.post(
            "/api/v1/chat/responses/stream",
            json={"input": "How is attention used?"},
        )

        assert response.status_code == 200
        events = self._parse_sse(response.content)
        done_events = [e for e in events if e["event"] == "response.done"]
        assert len(done_events) == 1

        done_data = done_events[0]["data"]
        response_obj = done_data["response"]
        assert "conversation_id" in response_obj
        assert "output_text" in response_obj
        assert isinstance(response_obj["sources"], list)

    async def test_stream_response_created_has_in_progress_status(
        self, http_integration_client
    ):
        """The response.created event has status=in_progress."""
        response = await http_integration_client.post(
            "/api/v1/chat/responses/stream",
            json={"input": "What is dropout?"},
        )

        events = self._parse_sse(response.content)
        created_events = [e for e in events if e["event"] == "response.created"]
        assert len(created_events) == 1
        assert created_events[0]["data"]["response"]["status"] == "in_progress"


# ---------------------------------------------------------------------------
# 3. TestConversationContinuationIntegration
# ---------------------------------------------------------------------------


class TestConversationContinuationIntegration:
    """Conversation continuation via conversation_id in the request body."""

    async def test_second_request_with_conversation_id_uses_same_thread(
        self, http_integration_client
    ):
        """
        Passing conversation_id on the second request reuses the same LangGraph
        thread — so the graph receives prior conversation history in its state.
        """
        # First request — get conversation_id from the response
        r1 = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={"input": "What is the gradient?"},
        )
        assert r1.status_code == 200
        conv_id = r1.json()["conversation_id"]
        assert conv_id

        # Second request — continue the conversation
        r2 = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={
                "input": "And what is it used for?",
                "conversation_id": conv_id,
            },
        )
        assert r2.status_code == 200
        # Same thread → same conversation_id in response
        assert r2.json()["conversation_id"] == conv_id

    async def test_multiple_turns_all_return_200(self, http_integration_client):
        """Three sequential turns in the same conversation all return 200."""
        r1 = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={"input": "What is batch norm?"},
        )
        conv_id = r1.json()["conversation_id"]

        for question in ["Where is it applied?", "Does it have drawbacks?"]:
            r = await http_integration_client.post(
                "/api/v1/chat/responses/",
                json={"input": question, "conversation_id": conv_id},
            )
            assert r.status_code == 200

    async def test_different_conversations_have_different_ids(
        self, http_integration_client
    ):
        """Two requests without conversation_id start independent conversations."""
        r1 = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={"input": "What is a kernel?"},
        )
        r2 = await http_integration_client.post(
            "/api/v1/chat/responses/",
            json={"input": "What is softmax?"},
        )
        assert r1.json()["conversation_id"] != r2.json()["conversation_id"]
