"""
Unit tests for LLM generation components.

Tests cover the logic *around* LLM calls — prompt construction,
response parsing, streaming SSE formatting, source extraction, and
model configuration — without calling real AI services.

Modules under test:
- rag_api/services/chat.py — RAGAssistant (prompt building in generate &
  query_or_respond), ChatSession (ask, ask_stream, _format_stream_event)
- rag_api/models/chat.py  — CompletionResponse validation
- rag_api/services/ai.py  — AzureChatOpenAI instantiation parameters

All external services (Azure OpenAI, PostgreSQL, Langfuse) are mocked.
"""

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _make_tool_call_response(query: str = "redes", call_id: str = "call_1"):
    return AIMessage(
        content="",
        id=f"msg-{uuid4()}",
        tool_calls=[
            {"name": "retrieve", "args": {"query": query}, "id": call_id, "type": "tool_call"}
        ],
    )


def _make_direct_response(content: str = "Direct answer"):
    return AIMessage(content=content, id=f"msg-{uuid4()}")


def _setup_retrieval_path(mock_chat_model, query="networks", final_answer="Final answer"):
    """Configure mocks for the full retrieval → generate path."""
    tool_msg = _make_tool_call_response(query=query)
    final_msg = _make_direct_response(final_answer)
    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=tool_msg)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return tool_msg, final_msg


def _setup_direct_answer(mock_chat_model, content="Hello"):
    direct_msg = _make_direct_response(content)
    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=direct_msg)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    return direct_msg


@pytest.fixture
def rag_assistant(mock_vector_store, mock_chat_model):
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        callback_handler=None,
        score_threshold=0.3,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 1. PROMPT CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════


class TestQueryOrRespondPrompt:
    """Verify the prompt that query_or_respond sends to the LLM."""

    async def test_system_message_is_first(self, rag_assistant, mock_chat_model):
        """The Asistente identity system message must be the first element."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "prompt-sys-first"}}

        await rag_assistant.invoke("Hello", config=config)

        prompt = mock_chat_model.bind_tools.return_value.ainvoke.call_args[0][0]
        assert isinstance(prompt[0], SystemMessage)

    async def test_system_message_contains_identity(self, rag_assistant, mock_chat_model):
        """System message must contain the assistant's name and personality."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "prompt-identity"}}

        await rag_assistant.invoke("Hello", config=config)

        sys_content = mock_chat_model.bind_tools.return_value.ainvoke.call_args[0][0][0].content
        assert "Asistente" in sys_content
        assert "joyful" in sys_content
        assert "helpful" in sys_content

    async def test_human_message_follows_system(self, rag_assistant, mock_chat_model):
        """The user message should come right after the system message."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "prompt-human-pos"}}

        await rag_assistant.invoke("What networks are there?", config=config)

        prompt = mock_chat_model.bind_tools.return_value.ainvoke.call_args[0][0]
        assert isinstance(prompt[1], HumanMessage)
        assert prompt[1].content == "What networks are there?"

    async def test_bind_tools_called_with_retrieve(self, rag_assistant, mock_chat_model):
        """query_or_respond must bind the retrieve tool to the model."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "prompt-bind-tools"}}

        await rag_assistant.invoke("test", config=config)

        mock_chat_model.bind_tools.assert_called_once()
        tools_arg = mock_chat_model.bind_tools.call_args[0][0]
        assert len(tools_arg) == 1
        assert tools_arg[0].name == "retrieve"


class TestGeneratePrompt:
    """Verify the prompt that the generate node sends to the LLM."""

    async def test_context_injected_into_system_message(
        self, rag_assistant, mock_chat_model, sample_documents
    ):
        """Retrieved document content must appear in generate's system message."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "gen-ctx-inject"}}

        await rag_assistant.invoke("query", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        sys_content = prompt[0].content
        for doc in sample_documents:
            assert doc.page_content in sys_content

    async def test_system_message_has_qa_instructions(self, rag_assistant, mock_chat_model):
        """Generate's system prompt must include QA task instructions."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "gen-qa-instr"}}

        await rag_assistant.invoke("query", config=config)

        sys_content = mock_chat_model.ainvoke.call_args[0][0][0].content
        assert "question-answering" in sys_content
        assert "don't know" in sys_content

    async def test_conversation_excludes_tool_calling_ai_messages(
        self, rag_assistant, mock_chat_model
    ):
        """AI messages that triggered tool calls must be excluded from the
        conversation portion of generate's prompt."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "gen-filter-tc"}}

        await rag_assistant.invoke("query", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        ai_msgs = [m for m in prompt if isinstance(m, AIMessage)]
        for msg in ai_msgs:
            assert not msg.tool_calls

    async def test_conversation_includes_human_messages(self, rag_assistant, mock_chat_model):
        """Human messages must be forwarded to generate."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "gen-human-fwd"}}

        await rag_assistant.invoke("What is a kernel?", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        human_msgs = [m for m in prompt if isinstance(m, HumanMessage)]
        assert len(human_msgs) >= 1
        assert any("kernel" in m.content for m in human_msgs)

    async def test_tool_messages_excluded_from_conversation(self, rag_assistant, mock_chat_model):
        """ToolMessages must NOT appear in generate's conversation prompt."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "gen-no-tool-msg"}}

        await rag_assistant.invoke("query", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        tool_msgs = [m for m in prompt if isinstance(m, ToolMessage)]
        assert tool_msgs == []

    async def test_multi_turn_conversation_preserved_in_generate(
        self, rag_assistant, mock_chat_model
    ):
        """Across multiple turns, generate should see the full conversation
        (minus tool-calling AI messages)."""
        config = {"configurable": {"thread_id": "gen-multi-turn"}}

        # Turn 1: direct answer
        _setup_direct_answer(mock_chat_model, "Hello, I am Asistente")
        await rag_assistant.invoke("Hello", config=config)

        # Turn 2: retrieval path
        _setup_retrieval_path(mock_chat_model, final_answer="A kernel is a function.")
        await rag_assistant.invoke("What is a kernel?", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        human_msgs = [m for m in prompt if isinstance(m, HumanMessage)]
        # Both turns' human messages should be present
        assert len(human_msgs) == 2

    async def test_context_from_empty_retrieval_is_empty_string(
        self, rag_assistant, mock_chat_model, mock_vector_store
    ):
        """When retrieval returns no docs, the context portion of the system
        message should be empty (no placeholder text injected)."""
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(return_value=[])
        _setup_retrieval_path(mock_chat_model, final_answer="I do not know.")
        config = {"configurable": {"thread_id": "gen-empty-ctx"}}

        await rag_assistant.invoke("Quantum physics?", config=config)

        sys_content = mock_chat_model.ainvoke.call_args[0][0][0].content
        # The system message should end with the instructions + two newlines
        # and no document content after them
        assert sys_content.endswith("\n\n")


# ═══════════════════════════════════════════════════════════════════════════
# 2. RESPONSE PARSING & SOURCE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════


class TestChatSessionResponseParsing:
    """Test ChatSession.ask() response structure and source extraction."""

    async def test_ask_returns_ai_message_and_sources(self, mock_chat_session):
        message, sources = await mock_chat_session.ask("question")
        assert isinstance(message, AIMessage)
        assert isinstance(sources, list)

    async def test_ask_extracts_sources_from_context(self, mock_chat_session):
        """Sources should be extracted from doc.metadata['source']."""
        docs = [
            Document(page_content="a", metadata={"source": "https://example.com/a"}),
            Document(page_content="b", metadata={"source": "https://example.com/b"}),
        ]
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "context": docs,
            }
        )
        _, sources = await mock_chat_session.ask("query")
        assert set(sources) == {"https://example.com/a", "https://example.com/b"}

    async def test_ask_deduplicates_sources(self, mock_chat_session):
        """Duplicate source URLs must be deduplicated."""
        same_url = "https://example.com/dup"
        docs = [
            Document(page_content="a", metadata={"source": same_url}),
            Document(page_content="b", metadata={"source": same_url}),
            Document(page_content="c", metadata={"source": same_url}),
        ]
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "context": docs,
            }
        )
        _, sources = await mock_chat_session.ask("query")
        assert len(sources) == 1
        assert sources[0] == same_url

    async def test_ask_returns_empty_sources_when_no_context(self, mock_chat_session):
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "context": [],
            }
        )
        _, sources = await mock_chat_session.ask("hola")
        assert sources == []

    async def test_ask_handles_missing_context_key(self, mock_chat_session):
        """When invoke returns no 'context' key, sources should be empty."""
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
            }
        )
        _, sources = await mock_chat_session.ask("hola")
        assert sources == []

    async def test_ask_returns_last_message(self, mock_chat_session):
        """ask() should return the last message from the response."""
        expected = AIMessage(content="final answer", id="final-id")
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [
                    HumanMessage(content="q"),
                    AIMessage(content="intermediate", id="mid"),
                    expected,
                ],
                "context": [],
            }
        )
        msg, _ = await mock_chat_session.ask("q")
        assert msg.content == "final answer"
        assert msg.id == "final-id"


class TestCompletionResponseValidation:
    """Test the CompletionResponse Pydantic model."""

    def test_valid_response(self):
        from rag_api.models.chat import CompletionResponse

        resp = CompletionResponse(
            message="Hello",
            message_id="msg-123",
            thread_id="thread-456",
            sources=["https://example.com/a"],
        )
        assert resp.message == "Hello"
        assert resp.message_id == "msg-123"
        assert resp.thread_id == "thread-456"
        assert len(resp.sources) == 1
        assert isinstance(resp.created, datetime)

    def test_empty_sources_is_valid(self):
        from rag_api.models.chat import CompletionResponse

        resp = CompletionResponse(
            message="No context",
            message_id="msg-1",
            thread_id="t-1",
            sources=[],
        )
        assert resp.sources == []

    def test_multiple_sources(self):
        from rag_api.models.chat import CompletionResponse

        urls = [
            "https://example.com/a",
            "https://example.com/b",
            "https://example.com/c",
        ]
        resp = CompletionResponse(
            message="r", message_id="m", thread_id="t", sources=urls
        )
        assert len(resp.sources) == 3

    def test_invalid_source_url_rejected(self):
        from rag_api.models.chat import CompletionResponse
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            CompletionResponse(
                message="r",
                message_id="m",
                thread_id="t",
                sources=["not-a-url"],
            )

    def test_created_defaults_to_now(self):
        from rag_api.models.chat import CompletionResponse

        before = datetime.now()
        resp = CompletionResponse(
            message="r", message_id="m", thread_id="t", sources=[]
        )
        after = datetime.now()
        assert before <= resp.created <= after

    def test_original_input_optional(self):
        from rag_api.models.chat import CompletionResponse, CompletionInput

        # Without original_input
        resp1 = CompletionResponse(
            message="r", message_id="m", thread_id="t", sources=[]
        )
        assert resp1.original_input is None

        # With original_input
        inp = CompletionInput(message="question", thread_id="t-1")
        resp2 = CompletionResponse(
            message="r", message_id="m", thread_id="t", sources=[], original_input=inp
        )
        assert resp2.original_input.message == "question"


class TestCompletionInputValidation:
    """Test the CompletionInput Pydantic model."""

    def test_message_required(self):
        from rag_api.models.chat import CompletionInput
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            CompletionInput()

    def test_thread_id_optional(self):
        from rag_api.models.chat import CompletionInput

        inp = CompletionInput(message="hola")
        assert inp.thread_id is None

    def test_with_thread_id(self):
        from rag_api.models.chat import CompletionInput

        inp = CompletionInput(message="hola", thread_id="abc-123")
        assert inp.thread_id == "abc-123"


# ═══════════════════════════════════════════════════════════════════════════
# 3. STREAMING SSE FORMATTING
# ═══════════════════════════════════════════════════════════════════════════


class TestFormatStreamEvent:
    """Test ChatSession._format_stream_event() SSE formatting."""

    def test_basic_event(self):
        from rag_api.services.chat import ChatSession

        result = ChatSession._format_stream_event("ai_message", "Hello")
        assert result == "event: ai_message\ndata: Hola\n\n"

    def test_multiline_data(self):
        from rag_api.services.chat import ChatSession

        result = ChatSession._format_stream_event("ai_message", "line1\nline2")
        assert result == "event: ai_message\ndata: line1\ndata: line2\n\n"

    def test_metadata_event_with_json(self):
        from rag_api.services.chat import ChatSession

        data = json.dumps({"thread_id": "t-1", "message_id": "m-1"})
        result = ChatSession._format_stream_event("metadata", data)
        assert result.startswith("event: metadata\n")
        assert "thread_id" in result

    def test_sources_event(self):
        from rag_api.services.chat import ChatSession

        sources = json.dumps(["https://example.com/a", "https://example.com/b"])
        result = ChatSession._format_stream_event("sources", sources)
        assert result.startswith("event: sources\n")
        assert "example.com/a" in result

    def test_empty_data(self):
        from rag_api.services.chat import ChatSession

        result = ChatSession._format_stream_event("ai_message", "")
        assert result == "event: ai_message\ndata: \n\n"

    def test_event_ends_with_double_newline(self):
        """SSE spec requires events to end with \\n\\n."""
        from rag_api.services.chat import ChatSession

        result = ChatSession._format_stream_event("test", "data")
        assert result.endswith("\n\n")


class TestAskStream:
    """Test the full ask_stream() SSE event sequence."""

    @pytest.fixture
    def streaming_session(self, mock_rag_assistant):
        """ChatSession wired to a mock assistant that yields chunks."""
        from rag_api.services.chat import ChatSession

        session = ChatSession.__new__(ChatSession)
        session.assistant = mock_rag_assistant
        session.thread_id = "stream-thread-1"
        session.graph_config = {
            "configurable": {"thread_id": session.thread_id},
        }
        return session

    async def test_stream_yields_ai_message_events(self, streaming_session):
        """Streaming should yield at least one ai_message event."""
        events = []
        async for event in streaming_session.ask_stream("question"):
            events.append(event)

        ai_events = [e for e in events if e.startswith("event: ai_message")]
        assert len(ai_events) >= 1

    async def test_stream_ends_with_metadata_and_sources(self, streaming_session):
        """The last two events should be metadata and sources."""
        events = []
        async for event in streaming_session.ask_stream("question"):
            events.append(event)

        assert len(events) >= 2
        assert events[-2].startswith("event: metadata")
        assert events[-1].startswith("event: sources")

    async def test_stream_metadata_contains_thread_id(self, streaming_session):
        events = []
        async for event in streaming_session.ask_stream("question"):
            events.append(event)

        metadata_event = [e for e in events if e.startswith("event: metadata")][0]
        # Extract data line
        data_line = [l for l in metadata_event.split("\n") if l.startswith("data:")][0]
        data_json = json.loads(data_line[len("data: "):])
        assert data_json["thread_id"] == "stream-thread-1"

    async def test_stream_metadata_contains_created_timestamp(self, streaming_session):
        events = []
        async for event in streaming_session.ask_stream("question"):
            events.append(event)

        metadata_event = [e for e in events if e.startswith("event: metadata")][0]
        data_line = [l for l in metadata_event.split("\n") if l.startswith("data:")][0]
        data_json = json.loads(data_line[len("data: "):])
        assert "created" in data_json
        # Should be a valid ISO format timestamp
        datetime.fromisoformat(data_json["created"])

    async def test_stream_sources_is_json_list(self, streaming_session):
        events = []
        async for event in streaming_session.ask_stream("question"):
            events.append(event)

        sources_event = [e for e in events if e.startswith("event: sources")][0]
        data_line = [l for l in sources_event.split("\n") if l.startswith("data:")][0]
        sources = json.loads(data_line[len("data: "):])
        assert isinstance(sources, list)


# ═══════════════════════════════════════════════════════════════════════════
# 4. MODEL CONFIGURATION & GENERATION PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════


def _reload_ai_module_with_mock():
    """Reload rag_api.services.ai under patches and return the AzureChatOpenAI mock.

    The module executes side effects at import time so we must:
    1. Clear the lru_cache on get_settings
    2. Remove the module from sys.modules so reload actually re-executes it
    3. Patch constructors at the *source* package (langchain_openai) before
       the re-import, since the module uses ``from langchain_openai import ...``
    """
    import importlib
    import sys

    from rag_api.config import get_settings

    get_settings.cache_clear()

    with (
        patch("langchain_openai.AzureChatOpenAI") as MockAzureChat,
        patch("langchain_openai.AzureOpenAIEmbeddings"),
    ):
        sys.modules.pop("rag_api.services.ai", None)
        import rag_api.services.ai  # noqa: F811

        return MockAzureChat


class TestModelConfiguration:
    """Verify AzureChatOpenAI is instantiated with the correct parameters."""

    def test_chat_model_temperature(self):
        """Chat model should use temperature=0 for deterministic output."""
        mock = _reload_ai_module_with_mock()
        assert mock.call_args.kwargs.get("temperature") == 0

    def test_chat_model_streaming_enabled(self):
        """Chat model should have streaming=True."""
        mock = _reload_ai_module_with_mock()
        assert mock.call_args.kwargs.get("streaming") is True

    def test_chat_model_max_retries(self):
        """Chat model should be configured with max_retries=2."""
        mock = _reload_ai_module_with_mock()
        assert mock.call_args.kwargs.get("max_retries") == 2

    def test_chat_model_max_tokens_unbounded(self):
        """Chat model should have max_tokens=None (no artificial limit)."""
        mock = _reload_ai_module_with_mock()
        assert mock.call_args.kwargs.get("max_tokens") is None

    def test_chat_model_deployment_name(self):
        """Chat model should use the configured deployment name."""
        mock = _reload_ai_module_with_mock()
        assert mock.call_args.kwargs.get("azure_deployment") == "gpt-4o-mini"


class TestRAGAssistantConfig:
    """Verify RAGAssistant propagates configuration correctly."""

    def test_score_threshold_stored(self, rag_assistant):
        assert rag_assistant.score_threshold == 0.3

    def test_custom_score_threshold(self, mock_vector_store, mock_chat_model):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            callback_handler=None,
            score_threshold=0.8,
        )
        assert assistant.score_threshold == 0.8

    def test_default_score_threshold(self, mock_vector_store, mock_chat_model):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
        )
        assert assistant.score_threshold == 0.5

    async def test_score_threshold_forwarded_to_vector_store(
        self, mock_vector_store, mock_chat_model
    ):
        """The configured threshold must be forwarded to every search call."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            score_threshold=0.75,
        )
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "cfg-thresh-fwd"}}

        await assistant.invoke("query", config=config)

        kwargs = mock_vector_store.asimilarity_search_with_relevance_scores.call_args.kwargs
        assert kwargs["score_threshold"] == 0.75

    def test_callback_handler_none_by_default(self, mock_vector_store, mock_chat_model):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
        )
        assert assistant.callback_handler is None


class TestChatSessionConfig:
    """Verify ChatSession graph_config construction."""

    def test_graph_config_has_thread_id(self, mock_chat_session):
        cfg = mock_chat_session.graph_config
        assert "configurable" in cfg
        assert "thread_id" in cfg["configurable"]
        assert cfg["configurable"]["thread_id"] == mock_chat_session.thread_id

    def test_graph_config_without_callback_has_no_callbacks_key(self):
        """When assistant has no callback_handler, graph_config should not
        include callbacks or metadata."""
        from rag_api.services.chat import ChatSession

        assistant = MagicMock()
        assistant.callback_handler = None
        session = ChatSession(assistant=assistant, thread_id="no-cb-thread")

        assert "callbacks" not in session.graph_config
        assert "metadata" not in session.graph_config

    def test_graph_config_with_callback_has_langfuse_session_id(self):
        """When callback_handler is present, metadata should include
        langfuse_session_id matching the thread_id."""
        from rag_api.services.chat import ChatSession

        handler = MagicMock()
        assistant = MagicMock()
        assistant.callback_handler = handler
        session = ChatSession(assistant=assistant, thread_id="cb-thread")

        assert "callbacks" in session.graph_config
        assert handler in session.graph_config["callbacks"]
        assert session.graph_config["metadata"]["langfuse_session_id"] == "cb-thread"

    def test_auto_generated_thread_id(self):
        from rag_api.services.chat import ChatSession

        assistant = MagicMock()
        assistant.callback_handler = None
        session = ChatSession(assistant=assistant)

        assert session.thread_id is not None
        assert len(session.thread_id) > 0


# ═══════════════════════════════════════════════════════════════════════════
# 5. LLM CALL MOCKING — DETERMINISTIC BEHAVIOUR
# ═══════════════════════════════════════════════════════════════════════════


class TestDeterministicMockedResponses:
    """Verify that fixed mock responses produce deterministic outputs."""

    async def test_fixed_response_propagates_content(self, rag_assistant, mock_chat_model):
        """The exact content from the mock should appear in the final state."""
        expected = "Exactly this answer."
        _setup_direct_answer(mock_chat_model, expected)
        config = {"configurable": {"thread_id": "det-content"}}

        result = await rag_assistant.invoke("question", config=config)

        assert result["messages"][-1].content == expected

    async def test_fixed_response_in_retrieval_path(self, rag_assistant, mock_chat_model):
        """Generate's fixed response should be the final message."""
        expected = "Answer with context."
        _setup_retrieval_path(mock_chat_model, final_answer=expected)
        config = {"configurable": {"thread_id": "det-retrieval"}}

        result = await rag_assistant.invoke("query", config=config)

        assert result["messages"][-1].content == expected

    async def test_generate_called_exactly_once_per_retrieval(
        self, rag_assistant, mock_chat_model
    ):
        """In the retrieval path, chat_model.ainvoke (generate) should be
        called exactly once."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "det-once"}}

        await rag_assistant.invoke("query", config=config)

        assert mock_chat_model.ainvoke.call_count == 1

    async def test_bind_tools_ainvoke_called_exactly_once(
        self, rag_assistant, mock_chat_model
    ):
        """query_or_respond should call the tools-bound model exactly once."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "det-bind-once"}}

        await rag_assistant.invoke("query", config=config)

        assert mock_chat_model.bind_tools.return_value.ainvoke.call_count == 1

    async def test_direct_path_does_not_call_generate(self, rag_assistant, mock_chat_model):
        """When LLM answers directly, chat_model.ainvoke should NOT be called
        (only bind_tools().ainvoke is used)."""
        _setup_direct_answer(mock_chat_model)
        mock_chat_model.ainvoke = AsyncMock()
        config = {"configurable": {"thread_id": "det-no-gen"}}

        await rag_assistant.invoke("hola", config=config)

        mock_chat_model.ainvoke.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════
# 6. EDGE CASES — MALFORMED / UNUSUAL LLM OUTPUTS
# ═══════════════════════════════════════════════════════════════════════════


class TestMalformedLLMOutputs:
    """Test handling of unusual or edge-case LLM responses."""

    async def test_empty_content_response(self, rag_assistant, mock_chat_model):
        """LLM returning empty string content should not crash."""
        _setup_direct_answer(mock_chat_model, "")
        config = {"configurable": {"thread_id": "mal-empty"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert result["messages"][-1].content == ""

    async def test_very_long_response(self, rag_assistant, mock_chat_model):
        """A very long LLM response should pass through unchanged."""
        long_text = "word " * 5000
        _setup_direct_answer(mock_chat_model, long_text)
        config = {"configurable": {"thread_id": "mal-long"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert result["messages"][-1].content == long_text

    async def test_unicode_response(self, rag_assistant, mock_chat_model):
        """Response with special unicode should pass through."""
        unicode_text = "🎲 Naïve Bayes — «señal» and ruído: ¡sí!"
        _setup_direct_answer(mock_chat_model, unicode_text)
        config = {"configurable": {"thread_id": "mal-unicode"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert result["messages"][-1].content == unicode_text

    async def test_response_with_newlines_and_markdown(self, rag_assistant, mock_chat_model):
        """Responses with markdown formatting should pass through."""
        md_text = "## Layers\n\n- Attention\n- Softmax\n\n> Source: machine learning"
        _setup_direct_answer(mock_chat_model, md_text)
        config = {"configurable": {"thread_id": "mal-markdown"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert result["messages"][-1].content == md_text

    async def test_llm_returns_none_content_direct_path(self, rag_assistant, mock_chat_model):
        """LLM returning content=None in a no-tool-call message is unusual
        but should not crash the graph (LangGraph tolerates it)."""
        msg = AIMessage(content="", id=f"msg-{uuid4()}")
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(return_value=msg)
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
        config = {"configurable": {"thread_id": "mal-none-content"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert isinstance(result["messages"][-1], AIMessage)
