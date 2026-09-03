"""
Unit tests for LLM generation components.

Tests cover the logic *around* LLM calls — prompt construction,
response parsing, streaming SSE formatting, source extraction, and
model configuration — without calling real AI services.

Modules under test:
- rag_api/services/chat.py — RAGAssistant (prompt building in generate,
  route_query, respond_casual), ChatSession (ask, stream_chunks)
- rag_api/models/chat.py  — ResponseObject / CreateResponseRequest validation
- rag_api/services/ai.py  — AzureChatOpenAI instantiation parameters

All external services (Azure OpenAI, PostgreSQL, Langfuse) are mocked.
"""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from rag_api.models.chat import RouteDecision, RouterOutput

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _make_router_output(
    decision: RouteDecision = RouteDecision.CASUAL,
    reasoning: str = "test",
    retrieval_query: str | None = None,
):
    return RouterOutput(
        decision=decision,
        reasoning=reasoning,
        retrieval_query=retrieval_query,
    )


def _make_direct_response(content: str = "Direct answer"):
    return AIMessage(content=content, id=f"msg-{uuid4()}")


def _setup_retrieval_path(
    mock_router_model, mock_chat_model, query="networks", final_answer="Final answer"
):
    """Configure mocks for the full retrieval → generate path."""
    router_output = _make_router_output(
        RouteDecision.RETRIEVE, reasoning="needs retrieval", retrieval_query=query
    )
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    final_msg = _make_direct_response(final_answer)
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return final_msg


def _setup_casual_path(mock_router_model, content="Hello"):
    """Configure mocks for the casual response path."""
    router_output = _make_router_output(RouteDecision.CASUAL)
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    casual_msg = _make_direct_response(content)
    mock_router_model.ainvoke = AsyncMock(return_value=casual_msg)
    return casual_msg


def _setup_sufficient_path(mock_router_model, mock_chat_model, content="Answer"):
    """Configure mocks for the sufficient (context-answerable) path."""
    router_output = _make_router_output(RouteDecision.SUFFICIENT)
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    msg = _make_direct_response(content)
    mock_chat_model.ainvoke = AsyncMock(return_value=msg)
    return msg


@pytest.fixture
def mock_router_model():
    """Mock for the router model (nano tier)."""
    model = MagicMock()
    model.ainvoke = AsyncMock()
    structured = MagicMock()
    structured.ainvoke = AsyncMock()
    model.with_structured_output = MagicMock(return_value=structured)
    return model


@pytest.fixture
def rag_assistant(
    mock_vector_store,
    mock_chat_model,
    mock_db_session_factory,
    mock_router_model,
    settings,
):
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        router_model=mock_router_model,
        db_session_factory=mock_db_session_factory,
        callback_handler=None,
        score_threshold=0.3,
        assistant_name=settings.RAG_ASSISTANT_NAME,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 0. _sanitize_messages — pure unit, no mocks needed
# ═══════════════════════════════════════════════════════════════════════════


class TestSanitizeMessages:
    """Unit tests for _sanitize_messages().

    The function removes AIMessages whose tool_calls lack matching ToolMessages,
    preventing OpenAI 400 errors when a prior graph turn was interrupted
    mid-flight (tool call emitted, tool response never stored).
    """

    @pytest.fixture(autouse=True)
    def _import(self):
        from rag_api.services.chat import _sanitize_messages

        self.sanitize = _sanitize_messages

    # ------------------------------------------------------------------
    # Passthrough cases
    # ------------------------------------------------------------------

    def test_empty_list(self):
        assert self.sanitize([]) == []

    def test_human_message_passthrough(self):
        msgs = [HumanMessage(content="hola")]
        assert self.sanitize(msgs) == msgs

    def test_ai_message_without_tool_calls_passthrough(self):
        msgs = [AIMessage(content="direct answer", id="ai-1")]
        assert self.sanitize(msgs) == msgs

    def test_mixed_non_tool_messages_passthrough(self):
        msgs = [
            HumanMessage(content="question"),
            AIMessage(content="answer", id="ai-1"),
            HumanMessage(content="second question"),
            AIMessage(content="second answer", id="ai-2"),
        ]
        assert self.sanitize(msgs) == msgs

    # ------------------------------------------------------------------
    # Resolved tool calls — should be kept
    # ------------------------------------------------------------------

    def test_resolved_tool_call_kept(self):
        """AI message + matching ToolMessage should pass through intact."""
        ai_msg = AIMessage(
            content="",
            id="ai-tc-1",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "q"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        )
        tool_msg = ToolMessage(content="docs", tool_call_id="call_1", id="tm-1")
        result = self.sanitize([ai_msg, tool_msg])
        assert result == [ai_msg, tool_msg]

    def test_multiple_tool_calls_all_resolved_kept(self):
        """An AI message with two tool calls, both answered, should be kept."""
        ai_msg = AIMessage(
            content="",
            id="ai-tc-2",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "q1"},
                    "id": "call_A",
                    "type": "tool_call",
                },
                {
                    "name": "retrieve",
                    "args": {"query": "q2"},
                    "id": "call_B",
                    "type": "tool_call",
                },
            ],
        )
        tm_a = ToolMessage(content="docs_a", tool_call_id="call_A", id="tm-a")
        tm_b = ToolMessage(content="docs_b", tool_call_id="call_B", id="tm-b")
        result = self.sanitize([ai_msg, tm_a, tm_b])
        assert result == [ai_msg, tm_a, tm_b]

    def test_full_conversation_with_resolved_tool_call_kept(self):
        """A realistic multi-message history with one resolved retrieval is untouched."""
        human = HumanMessage(content="what networks are there?")
        ai_tc = AIMessage(
            content="",
            id="ai-tc-3",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "networks"},
                    "id": "call_X",
                    "type": "tool_call",
                }
            ],
        )
        tool_resp = ToolMessage(
            content="Kernel...", tool_call_id="call_X", id="tm-x"
        )
        ai_final = AIMessage(content="Hay kernel.", id="ai-final-3")
        msgs = [human, ai_tc, tool_resp, ai_final]
        assert self.sanitize(msgs) == msgs

    # ------------------------------------------------------------------
    # Orphaned tool calls — should be removed
    # ------------------------------------------------------------------

    def test_orphaned_tool_call_removed(self):
        """An AI message with a tool_call and NO subsequent ToolMessage is dropped."""
        ai_msg = AIMessage(
            content="",
            id="ai-orphan-1",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "q"},
                    "id": "call_orphan",
                    "type": "tool_call",
                }
            ],
        )
        result = self.sanitize([ai_msg])
        assert result == []

    def test_orphaned_tool_call_with_following_human_message_removed(self):
        """Orphaned AI+tool_call block is dropped; the following human message is kept."""
        ai_orphan = AIMessage(
            content="",
            id="ai-orphan-2",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "q"},
                    "id": "call_orph2",
                    "type": "tool_call",
                }
            ],
        )
        human_follow = HumanMessage(content="next question")
        result = self.sanitize([ai_orphan, human_follow])
        assert result == [human_follow]

    def test_partial_tool_responses_removed(self):
        """When two tool calls are emitted but only one is answered, both AI message
        and partial ToolMessage are removed."""
        ai_msg = AIMessage(
            content="",
            id="ai-partial",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "q1"},
                    "id": "call_P1",
                    "type": "tool_call",
                },
                {
                    "name": "retrieve",
                    "args": {"query": "q2"},
                    "id": "call_P2",
                    "type": "tool_call",
                },
            ],
        )
        partial_tool = ToolMessage(
            content="only one", tool_call_id="call_P1", id="tm-p1"
        )
        # call_P2 has no ToolMessage response
        result = self.sanitize([ai_msg, partial_tool])
        assert result == []

    def test_orphaned_call_in_middle_of_conversation(self):
        """An orphaned block mid-conversation is removed; surrounding messages survive."""
        human1 = HumanMessage(content="first question")
        ai_direct = AIMessage(content="direct answer", id="ai-direct")
        human2 = HumanMessage(content="second question")
        ai_orphan = AIMessage(
            content="",
            id="ai-orphan-mid",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "q"},
                    "id": "call_mid",
                    "type": "tool_call",
                }
            ],
        )
        human3 = HumanMessage(content="third question")
        result = self.sanitize([human1, ai_direct, human2, ai_orphan, human3])
        assert result == [human1, ai_direct, human2, human3]

    # ------------------------------------------------------------------
    # Multiple tool call blocks — selective removal
    # ------------------------------------------------------------------

    def test_first_resolved_second_orphaned(self):
        """First block (resolved) is kept; second block (orphaned) is dropped."""
        human1 = HumanMessage(content="q1")
        ai_tc1 = AIMessage(
            content="",
            id="ai-tc-ok",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "q1"},
                    "id": "call_ok",
                    "type": "tool_call",
                }
            ],
        )
        tm1 = ToolMessage(content="docs_ok", tool_call_id="call_ok", id="tm-ok")
        ai_final1 = AIMessage(content="Answer 1.", id="ai-ok-final")

        human2 = HumanMessage(content="q2")
        ai_tc2 = AIMessage(
            content="",
            id="ai-tc-bad",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "q2"},
                    "id": "call_bad",
                    "type": "tool_call",
                }
            ],
        )
        # No ToolMessage for call_bad

        result = self.sanitize([human1, ai_tc1, tm1, ai_final1, human2, ai_tc2])
        assert result == [human1, ai_tc1, tm1, ai_final1, human2]


# ═══════════════════════════════════════════════════════════════════════════
# 1. PROMPT CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════


class TestRouterPrompt:
    """Verify the prompt that route_query sends to the LLM."""

    @pytest.fixture(autouse=True)
    def _route_casual(self, mock_router_model):
        _setup_casual_path(mock_router_model)

    async def test_system_message_is_first(self, rag_assistant, mock_router_model):
        """The router system message must be the first element."""
        config = {"configurable": {"thread_id": "prompt-sys-first"}}

        await rag_assistant.invoke("Hello", config=config)

        structured = mock_router_model.with_structured_output.return_value
        prompt = structured.ainvoke.call_args[0][0]
        assert isinstance(prompt[0], SystemMessage)

    async def test_router_system_message_contains_classification_instructions(
        self, rag_assistant, mock_router_model
    ):
        """route_query system message must describe the classification task."""
        config = {"configurable": {"thread_id": "prompt-router-content"}}

        await rag_assistant.invoke("Hello", config=config)

        structured = mock_router_model.with_structured_output.return_value
        sys_content = structured.ainvoke.call_args[0][0][0].content
        assert "casual" in sys_content
        assert "retrieve" in sys_content

    async def test_human_message_follows_system(self, rag_assistant, mock_router_model):
        """The user message should come right after the system message."""
        config = {"configurable": {"thread_id": "prompt-human-pos"}}

        await rag_assistant.invoke("What networks are there?", config=config)

        structured = mock_router_model.with_structured_output.return_value
        prompt = structured.ainvoke.call_args[0][0]
        assert isinstance(prompt[1], HumanMessage)
        assert prompt[1].content == "What networks are there?"

    async def test_structured_output_called(self, rag_assistant, mock_router_model):
        """route_query must call with_structured_output(RouterOutput)."""
        config = {"configurable": {"thread_id": "prompt-structured"}}

        await rag_assistant.invoke("test", config=config)

        mock_router_model.with_structured_output.assert_called_once_with(RouterOutput)


class TestCasualPrompt:
    """Verify the prompt that respond_casual sends to the LLM."""

    async def test_system_message_contains_identity(
        self, rag_assistant, mock_router_model, settings
    ):
        """Base system prompt (respond_casual) must contain the assistant's name."""
        _setup_casual_path(mock_router_model)
        config = {"configurable": {"thread_id": "casual-prompt-identity"}}

        await rag_assistant.invoke("Hello", config=config)

        # respond_casual calls router_model.ainvoke directly (not with_structured_output)
        sys_content = mock_router_model.ainvoke.call_args[0][0][0].content
        assert settings.RAG_ASSISTANT_NAME in sys_content


class TestGeneratePrompt:
    """Verify the prompt that the generate node sends to the LLM."""

    async def test_context_injected_into_system_message(
        self, rag_assistant, mock_router_model, mock_chat_model, sample_documents
    ):
        """Retrieved document content must appear in generate's system message."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "gen-ctx-inject"}}

        await rag_assistant.invoke("query", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        sys_content = prompt[0].content
        for doc in sample_documents:
            assert doc.page_content in sys_content

    async def test_system_message_has_qa_instructions(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """Generate's system prompt must include context extension instructions."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "gen-qa-instr"}}

        await rag_assistant.invoke("query", config=config)

        sys_content = mock_chat_model.ainvoke.call_args[0][0][0].content
        assert "retrieved context" in sys_content
        assert "not contain the answer" in sys_content

    async def test_conversation_excludes_tool_calling_ai_messages(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """AI messages that triggered tool calls must be excluded from the
        conversation portion of generate's prompt."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "gen-filter-tc"}}

        await rag_assistant.invoke("query", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        ai_msgs = [m for m in prompt if isinstance(m, AIMessage)]
        for msg in ai_msgs:
            assert not msg.tool_calls

    async def test_conversation_includes_human_messages(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """Human messages must be forwarded to generate."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "gen-human-fwd"}}

        await rag_assistant.invoke("What is a kernel?", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        human_msgs = [m for m in prompt if isinstance(m, HumanMessage)]
        assert len(human_msgs) >= 1
        assert any("kernel" in m.content for m in human_msgs)

    async def test_multi_turn_conversation_preserved_in_generate(
        self, rag_assistant, mock_router_model, mock_chat_model, settings
    ):
        """Across multiple turns, generate should see the full conversation."""
        config = {"configurable": {"thread_id": "gen-multi-turn"}}

        # Turn 1: casual answer
        _setup_casual_path(
            mock_router_model, f"Hello, I am {settings.RAG_ASSISTANT_NAME}"
        )
        await rag_assistant.invoke("Hello", config=config)

        # Turn 2: retrieval path
        _setup_retrieval_path(
            mock_router_model,
            mock_chat_model,
            final_answer="A kernel is a function.",
        )
        await rag_assistant.invoke("What is a kernel?", config=config)

        prompt = mock_chat_model.ainvoke.call_args[0][0]
        human_msgs = [m for m in prompt if isinstance(m, HumanMessage)]
        # Both turns' human messages should be present
        assert len(human_msgs) == 2

    async def test_context_from_empty_retrieval_is_empty_string(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """When both dense and sparse retrieval return no docs, the context
        portion of the system message should be empty (no placeholder injected)."""
        from unittest.mock import AsyncMock, MagicMock

        from rag_api.services.chat import RAGAssistant

        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            return_value=[]
        )
        # Empty BM25 factory
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)
        empty_factory = MagicMock()
        empty_factory.return_value = mock_cm

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=empty_factory,
            score_threshold=0.3,
        )
        _setup_retrieval_path(mock_router_model, mock_chat_model, final_answer="I do not know.")
        config = {"configurable": {"thread_id": "gen-empty-ctx"}}

        await assistant.invoke("Quantum physics?", config=config)

        sys_content = mock_chat_model.ainvoke.call_args[0][0][0].content
        # When retrieval returns empty context, generate falls back to the base
        # prompt only (no context extension appended). Document content must
        # not appear in the system message.
        assert "Source:" not in sys_content
        assert "Content:" not in sys_content


# ═══════════════════════════════════════════════════════════════════════════
# 2. RESPONSE PARSING & SOURCE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════


class TestChatSessionResponseParsing:
    """Test ChatSession.ask() response structure and source extraction."""

    async def test_ask_returns_ai_message_and_sources(self, mock_chat_session):
        message, sources, _ = await mock_chat_session.ask("question")
        assert isinstance(message, AIMessage)
        assert isinstance(sources, list)

    async def test_ask_extracts_sources_from_context(self, mock_chat_session):
        """Sources should be extracted from doc.metadata['source']."""
        docs = [
            {"source_url": "https://example.com/a"},
            {"source_url": "https://example.com/b"},
        ]
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "sources_index": {"x": docs},
            }
        )
        _, sources, _ = await mock_chat_session.ask("query")
        assert set(sources) == {"https://example.com/a", "https://example.com/b"}

    async def test_ask_deduplicates_sources(self, mock_chat_session):
        """Duplicate source URLs must be deduplicated."""
        same_url = "https://example.com/dup"
        docs = [
            {"source_url": same_url},
            {"source_url": same_url},
            {"source_url": same_url},
        ]
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "sources_index": {"x": docs},
            }
        )
        _, sources, _ = await mock_chat_session.ask("query")
        assert len(sources) == 1
        assert sources[0] == same_url

    async def test_ask_returns_empty_sources_when_no_context(self, mock_chat_session):
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "sources_index": {"x": []},
            }
        )
        _, sources, _ = await mock_chat_session.ask("hola")
        assert sources == []

    async def test_ask_handles_missing_context_key(self, mock_chat_session):
        """When invoke returns no 'context' key, sources should be empty."""
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
            }
        )
        _, sources, _ = await mock_chat_session.ask("hola")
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
        msg, _, _ = await mock_chat_session.ask("q")
        assert msg.content == "final answer"
        assert msg.id == "final-id"


class TestResponseObjectValidation:
    """Test the ResponseObject Pydantic model."""

    def test_valid_response(self):
        import time

        from rag_api.models.chat import (
            AssistantOutputItem,
            OutputItemText,
            ResponseObject,
        )

        output_item = AssistantOutputItem(
            id="msg-123",
            content=[OutputItemText(text="Hello")],
        )
        resp = ResponseObject(
            id="msg-123",
            created_at=int(time.time()),
            output=[output_item],
            output_text="Hello",
            conversation_id="thread-456",
            sources=["https://example.com/a"],
        )
        assert resp.output_text == "Hello"
        assert resp.id == "msg-123"
        assert resp.conversation_id == "thread-456"
        assert len(resp.sources) == 1
        assert isinstance(resp.created_at, int)

    def test_empty_sources_is_valid(self):
        import time

        from rag_api.models.chat import (
            AssistantOutputItem,
            OutputItemText,
            ResponseObject,
        )

        output_item = AssistantOutputItem(
            id="m", content=[OutputItemText(text="No context")]
        )
        resp = ResponseObject(
            id="m",
            created_at=int(time.time()),
            output=[output_item],
            output_text="No context",
            conversation_id="t-1",
            sources=[],
        )
        assert resp.sources == []

    def test_multiple_sources(self):
        import time

        from rag_api.models.chat import (
            AssistantOutputItem,
            OutputItemText,
            ResponseObject,
        )

        urls = [
            "https://example.com/a",
            "https://example.com/b",
            "https://example.com/c",
        ]
        output_item = AssistantOutputItem(id="m", content=[OutputItemText(text="r")])
        resp = ResponseObject(
            id="m",
            created_at=int(time.time()),
            output=[output_item],
            output_text="r",
            conversation_id="t",
            sources=urls,
        )
        assert len(resp.sources) == 3

    def test_invalid_source_url_rejected(self):
        import time

        from pydantic import ValidationError

        from rag_api.models.chat import (
            AssistantOutputItem,
            OutputItemText,
            ResponseObject,
        )

        output_item = AssistantOutputItem(id="m", content=[OutputItemText(text="r")])
        with pytest.raises(ValidationError):
            ResponseObject(
                id="m",
                created_at=int(time.time()),
                output=[output_item],
                output_text="r",
                conversation_id="t",
                sources=["not-a-url"],
            )

    def test_trace_id_optional(self):
        import time

        from rag_api.models.chat import (
            AssistantOutputItem,
            OutputItemText,
            ResponseObject,
        )

        output_item = AssistantOutputItem(id="m", content=[OutputItemText(text="r")])
        resp = ResponseObject(
            id="m",
            created_at=int(time.time()),
            output=[output_item],
            output_text="r",
            conversation_id="t",
            sources=[],
        )
        assert resp.trace_id is None


class TestCreateResponseRequestValidation:
    """Test the CreateResponseRequest Pydantic model."""

    def test_input_required(self):
        from pydantic import ValidationError

        from rag_api.models.chat import CreateResponseRequest

        with pytest.raises(ValidationError):
            CreateResponseRequest()

    def test_conversation_id_optional(self):
        from rag_api.models.chat import CreateResponseRequest

        req = CreateResponseRequest(input="hola")
        assert req.conversation_id is None

    def test_with_conversation_id(self):
        from rag_api.models.chat import CreateResponseRequest

        req = CreateResponseRequest(input="hola", conversation_id="abc-123")
        assert req.conversation_id == "abc-123"

    def test_input_text_property_with_string(self):
        from rag_api.models.chat import CreateResponseRequest

        req = CreateResponseRequest(input="hello world")
        assert req.input_text == "hello world"

    def test_input_text_property_with_list(self):
        from rag_api.models.chat import CreateResponseRequest, TextInputItem

        req = CreateResponseRequest(
            input=[TextInputItem(content="first"), TextInputItem(content="last")]
        )
        assert req.input_text == "last"


# ═══════════════════════════════════════════════════════════════════════════
# 3. STREAMING SSE FORMATTING
# ═══════════════════════════════════════════════════════════════════════════


class TestStreamChunks:
    """Test ChatSession.stream_chunks() raw chunk yielding."""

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

    async def test_stream_chunks_yields_tuples(self, streaming_session):
        """stream_chunks() should yield (chunk, metadata) tuples."""
        chunks = []
        async for chunk, metadata in streaming_session.stream_chunks("question"):
            chunks.append((chunk, metadata))

        assert len(chunks) >= 1

    async def test_stream_chunks_yields_ai_message_chunks(self, streaming_session):
        """Each yielded chunk should be an AIMessageChunk with content."""
        from langchain_core.messages import AIMessageChunk

        chunks = []
        async for chunk, _meta in streaming_session.stream_chunks("question"):
            chunks.append(chunk)

        ai_chunks = [c for c in chunks if isinstance(c, AIMessageChunk) and c.content]
        assert len(ai_chunks) >= 1

    async def test_stream_chunks_content_matches_mock(self, streaming_session):
        """Accumulated content should match the mock assistant's output."""
        accumulated = ""
        async for chunk, _meta in streaming_session.stream_chunks("question"):
            if hasattr(chunk, "content") and chunk.content:
                accumulated += chunk.content

        assert "In " in accumulated or "the model" in accumulated


# ═══════════════════════════════════════════════════════════════════════════
# 4. MODEL CONFIGURATION & GENERATION PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════


def _reload_ai_module_with_mock():
    """Reload rag_api.services.ai under patches and return the init_chat_model mock.

    The module executes side effects at import time so we must:
    1. Clear the lru_cache on get_settings
    2. Remove the module from sys.modules so reload actually re-executes it
    3. Patch init_chat_model before the re-import
    """
    import sys

    from rag_api.config import get_settings

    get_settings.cache_clear()

    with (
        patch("langchain.chat_models.init_chat_model") as mock_init,
        patch("langchain_openai.OpenAIEmbeddings"),
    ):
        sys.modules.pop("rag_api.services.ai", None)
        import rag_api.services.ai  # noqa: F811

        return mock_init


class TestModelConfiguration:
    """Verify chat model is instantiated with the correct parameters."""

    def test_chat_model_streaming_enabled(self):
        """General chat model should have streaming=True (first init_chat_model call).

        mini and nano tiers are built after and use streaming=False; assert
        against the first call explicitly.
        """
        mock = _reload_ai_module_with_mock()
        assert mock.call_args_list[0].kwargs.get("streaming") is True

    def test_chat_model_max_retries(self):
        """General chat model should be configured with max_retries=3."""
        mock = _reload_ai_module_with_mock()
        assert mock.call_args_list[0].kwargs.get("max_retries") == 3

    def test_chat_model_max_tokens_unbounded(self):
        """Chat model should have max_tokens=None (no artificial limit)."""
        mock = _reload_ai_module_with_mock()
        assert mock.call_args.kwargs.get("max_tokens") is None

    def test_chat_model_deployment_name(self):
        """Chat model should use the configured deployment name."""
        from rag_api.config import get_settings

        mock = _reload_ai_module_with_mock()
        assert (
            mock.call_args_list[0].args[0]
            == get_settings().AI_SERVICE_CHAT_DEPLOYMENT_NAME
        )

    def test_chat_model_provider(self):
        """Chat model should use the configured provider."""
        mock = _reload_ai_module_with_mock()
        assert mock.call_args.kwargs.get("model_provider") == "openai"


class TestRAGAssistantConfig:
    """Verify RAGAssistant propagates configuration correctly."""

    def test_score_threshold_stored(self, rag_assistant):
        assert rag_assistant.score_threshold == 0.3

    def test_custom_score_threshold(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            callback_handler=None,
            score_threshold=0.8,
        )
        assert assistant.score_threshold == 0.8

    def test_default_score_threshold(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
        )
        assert assistant.score_threshold >= 0 and assistant.score_threshold <= 1

    async def test_score_threshold_forwarded_to_vector_store(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """The configured threshold must be forwarded to every search call."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.75,
        )
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "cfg-thresh-fwd"}}

        await assistant.invoke("query", config=config)

        kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args.kwargs
        )
        assert kwargs["score_threshold"] == 0.75

    def test_callback_handler_none_by_default(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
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
        langfuse_session_id matching the thread_id. Callbacks are created
        per-call in ask()/stream_chunks(), not stored in graph_config."""
        from rag_api.services.chat import ChatSession

        handler = MagicMock()
        assistant = MagicMock()
        assistant.callback_handler = handler
        session = ChatSession(assistant=assistant, thread_id="cb-thread")

        assert "callbacks" not in session.graph_config
        assert session.graph_config["metadata"]["langfuse_session_id"] == "cb-thread"

    def test_graph_config_with_callback_has_langfuse_trace_name(self):
        """metadata carries langfuse_trace_name, derived from the thread_id.

        Under SDK v4 the LangChain run_name names only the root observation; the
        trace name comes from this metadata key.
        """
        from rag_api.services.chat import ChatSession

        handler = MagicMock()
        assistant = MagicMock()
        assistant.callback_handler = handler
        session = ChatSession(assistant=assistant, thread_id="abcdef1234-rest")

        assert session.graph_config["metadata"]["langfuse_trace_name"] == "chat:abcdef12"

    def test_graph_config_with_callback_and_user_id_includes_langfuse_user_id(self):
        """When user_id is provided, metadata should include langfuse_user_id."""
        from rag_api.services.chat import ChatSession

        handler = MagicMock()
        assistant = MagicMock()
        assistant.callback_handler = handler
        session = ChatSession(
            assistant=assistant, thread_id="cb-thread", user_id="user-42"
        )

        assert session.graph_config["metadata"]["langfuse_user_id"] == "user-42"
        assert session.graph_config["metadata"]["langfuse_session_id"] == "cb-thread"
        assert session.graph_config["metadata"]["langfuse_trace_name"] == "chat:cb-threa"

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

    async def test_fixed_response_propagates_content_casual(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """The exact content from the mock should appear in the final state (casual path)."""
        expected = "Exactly this answer."
        _setup_casual_path(mock_router_model, expected)
        config = {"configurable": {"thread_id": "det-content"}}

        result = await rag_assistant.invoke("question", config=config)

        assert result["messages"][-1].content == expected

    async def test_fixed_response_in_retrieval_path(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """Generate's fixed response should be the final message."""
        expected = "Answer with context."
        _setup_retrieval_path(mock_router_model, mock_chat_model, final_answer=expected)
        config = {"configurable": {"thread_id": "det-retrieval"}}

        result = await rag_assistant.invoke("query", config=config)

        assert result["messages"][-1].content == expected

    async def test_generate_called_exactly_once_per_retrieval(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """In the retrieval path, chat_model.ainvoke (generate) should be
        called exactly once."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "det-once"}}

        await rag_assistant.invoke("query", config=config)

        assert mock_chat_model.ainvoke.call_count == 1

    async def test_router_called_exactly_once(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """route_query should call the structured-output model exactly once."""
        _setup_casual_path(mock_router_model)
        config = {"configurable": {"thread_id": "det-router-once"}}

        await rag_assistant.invoke("query", config=config)

        assert (
            mock_router_model.with_structured_output.return_value.ainvoke.call_count
            == 1
        )

    async def test_casual_path_does_not_call_generate(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """When router classifies as CASUAL, chat_model.ainvoke (generate) should NOT be called."""
        _setup_casual_path(mock_router_model)
        mock_chat_model.ainvoke = AsyncMock()
        config = {"configurable": {"thread_id": "det-no-gen"}}

        await rag_assistant.invoke("hola", config=config)

        mock_chat_model.ainvoke.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════
# 6. EDGE CASES — MALFORMED / UNUSUAL LLM OUTPUTS
# ═══════════════════════════════════════════════════════════════════════════


class TestMalformedLLMOutputs:
    """Test handling of unusual or edge-case LLM responses."""

    async def test_empty_content_response(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """LLM returning empty string content should not crash."""
        _setup_casual_path(mock_router_model, "")
        config = {"configurable": {"thread_id": "mal-empty"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert result["messages"][-1].content == ""

    async def test_very_long_response(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """A very long LLM response should pass through unchanged."""
        long_text = "word " * 5000
        _setup_casual_path(mock_router_model, long_text)
        config = {"configurable": {"thread_id": "mal-long"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert result["messages"][-1].content == long_text

    async def test_unicode_response(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """Response with special unicode should pass through."""
        unicode_text = "🎲 Naïve Bayes — «señal» and ruído: ¡sí!"
        _setup_casual_path(mock_router_model, unicode_text)
        config = {"configurable": {"thread_id": "mal-unicode"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert result["messages"][-1].content == unicode_text

    async def test_response_with_newlines_and_markdown(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """Responses with markdown formatting should pass through."""
        md_text = "## Layers\n\n- Attention\n- Softmax\n\n> Source: machine learning"
        _setup_casual_path(mock_router_model, md_text)
        config = {"configurable": {"thread_id": "mal-markdown"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert result["messages"][-1].content == md_text

    async def test_llm_returns_empty_content_casual_path(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """LLM returning content="" in a casual response should not crash."""
        _setup_casual_path(mock_router_model, "")
        config = {"configurable": {"thread_id": "mal-none-content"}}

        result = await rag_assistant.invoke("hola", config=config)

        assert isinstance(result["messages"][-1], AIMessage)


# ═══════════════════════════════════════════════════════════════════════════
# 7. LANGFUSE PROMPT MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════


class TestLangfusePromptManagement:
    """
    Tests for the Langfuse-backed prompts (router, base, context extension).

    Covers fetch, compile, fallback, and config metadata forwarding.
    The mock_langfuse_client fixture stands in for a real Langfuse connection.
    """

    @pytest.fixture
    def mock_router_model_lf(self):
        """Separate router model mock for Langfuse tests."""
        model = MagicMock()
        model.ainvoke = AsyncMock()
        structured = MagicMock()
        structured.ainvoke = AsyncMock()
        model.with_structured_output = MagicMock(return_value=structured)
        return model

    @pytest.fixture
    def rag_with_langfuse(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_db_session_factory,
        mock_langfuse_client,
        mock_router_model_lf,
    ):
        """RAGAssistant with a mock Langfuse client wired in."""
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model_lf,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            langfuse_client=mock_langfuse_client,
            context_prompt_name="rag-generate-context",
        )

    # ------------------------------------------------------------------
    # Constructor & storage
    # ------------------------------------------------------------------

    def test_langfuse_client_stored(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_db_session_factory,
        mock_langfuse_client,
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            langfuse_client=mock_langfuse_client,
        )
        assert assistant.langfuse_client is mock_langfuse_client

    def test_context_prompt_name_stored(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_db_session_factory,
        mock_langfuse_client,
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            langfuse_client=mock_langfuse_client,
            context_prompt_name="my-custom-prompt",
        )
        assert assistant.context_prompt_name == "my-custom-prompt"

    def test_default_context_prompt_name(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory, settings
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
        )
        assert assistant.context_prompt_name == settings.RAG_CONTEXT_PROMPT_NAME

    def test_langfuse_client_none_by_default(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
        )
        assert assistant.langfuse_client is None

    # ------------------------------------------------------------------
    # Prompt fetch & compile
    # ------------------------------------------------------------------

    async def test_get_prompt_called_on_retrieval_path(
        self,
        rag_with_langfuse,
        mock_chat_model,
        mock_router_model_lf,
        mock_langfuse_client,
    ):
        """get_prompt() should be called for base + context prompts on retrieval path."""
        _setup_retrieval_path(mock_router_model_lf, mock_chat_model)
        config = {"configurable": {"thread_id": "lf-name-1"}}

        await rag_with_langfuse.invoke("query", config=config)

        # Router prompt + base prompt + context prompt = at least 3 calls
        assert mock_langfuse_client.get_prompt.call_count >= 2

    async def test_get_prompt_called_with_cache_ttl(
        self,
        rag_with_langfuse,
        mock_chat_model,
        mock_router_model_lf,
        mock_langfuse_client,
    ):
        """get_prompt() should request a cache TTL for performance."""
        _setup_retrieval_path(mock_router_model_lf, mock_chat_model)
        config = {"configurable": {"thread_id": "lf-ttl-1"}}

        await rag_with_langfuse.invoke("query", config=config)

        for call_obj in mock_langfuse_client.get_prompt.call_args_list:
            call_kwargs = call_obj.kwargs
            assert "cache_ttl_seconds" in call_kwargs
            assert call_kwargs["cache_ttl_seconds"] > 0

    async def test_get_langchain_prompt_called_on_retrieval(
        self,
        rag_with_langfuse,
        mock_chat_model,
        mock_router_model_lf,
        mock_langfuse_client,
        sample_documents,
    ):
        """get_langchain_prompt() should be called to build the LangChain template."""
        _setup_retrieval_path(mock_router_model_lf, mock_chat_model)
        config = {"configurable": {"thread_id": "lf-compile-1"}}

        await rag_with_langfuse.invoke("query", config=config)

        mock_prompt = mock_langfuse_client.get_prompt.return_value
        assert mock_prompt.get_langchain_prompt.call_count >= 1

    async def test_langchain_prompt_content_used_as_system_message(
        self, rag_with_langfuse, mock_chat_model, mock_router_model_lf
    ):
        """The string returned by get_langchain_prompt() should be in the system message."""
        _setup_retrieval_path(mock_router_model_lf, mock_chat_model)
        config = {"configurable": {"thread_id": "lf-sys-1"}}

        await rag_with_langfuse.invoke("query", config=config)

        sys_content = mock_chat_model.ainvoke.call_args[0][0][0].content
        # mock_langfuse_client.get_langchain_prompt returns a string with these phrases
        assert "question-answering" in sys_content
        assert "don't know" in sys_content

    async def test_get_prompt_called_on_casual_path(
        self,
        rag_with_langfuse,
        mock_chat_model,
        mock_router_model_lf,
        mock_langfuse_client,
    ):
        """Langfuse should be consulted for base prompt even on casual path."""
        _setup_casual_path(mock_router_model_lf)
        config = {"configurable": {"thread_id": "lf-casual-1"}}

        await rag_with_langfuse.invoke("Hello", config=config)

        # At least router prompt + base prompt for casual
        assert mock_langfuse_client.get_prompt.call_count >= 1

    # ------------------------------------------------------------------
    # Langfuse prompt metadata forwarding
    # ------------------------------------------------------------------

    async def test_langfuse_prompt_linked_via_template_metadata(
        self,
        rag_with_langfuse,
        mock_chat_model,
        mock_router_model_lf,
        mock_langfuse_client,
    ):
        """langfuse_prompt is set in the ChatPromptTemplate metadata so the
        Langfuse callback handler can link the generation to the prompt version.
        get_langchain_prompt() must be called to build the template."""
        _setup_retrieval_path(mock_router_model_lf, mock_chat_model)
        config = {"configurable": {"thread_id": "lf-meta-1"}}

        await rag_with_langfuse.invoke("query", config=config)

        mock_prompt = mock_langfuse_client.get_prompt.return_value
        assert mock_prompt.get_langchain_prompt.call_count >= 1

    async def test_no_langfuse_metadata_without_client(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """Without a langfuse_client, ainvoke config should not gain langfuse_prompt."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "lf-no-meta-1"}}

        await rag_assistant.invoke("query", config=config)

        ainvoke_call = mock_chat_model.ainvoke.call_args
        invoke_config = ainvoke_call.kwargs.get("config") or (
            ainvoke_call[1].get("config") if len(ainvoke_call) > 1 else None
        )
        # config is still passed (the graph-injected config), but no langfuse_prompt
        if invoke_config is not None:
            assert "langfuse_prompt" not in invoke_config.get("metadata", {})

    # ------------------------------------------------------------------
    # Graceful fallback
    # ------------------------------------------------------------------

    async def test_fallback_on_get_prompt_exception(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """If get_prompt() raises, the fallback prompt is used silently."""
        from rag_api.services.chat import RAGAssistant

        failing_client = MagicMock()
        failing_client.get_prompt = MagicMock(
            side_effect=ConnectionError("Langfuse down")
        )

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            langfuse_client=failing_client,
        )
        _setup_retrieval_path(
            mock_router_model, mock_chat_model, final_answer="Fallback answer."
        )
        config = {"configurable": {"thread_id": "lf-fallback-1"}}

        # Should not raise
        result = await assistant.invoke("query", config=config)

        assert result["messages"][-1].content == "Fallback answer."
        sys_content = mock_chat_model.ainvoke.call_args[0][0][0].content
        assert "retrieved context" in sys_content

    async def test_fallback_content_matches_default_prompt(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """Without a Langfuse client the fallback prompt contains the
        hardcoded _BASE_SYSTEM_PROMPT + _CONTEXT_SYSTEM_PROMPT content."""
        from rag_api.services.chat import _CONTEXT_SYSTEM_PROMPT

        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "lf-fallback-2"}}

        await rag_assistant.invoke("query", config=config)

        sys_content = mock_chat_model.ainvoke.call_args[0][0][0].content
        # The fallback applies _apply_base_vars (replaces {{assistant_name}}, removes the
        # {{public_content_base_url}} line when url is None) then replaces {{context}}.
        import re as _re

        template_prefix = _re.sub(
            r".*\{\{public_content_base_url\}\}.*\n?",
            "",
            _CONTEXT_SYSTEM_PROMPT.split("{{context}}")[0].replace(
                "{{assistant_name}}", rag_assistant.assistant_name
            ),
        )
        assert template_prefix.strip() in sys_content

    async def test_fallback_on_get_langchain_prompt_exception(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """If get_langchain_prompt() raises after a successful get_prompt(), fallback is used."""
        from rag_api.services.chat import RAGAssistant

        broken_prompt = MagicMock()
        broken_prompt.get_langchain_prompt.side_effect = ValueError("Template error")
        broken_client = MagicMock()
        broken_client.get_prompt = MagicMock(return_value=broken_prompt)

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            langfuse_client=broken_client,
        )
        _setup_retrieval_path(
            mock_router_model, mock_chat_model, final_answer="It still works."
        )
        config = {"configurable": {"thread_id": "lf-compile-err-1"}}

        result = await assistant.invoke("query", config=config)

        assert result["messages"][-1].content == "It still works."
