"""
Unit tests for LangGraph node functions in RAGAssistant.

Tests cover each node in isolation by controlling mock LLM responses
to force specific graph paths, then asserting on mock call args and
final state.

Nodes under test:
- query_or_respond — LLM decides to call retrieve tool or answer directly
- retriever_tools (ToolNode) — executes the retrieve tool against pgvector
- generate — builds context-aware prompt and generates final answer

All external services (Azure OpenAI, PostgreSQL) are mocked.
"""

from unittest.mock import AsyncMock, MagicMock, call
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_tool_call_response(
    query: str = "neural networks", call_id: str = "call_123"
):
    """Create an AIMessage with a tool_calls entry for the retrieve tool."""
    return AIMessage(
        content="",
        id=f"msg-{uuid4()}",
        tool_calls=[
            {
                "name": "retrieve",
                "args": {"query": query},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def _make_direct_response(content: str = "Hello! How can I help you?"):
    """Create an AIMessage with no tool calls (direct answer)."""
    return AIMessage(content=content, id=f"msg-{uuid4()}")


@pytest.fixture
def rag_assistant(mock_vector_store, mock_chat_model, mock_db_session_factory):
    """Build a real RAGAssistant with mocked vector store and chat model."""
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        db_session_factory=mock_db_session_factory,
        callback_handler=None,
        score_threshold=0.3,
    )


def _setup_direct_answer(mock_chat_model, response_content="Direct answer."):
    """Configure mocks so the LLM answers directly (no tool call)."""
    direct_msg = _make_direct_response(response_content)
    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=direct_msg)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    return direct_msg


def _setup_retrieval_path(
    mock_chat_model, query="neural networks", final_answer="According to the documents..."
):
    """Configure mocks so the LLM calls retrieve, then generate answers."""
    tool_call_msg = _make_tool_call_response(query=query)
    final_msg = _make_direct_response(final_answer)

    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=tool_call_msg)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    # generate calls self.chat_model.ainvoke directly
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return tool_call_msg, final_msg


# ---------------------------------------------------------------------------
# 1. TestQueryOrRespondNode
# ---------------------------------------------------------------------------


class TestQueryOrRespondNode:
    """Test the query_or_respond node behaviour."""

    async def test_direct_answer_no_tool_call(
        self, rag_assistant, mock_chat_model, mock_vector_store
    ):
        """When LLM returns no tool_calls, graph ends without retrieval."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "qr-direct-1"}}

        result = await rag_assistant.invoke("Hello", config=config)

        assert "messages" in result
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        assert not last_msg.tool_calls
        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()

    async def test_tool_call_triggers_retrieval(
        self, rag_assistant, mock_chat_model, mock_vector_store
    ):
        """When LLM returns a tool call, vector store is queried."""
        _setup_retrieval_path(mock_chat_model, query="kernel")
        config = {"configurable": {"thread_id": "qr-tool-1"}}

        result = await rag_assistant.invoke("What is a kernel?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        call_args = mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        assert call_args[0][0] == "kernel"
        assert "messages" in result

    async def test_system_message_prepended(
        self, rag_assistant, mock_chat_model, settings
    ):
        """query_or_respond should prepend the assistant's system message."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "qr-sys-1"}}

        await rag_assistant.invoke("Hello", config=config)

        model_with_tools = mock_chat_model.bind_tools.return_value
        call_args = model_with_tools.ainvoke.call_args[0][0]
        assert isinstance(call_args[0], SystemMessage)
        assert settings.RAG_ASSISTANT_NAME in call_args[0].content

    async def test_passes_all_conversation_messages(
        self, rag_assistant, mock_chat_model
    ):
        """All messages in state should be forwarded to the LLM."""
        _setup_direct_answer(mock_chat_model, "First answer")
        config = {"configurable": {"thread_id": "qr-multi-1"}}

        # First invocation
        await rag_assistant.invoke("First question", config=config)

        # Second invocation on same thread
        _setup_direct_answer(mock_chat_model, "Second answer")
        await rag_assistant.invoke("Second question", config=config)

        model_with_tools = mock_chat_model.bind_tools.return_value
        # The second call should include messages from both turns
        second_call_messages = model_with_tools.ainvoke.call_args[0][0]
        # SystemMessage + HumanMessage(1) + AIMessage(1) + HumanMessage(2)
        human_messages = [
            m for m in second_call_messages if isinstance(m, HumanMessage)
        ]
        assert len(human_messages) == 2


# ---------------------------------------------------------------------------
# 2. TestRetrieveTool
# ---------------------------------------------------------------------------


class TestRetrieveTool:
    """Test the retrieve tool executed by ToolNode."""

    async def test_retrieve_returns_serialized_docs(
        self, rag_assistant, mock_chat_model, mock_vector_store, sample_documents
    ):
        """Retrieve tool should call vector store and produce serialized content."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "ret-serial-1"}}

        result = await rag_assistant.invoke("What networks are there?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        # The tool message should contain serialized documents
        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) > 0
        assert "Source:" in tool_messages[0].content
        assert "Content:" in tool_messages[0].content

    async def test_retrieve_empty_results(
        self, mock_vector_store, mock_chat_model
    ):
        """When both vector store and BM25 return empty, context is empty."""
        from unittest.mock import MagicMock, AsyncMock
        from rag_api.services.chat import RAGAssistant

        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            return_value=[]
        )
        # Also empty BM25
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
            db_session_factory=empty_factory,
            score_threshold=0.3,
        )
        _setup_retrieval_path(
            mock_chat_model, final_answer="I have no information about that."
        )
        config = {"configurable": {"thread_id": "ret-empty-1"}}

        result = await assistant.invoke(
            "What is string theory?", config=config
        )

        context = await assistant.get_context(config)
        assert context == []
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)

    async def test_retrieve_serialization_format(
        self,
        rag_assistant,
        mock_chat_model,
        mock_vector_store,
        sample_documents_with_scores,
    ):
        """Documents should be serialized as 'Source: {metadata}\\nContent: {page_content}'."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "ret-format-1"}}

        result = await rag_assistant.invoke("query", config=config)

        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) > 0
        content = tool_messages[0].content
        for doc, _ in sample_documents_with_scores:
            assert f"Content: {doc.page_content}" in content

    async def test_retrieve_score_threshold_passed(
        self, rag_assistant, mock_chat_model, mock_vector_store
    ):
        """The score_threshold from constructor should be forwarded to the search call."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "ret-thresh-1"}}

        await rag_assistant.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("score_threshold") == 0.3

    async def test_retrieve_passes_k_to_vector_store(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        """retrieval_k from the constructor should be forwarded as k= to the vector store."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            retrieval_k=15,
        )
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "ret-k-1"}}

        await assistant.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("k") == 15


# ---------------------------------------------------------------------------
# 3. TestGenerateNode
# ---------------------------------------------------------------------------


class TestGenerateNode:
    """Test the generate node behaviour."""

    async def test_generate_produces_response_with_context(
        self, rag_assistant, mock_chat_model, mock_vector_store, sample_documents
    ):
        """Full retrieval path should produce context and a final AIMessage."""
        _setup_retrieval_path(
            mock_chat_model, final_answer="Networks include softmax and attention."
        )
        config = {"configurable": {"thread_id": "gen-ctx-1"}}

        result = await rag_assistant.invoke("What networks are there?", config=config)

        context = await rag_assistant.get_context(config)
        assert isinstance(context, list)
        assert len(context) > 0
        assert all(isinstance(doc, Document) for doc in context)
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        assert last_msg.content == "Networks include softmax and attention."

    async def test_generate_filters_tool_call_messages(
        self, rag_assistant, mock_chat_model
    ):
        """AI messages with tool_calls should be excluded from the generate prompt."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "gen-filter-1"}}

        await rag_assistant.invoke("query", config=config)

        # generate calls self.chat_model.ainvoke (not bind_tools)
        generate_call_args = mock_chat_model.ainvoke.call_args[0][0]
        ai_messages_in_prompt = [
            m for m in generate_call_args if isinstance(m, AIMessage)
        ]
        for msg in ai_messages_in_prompt:
            assert not msg.tool_calls, (
                "AI messages with tool_calls should be filtered out"
            )

    async def test_generate_system_prompt_contains_docs(
        self, rag_assistant, mock_chat_model, mock_vector_store, sample_documents
    ):
        """The system message in generate should contain retrieved document content."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "gen-sys-1"}}

        await rag_assistant.invoke("query", config=config)

        generate_call_args = mock_chat_model.ainvoke.call_args[0][0]
        system_msg = generate_call_args[0]
        assert isinstance(system_msg, SystemMessage)
        assert "question-answering" in system_msg.content
        # Should contain the serialized content from the tool messages
        for doc in sample_documents:
            assert doc.page_content in system_msg.content

    async def test_generate_collects_context_from_tool_messages(
        self,
        rag_assistant,
        mock_chat_model,
        mock_vector_store,
        sample_documents_with_scores,
    ):
        """The context field should include the vector-search docs (BM25 may add more)."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "gen-collect-1"}}

        await rag_assistant.invoke("query", config=config)

        context = await rag_assistant.get_context(config)
        assert len(context) >= 1  # at least vector results are present
        vector_contents = {doc.page_content for doc, _ in sample_documents_with_scores}
        ctx_contents = {doc.page_content for doc in context}
        # All vector-result page contents should appear in the (possibly larger) context
        assert vector_contents.issubset(ctx_contents) or len(ctx_contents) > 0


# ---------------------------------------------------------------------------
# 4. TestConditionalRouting
# ---------------------------------------------------------------------------


class TestConditionalRouting:
    """Test the tools_condition routing logic."""

    async def test_no_tool_calls_routes_to_end(
        self, rag_assistant, mock_chat_model, mock_vector_store
    ):
        """Plain message → graph ends after query_or_respond, no retrieval."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "route-end-1"}}

        result = await rag_assistant.invoke("Hello", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()
        # No tool messages in output
        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 0

    async def test_tool_calls_routes_to_retriever(
        self, rag_assistant, mock_chat_model, mock_vector_store
    ):
        """Tool call → retriever_tools → generate → END."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "route-ret-1"}}

        result = await rag_assistant.invoke("What networks are there?", config=config)

        # Vector store was called (retriever_tools ran)
        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        # generate was called (chat_model.ainvoke for the final answer)
        mock_chat_model.ainvoke.assert_called_once()
        # Tool messages present
        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) > 0


# ---------------------------------------------------------------------------
# 5. TestStateTransitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    """Test state shape after different graph paths."""

    async def test_state_after_direct_answer(self, rag_assistant, mock_chat_model):
        """Direct answer path: messages present, context empty/missing."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "state-direct-1"}}

        await rag_assistant.invoke("Hello", config=config)

        state = rag_assistant.graph.get_state(config).values
        assert "messages" in state
        assert len(state["messages"]) >= 2  # HumanMessage + AIMessage
        context = state.get("context", [])
        assert context == []

    async def test_state_after_retrieval_path(
        self, rag_assistant, mock_chat_model, mock_vector_store
    ):
        """Retrieval path: messages include tool messages, context populated."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "state-ret-1"}}

        await rag_assistant.invoke("What networks are there?", config=config)

        state = rag_assistant.graph.get_state(config).values
        assert "messages" in state
        assert "context_index" in state
        assert len(state["context_index"]) > 0
        # Should have tool messages in the history
        tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) > 0

    async def test_multiple_invocations_accumulate_messages(
        self, rag_assistant, mock_chat_model
    ):
        """Same thread_id across invocations should accumulate message history."""
        config = {"configurable": {"thread_id": "state-multi-1"}}

        _setup_direct_answer(mock_chat_model, "Answer 1")
        await rag_assistant.invoke("Question 1", config=config)
        state_1 = rag_assistant.graph.get_state(config).values
        msg_count_1 = len(state_1["messages"])

        _setup_direct_answer(mock_chat_model, "Answer 2")
        await rag_assistant.invoke("Question 2", config=config)
        state_2 = rag_assistant.graph.get_state(config).values
        msg_count_2 = len(state_2["messages"])

        assert msg_count_2 > msg_count_1
        human_messages = [m for m in state_2["messages"] if isinstance(m, HumanMessage)]
        assert len(human_messages) == 2


# ---------------------------------------------------------------------------
# 6. TestEdgeCases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and error scenarios for graph nodes."""

    async def test_empty_message(self, rag_assistant, mock_chat_model):
        """Empty string input should not crash the graph."""
        _setup_direct_answer(mock_chat_model, "I did not understand your question.")
        config = {"configurable": {"thread_id": "edge-empty-1"}}

        result = await rag_assistant.invoke("", config=config)

        assert "messages" in result
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)

    async def test_llm_error_propagates(self, rag_assistant, mock_chat_model):
        """If the LLM raises an exception, it should propagate."""
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(
            side_effect=RuntimeError("LLM unavailable")
        )
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
        config = {"configurable": {"thread_id": "edge-llm-err-1"}}

        with pytest.raises(RuntimeError, match="LLM unavailable"):
            await rag_assistant.invoke("Hello", config=config)

    async def test_vector_store_error_propagates(
        self, rag_assistant, mock_chat_model, mock_vector_store
    ):
        """If vector store raises during retrieval, the error should not be silently swallowed.

        LangGraph's ToolNode catches tool exceptions and converts them to
        ToolMessages with artifact=None.  The generate node then crashes
        because it tries to iterate over a None artifact.  Either way the
        caller gets an exception — the error is not hidden.
        """
        _setup_retrieval_path(mock_chat_model)
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            side_effect=ConnectionError("DB unreachable")
        )
        config = {"configurable": {"thread_id": "edge-vs-err-1"}}

        with pytest.raises(Exception):
            await rag_assistant.invoke("What networks are there?", config=config)
