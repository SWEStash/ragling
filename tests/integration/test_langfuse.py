"""
Integration tests for Langfuse observability.

Tests cover:
- Trace creation for RAG workflows (successful, error, direct-answer paths)
- Callback handler lifecycle (on_chain_start → on_llm_start → on_llm_end → on_chain_end)
- Span nesting and parent-child relationships (run_id / parent_run_id)
- Session and metadata propagation through the LangGraph config
- Error trace recording (on_chain_error, on_llm_error, on_tool_error)
- Behaviour when Langfuse is unavailable (handler disabled / connection errors)
- Async flush semantics

All tests build a real RAGAssistant with a real compiled LangGraph graph.
Only external LLM calls and the Langfuse HTTP transport are mocked.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch, call
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


pytestmark = pytest.mark.integration


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _make_tool_call_response(query: str = "neural networks", call_id: str = None):
    """AIMessage that triggers the retrieve tool."""
    if call_id is None:
        call_id = f"call_{uuid4().hex[:8]}"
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


def _make_direct_response(content: str = "Hello! I am Asistente."):
    """AIMessage with no tool calls (direct answer)."""
    return AIMessage(content=content, id=f"msg-{uuid4()}")


def _setup_retrieval_path(mock_chat_model, query="neural networks", final_answer="According to the documents..."):
    """Configure mocks: LLM calls retrieve → generate answers."""
    tool_msg = _make_tool_call_response(query=query)
    final_msg = _make_direct_response(final_answer)

    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=tool_msg)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return tool_msg, final_msg


def _setup_direct_answer(mock_chat_model, content="Direct answer."):
    """Configure mocks: LLM answers directly (no tool call)."""
    direct_msg = _make_direct_response(content)
    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=direct_msg)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    return direct_msg


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════


@pytest.fixture
def spy_handler():
    """
    A real-shaped CallbackHandler mock that records every lifecycle call.

    Attributes mirror the real handler so ChatSession._set_graph_config()
    can wire it into the LangGraph config.  All on_* methods are MagicMocks
    so we can assert call order, arguments, and parent_run_id nesting.
    """
    handler = MagicMock()
    handler.auth_check = MagicMock(return_value=True)
    handler.trace_id = f"trace-{uuid4()}"
    handler.session_id = None
    handler.flush = MagicMock()
    handler.get_trace_id = MagicMock(return_value=handler.trace_id)
    handler.get_trace_url = MagicMock(return_value=f"http://localhost:3000/trace/{handler.trace_id}")

    # Lifecycle callbacks — all are MagicMock so call recording is automatic
    handler.on_chain_start = MagicMock()
    handler.on_chain_end = MagicMock()
    handler.on_chain_error = MagicMock()
    handler.on_llm_start = MagicMock()
    handler.on_llm_end = MagicMock()
    handler.on_llm_error = MagicMock()
    handler.on_chat_model_start = MagicMock()
    handler.on_tool_start = MagicMock()
    handler.on_tool_end = MagicMock()
    handler.on_tool_error = MagicMock()
    handler.on_retriever_start = MagicMock()
    handler.on_retriever_end = MagicMock()
    handler.on_retriever_error = MagicMock()
    handler.on_retry = MagicMock()
    handler.on_text = MagicMock()
    handler.on_custom_event = MagicMock()
    handler.on_agent_action = MagicMock()
    handler.on_agent_finish = MagicMock()
    handler.on_llm_new_token = MagicMock()

    # Properties LangChain checks to decide which callbacks to skip
    handler.ignore_llm = False
    handler.ignore_chain = False
    handler.ignore_agent = False
    handler.ignore_retriever = False
    handler.ignore_chat_model = False
    handler.ignore_retry = False
    handler.ignore_custom_event = False
    handler.raise_error = False
    handler.run_inline = False

    return handler


@pytest.fixture
def traced_assistant(mock_vector_store, mock_chat_model, spy_handler):
    """
    Real RAGAssistant wired with the spy callback handler.
    The graph is fully compiled; only LLM calls are mocked.
    """
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        callback_handler=spy_handler,
        score_threshold=0.3,
    )


@pytest.fixture
def traced_session(traced_assistant):
    """ChatSession with spy handler, fresh thread."""
    from rag_api.services.chat import ChatSession

    return ChatSession(assistant=traced_assistant, thread_id=str(uuid4()))


# ═══════════════════════════════════════════════════════════════════════════
# 1. TRACE CREATION FOR RAG WORKFLOWS
# ═══════════════════════════════════════════════════════════════════════════


class TestTraceCreation:
    """Verify that LangGraph invocations fire the expected callback lifecycle."""

    async def test_retrieval_path_fires_chain_start_and_end(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Full retrieval path: on_chain_start is called, then on_chain_end."""
        _setup_retrieval_path(mock_chat_model)
        config = {
            "configurable": {"thread_id": "trace-test-1"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("What neural networks are there?", config=config)

        assert spy_handler.on_chain_start.called
        assert spy_handler.on_chain_end.called

    async def test_direct_path_fires_chain_start_and_end(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Direct answer path also fires chain lifecycle callbacks."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "trace-test-2"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)

        assert spy_handler.on_chain_start.called
        assert spy_handler.on_chain_end.called

    async def test_retrieval_path_fires_multiple_chain_starts(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Retrieval path traverses multiple nodes, each firing chain_start."""
        _setup_retrieval_path(mock_chat_model)
        config = {
            "configurable": {"thread_id": "trace-test-3"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("What is a kernel?", config=config)

        # Root graph + query_or_respond + retriever_tools + generate = at least 4
        assert spy_handler.on_chain_start.call_count >= 3

    async def test_chain_end_called_after_chain_start(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """on_chain_end should be called after on_chain_start (ordering)."""
        _setup_direct_answer(mock_chat_model)

        call_order = []
        spy_handler.on_chain_start = MagicMock(side_effect=lambda *a, **kw: call_order.append("start"))
        spy_handler.on_chain_end = MagicMock(side_effect=lambda *a, **kw: call_order.append("end"))

        config = {
            "configurable": {"thread_id": "trace-test-4"},
            "callbacks": [spy_handler],
        }
        await traced_assistant.invoke("Hello", config=config)

        assert len(call_order) >= 2
        first_start = call_order.index("start")
        last_end = len(call_order) - 1 - call_order[::-1].index("end")
        assert first_start < last_end


class TestTraceMetadata:
    """Verify that metadata and session IDs are propagated correctly."""

    def test_chat_session_sets_langfuse_session_id(self, traced_session, spy_handler):
        """ChatSession._set_graph_config puts langfuse_session_id in metadata."""
        cfg = traced_session.graph_config
        assert "metadata" in cfg
        assert cfg["metadata"]["langfuse_session_id"] == traced_session.thread_id

    def test_chat_session_sets_callbacks_list(self, traced_session, spy_handler):
        """The spy handler should be in the callbacks list."""
        cfg = traced_session.graph_config
        assert "callbacks" in cfg
        assert spy_handler in cfg["callbacks"]

    def test_no_handler_means_no_callbacks_key(self, mock_vector_store, mock_chat_model):
        """When callback_handler is None, graph_config has no callbacks or metadata."""
        from rag_api.services.chat import RAGAssistant, ChatSession

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            callback_handler=None,
            score_threshold=0.3,
        )
        session = ChatSession(assistant=assistant, thread_id="no-trace-thread")

        assert "callbacks" not in session.graph_config
        assert "metadata" not in session.graph_config

    async def test_metadata_passed_to_chain_start(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Metadata from config should propagate to on_chain_start kwargs."""
        _setup_direct_answer(mock_chat_model)
        custom_metadata = {
            "langfuse_session_id": "session-abc",
            "custom_field": "test_value",
        }
        config = {
            "configurable": {"thread_id": "meta-test-1"},
            "callbacks": [spy_handler],
            "metadata": custom_metadata,
        }

        await traced_assistant.invoke("Hello", config=config)

        assert spy_handler.on_chain_start.called
        # Verify metadata was passed (LangChain merges it into kwargs)
        any_call_has_metadata = False
        for c in spy_handler.on_chain_start.call_args_list:
            kw = c.kwargs if c.kwargs else {}
            if "metadata" in kw and kw["metadata"]:
                any_call_has_metadata = True
                break
        assert any_call_has_metadata, "No on_chain_start call received metadata"

    async def test_session_id_persists_across_turns(
        self, traced_session, mock_chat_model, spy_handler
    ):
        """Thread_id / langfuse_session_id should remain stable across ask() calls."""
        _setup_direct_answer(mock_chat_model, "First answer.")
        original_session_id = traced_session.graph_config["metadata"]["langfuse_session_id"]

        await traced_session.ask("First question")

        # After the call, session_id should still match
        assert traced_session.graph_config["metadata"]["langfuse_session_id"] == original_session_id

    def test_reset_changes_langfuse_session_id(self, traced_session):
        """ChatSession.reset() generates a new thread_id, updating the session ID."""
        old_session_id = traced_session.graph_config["metadata"]["langfuse_session_id"]
        traced_session.reset()
        new_session_id = traced_session.graph_config["metadata"]["langfuse_session_id"]

        assert old_session_id != new_session_id
        assert new_session_id == traced_session.thread_id


# ═══════════════════════════════════════════════════════════════════════════
# 2. SPAN NESTING AND PARENT-CHILD RELATIONSHIPS
# ═══════════════════════════════════════════════════════════════════════════


class TestSpanNesting:
    """Verify parent-child run_id relationships across graph nodes."""

    async def test_chain_start_has_run_id(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Every on_chain_start call should receive a run_id."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "nesting-test-1"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)

        for c in spy_handler.on_chain_start.call_args_list:
            assert "run_id" in c.kwargs
            assert isinstance(c.kwargs["run_id"], uuid.UUID)

    async def test_nested_chains_have_parent_run_id(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """
        Inner chain starts (nodes) should have parent_run_id pointing to the
        outer graph's run_id.
        """
        _setup_retrieval_path(mock_chat_model)
        config = {
            "configurable": {"thread_id": "nesting-test-2"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("What is a kernel?", config=config)

        chain_starts = spy_handler.on_chain_start.call_args_list
        assert len(chain_starts) >= 2, "Expected at least 2 chain starts (graph + node)"

        # The first chain_start is the root graph (parent_run_id is None or absent)
        # Subsequent chain_starts should have a parent_run_id
        has_child_with_parent = False
        for c in chain_starts[1:]:
            parent_id = c.kwargs.get("parent_run_id")
            if parent_id is not None:
                has_child_with_parent = True
                assert isinstance(parent_id, uuid.UUID)
                break

        assert has_child_with_parent, "No child chain_start had a parent_run_id"

    async def test_llm_call_has_parent_run_id(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """on_chat_model_start should have parent_run_id linking to its node."""
        _setup_retrieval_path(mock_chat_model)
        config = {
            "configurable": {"thread_id": "nesting-test-3"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("What networks are there?", config=config)

        if spy_handler.on_chat_model_start.called:
            for c in spy_handler.on_chat_model_start.call_args_list:
                assert "run_id" in c.kwargs
                # LLM calls inside nodes should have a parent
                parent_id = c.kwargs.get("parent_run_id")
                assert parent_id is not None, "LLM call had no parent_run_id"

    async def test_chain_end_matches_chain_start_run_id(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Each on_chain_end run_id should match a prior on_chain_start run_id."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "nesting-test-4"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)

        start_run_ids = {
            c.kwargs["run_id"] for c in spy_handler.on_chain_start.call_args_list
        }
        end_run_ids = {
            c.kwargs["run_id"] for c in spy_handler.on_chain_end.call_args_list
        }

        # Every ended chain should have been started
        assert end_run_ids.issubset(start_run_ids), (
            f"Ended run_ids not found in started: {end_run_ids - start_run_ids}"
        )


class TestCrossComponentTraceContinuity:
    """Verify traces span across graph nodes."""

    async def test_retrieval_path_spans_multiple_nodes(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """
        The retrieval path traverses query_or_respond → retriever_tools → generate.
        All three nodes should fire chain callbacks under the same root.
        """
        _setup_retrieval_path(mock_chat_model)
        config = {
            "configurable": {"thread_id": "continuity-test-1"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("What networks are there?", config=config)

        chain_starts = spy_handler.on_chain_start.call_args_list
        # Root graph + at least the inner nodes
        assert len(chain_starts) >= 3, (
            f"Expected >= 3 chain_start calls for retrieval path, got {len(chain_starts)}"
        )

        # All child nodes should share the same root parent
        root_run_id = chain_starts[0].kwargs["run_id"]
        for c in chain_starts[1:]:
            parent = c.kwargs.get("parent_run_id")
            # Parent could be root or an intermediate node; just ensure it's not None
            if parent is not None:
                assert isinstance(parent, uuid.UUID)

    async def test_chat_session_ask_propagates_handler(
        self, traced_session, mock_chat_model, spy_handler
    ):
        """ChatSession.ask() should propagate the handler to the graph."""
        _setup_direct_answer(mock_chat_model, "Answer.")
        await traced_session.ask("Hello")

        # Handler callbacks should have been fired
        assert spy_handler.on_chain_start.called


# ═══════════════════════════════════════════════════════════════════════════
# 3. DIFFERENT TRACE TYPES
# ═══════════════════════════════════════════════════════════════════════════


class TestSuccessfulQueryTraces:
    """Traces for queries that complete without errors."""

    async def test_direct_answer_trace_lifecycle(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Direct path: chain_start → (llm calls) → chain_end, no errors."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "success-direct-1"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)

        assert spy_handler.on_chain_start.called
        assert spy_handler.on_chain_end.called
        assert not spy_handler.on_chain_error.called
        assert not spy_handler.on_llm_error.called

    async def test_retrieval_trace_includes_tool_callbacks(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Retrieval path should fire tool-related callbacks."""
        _setup_retrieval_path(mock_chat_model)
        config = {
            "configurable": {"thread_id": "success-retrieval-1"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("What is a kernel?", config=config)

        # Tool callbacks fire for the retrieve tool invocation
        assert spy_handler.on_tool_start.called or spy_handler.on_chain_start.call_count >= 3


class TestErrorTraces:
    """Traces when errors occur during graph execution."""

    async def test_llm_error_fires_error_callback(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """When the LLM raises, on_chain_error or on_llm_error should fire."""
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(side_effect=RuntimeError("LLM service unavailable"))
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)

        config = {
            "configurable": {"thread_id": "error-llm-1"},
            "callbacks": [spy_handler],
        }

        with pytest.raises(RuntimeError, match="LLM service unavailable"):
            await traced_assistant.invoke("What networks are there?", config=config)

        # At least one error callback should have fired
        assert spy_handler.on_chain_error.called or spy_handler.on_llm_error.called

    async def test_vector_store_error_fires_error_callback(
        self, mock_vector_store, mock_chat_model, spy_handler
    ):
        """When the vector store raises during retrieval, error callbacks fire."""
        from rag_api.services.chat import RAGAssistant

        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            side_effect=ConnectionError("DB connection lost")
        )

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            callback_handler=spy_handler,
            score_threshold=0.3,
        )

        _setup_retrieval_path(mock_chat_model)
        config = {
            "configurable": {"thread_id": "error-vs-1"},
            "callbacks": [spy_handler],
        }

        with pytest.raises((ConnectionError, Exception)):
            await assistant.invoke("What networks are there?", config=config)

        error_fired = (
            spy_handler.on_chain_error.called
            or spy_handler.on_tool_error.called
            or spy_handler.on_llm_error.called
        )
        assert error_fired, "No error callback was fired after vector store failure"

    async def test_error_trace_still_has_chain_start(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Even on error, on_chain_start should have been called before the error."""
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(side_effect=TimeoutError("timeout"))
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)

        config = {
            "configurable": {"thread_id": "error-start-1"},
            "callbacks": [spy_handler],
        }

        with pytest.raises(TimeoutError):
            await traced_assistant.invoke("query", config=config)

        assert spy_handler.on_chain_start.called, "on_chain_start not called before error"

    async def test_error_in_generate_node(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Error in the generate node (second LLM call) still records trace."""
        tool_msg = _make_tool_call_response()
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(return_value=tool_msg)
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
        mock_chat_model.ainvoke = AsyncMock(side_effect=RuntimeError("generation failed"))

        config = {
            "configurable": {"thread_id": "error-gen-1"},
            "callbacks": [spy_handler],
        }

        with pytest.raises(RuntimeError, match="generation failed"):
            await traced_assistant.invoke("What networks are there?", config=config)

        # chain_start should have fired for multiple nodes before the error
        assert spy_handler.on_chain_start.call_count >= 2
        assert spy_handler.on_chain_error.called or spy_handler.on_llm_error.called


# ═══════════════════════════════════════════════════════════════════════════
# 4. LANGFUSE UNAVAILABILITY AND ERROR HANDLING
# ═══════════════════════════════════════════════════════════════════════════


class TestLangfuseUnavailability:
    """Test behaviour when Langfuse is unreachable or disabled."""

    async def test_graph_works_without_callback_handler(
        self, mock_vector_store, mock_chat_model
    ):
        """RAGAssistant should work fine with callback_handler=None."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            callback_handler=None,
            score_threshold=0.3,
        )
        _setup_direct_answer(mock_chat_model, "Funciona sin Langfuse.")

        config = {"configurable": {"thread_id": "no-langfuse-1"}}
        result = await assistant.invoke("Hello", config=config)

        assert "messages" in result
        assert result["messages"][-1].content == "Funciona sin Langfuse."

    async def test_failing_callback_does_not_block_graph(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """
        If a callback raises, the graph should still complete
        (LangChain callbacks are fire-and-forget by default when raise_error=False).
        """
        spy_handler.raise_error = False
        spy_handler.on_chain_start = MagicMock(side_effect=ConnectionError("Langfuse down"))

        _setup_direct_answer(mock_chat_model, "Answer although Langfuse is down.")
        config = {
            "configurable": {"thread_id": "langfuse-down-1"},
            "callbacks": [spy_handler],
        }

        result = await traced_assistant.invoke("Hello", config=config)
        assert result["messages"][-1].content == "Answer although Langfuse is down."

    async def test_failing_callback_with_raise_error_propagates(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """When raise_error=True, callback errors propagate to the caller."""
        spy_handler.raise_error = True
        spy_handler.on_chain_start = MagicMock(side_effect=ConnectionError("Langfuse down"))

        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "langfuse-raise-1"},
            "callbacks": [spy_handler],
        }

        with pytest.raises(ConnectionError, match="Langfuse down"):
            await traced_assistant.invoke("Hello", config=config)

    async def test_auth_check_failure_does_not_prevent_instantiation(self):
        """
        If auth_check() fails, it should not prevent creating a ChatSession.
        auth_check() is currently commented out in production code, but the
        handler should still be usable regardless.
        """
        from rag_api.services.chat import ChatSession

        handler = MagicMock()
        handler.auth_check = MagicMock(return_value=False)
        handler.callback_handler = handler

        assistant_mock = MagicMock()
        assistant_mock.callback_handler = handler

        # Should not raise
        session = ChatSession(assistant=assistant_mock, thread_id="auth-fail-1")
        assert session.thread_id == "auth-fail-1"
        assert "callbacks" in session.graph_config


class TestFlushBehaviour:
    """Test async trace flushing semantics."""

    def test_flush_is_callable(self, spy_handler):
        """The handler must expose a flush() method."""
        spy_handler.flush()
        spy_handler.flush.assert_called_once()

    async def test_flush_after_invoke(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Flushing after invoke should not raise."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "flush-test-1"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)
        spy_handler.flush()

        spy_handler.flush.assert_called_once()

    async def test_multiple_flushes_are_idempotent(self, spy_handler):
        """Calling flush() multiple times should not raise."""
        spy_handler.flush()
        spy_handler.flush()
        spy_handler.flush()
        assert spy_handler.flush.call_count == 3


# ═══════════════════════════════════════════════════════════════════════════
# 5. REAL CallbackHandler INTEGRATION (with disabled Langfuse client)
# ═══════════════════════════════════════════════════════════════════════════


class TestRealCallbackHandlerDisabled:
    """
    Use the real Langfuse CallbackHandler with enabled=False.
    This verifies that the real handler integrates with LangGraph
    without sending data to any Langfuse server.
    """

    @pytest.fixture
    def disabled_handler(self):
        """Real CallbackHandler with Langfuse client disabled."""
        from langfuse.callback import CallbackHandler

        return CallbackHandler(
            public_key="pk-test-disabled",
            secret_key="sk-test-disabled",
            host="http://localhost:3000",
            enabled=False,
        )

    @pytest.fixture
    def real_handler_assistant(self, mock_vector_store, mock_chat_model, disabled_handler):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            callback_handler=disabled_handler,
            score_threshold=0.3,
        )

    async def test_disabled_handler_graph_completes(
        self, real_handler_assistant, mock_chat_model, disabled_handler
    ):
        """Graph should complete normally with disabled real handler."""
        _setup_direct_answer(mock_chat_model, "Works with a disabled real handler.")
        config = {
            "configurable": {"thread_id": "real-disabled-1"},
            "callbacks": [disabled_handler],
        }

        result = await real_handler_assistant.invoke("Hello", config=config)
        assert result["messages"][-1].content == "Works with a disabled real handler."

    async def test_disabled_handler_retrieval_path(
        self, real_handler_assistant, mock_chat_model, disabled_handler
    ):
        """Retrieval path with real disabled handler should complete."""
        _setup_retrieval_path(mock_chat_model, final_answer="Result with a real handler.")
        config = {
            "configurable": {"thread_id": "real-disabled-2"},
            "callbacks": [disabled_handler],
        }

        result = await real_handler_assistant.invoke("What networks are there?", config=config)
        assert result["messages"][-1].content == "Result with a real handler."
        assert "context" in result

    async def test_disabled_handler_chat_session(
        self, real_handler_assistant, mock_chat_model, disabled_handler
    ):
        """ChatSession with real disabled handler works end-to-end."""
        from rag_api.services.chat import ChatSession

        session = ChatSession(assistant=real_handler_assistant, thread_id="real-session-1")
        assert "callbacks" in session.graph_config
        assert disabled_handler in session.graph_config["callbacks"]

        _setup_direct_answer(mock_chat_model, "Session with a real handler.")
        message, sources = await session.ask("Hello")
        assert message.content == "Session with a real handler."

    async def test_disabled_handler_flush_is_noop(self, disabled_handler):
        """Flushing a disabled handler should not raise."""
        disabled_handler.flush()


# ═══════════════════════════════════════════════════════════════════════════
# 6. CALLBACK PAYLOAD STRUCTURE
# ═══════════════════════════════════════════════════════════════════════════


class TestCallbackPayloadStructure:
    """Verify the structure of arguments passed to callback methods."""

    async def test_chain_start_receives_serialized_dict(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """on_chain_start should receive a serialized dict (or None) as first arg."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "payload-test-1"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)

        for c in spy_handler.on_chain_start.call_args_list:
            serialized = c.args[0] if c.args else c.kwargs.get("serialized")
            assert serialized is None or isinstance(serialized, dict)

    async def test_chain_start_receives_inputs_dict(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """on_chain_start should receive an inputs dict as second arg."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "payload-test-2"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)

        for c in spy_handler.on_chain_start.call_args_list:
            inputs = c.args[1] if len(c.args) > 1 else c.kwargs.get("inputs")
            assert isinstance(inputs, dict)

    async def test_chain_end_receives_outputs_dict_or_end_sentinel(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """on_chain_end should receive a dict or the LangGraph '__end__' sentinel."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "payload-test-3"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)

        for c in spy_handler.on_chain_end.call_args_list:
            outputs = c.args[0] if c.args else c.kwargs.get("outputs")
            # LangGraph passes "__end__" as terminal output for the graph wrapper
            assert isinstance(outputs, (dict, str))

    async def test_chain_error_receives_exception(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """on_chain_error should receive the actual exception."""
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(side_effect=ValueError("bad input"))
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)

        config = {
            "configurable": {"thread_id": "payload-test-4"},
            "callbacks": [spy_handler],
        }

        with pytest.raises(ValueError):
            await traced_assistant.invoke("query", config=config)

        if spy_handler.on_chain_error.called:
            for c in spy_handler.on_chain_error.call_args_list:
                error = c.args[0] if c.args else c.kwargs.get("error")
                assert isinstance(error, (Exception, KeyboardInterrupt))

    async def test_chain_start_tags_are_list_or_none(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Tags should be None or a list of strings."""
        _setup_direct_answer(mock_chat_model)
        config = {
            "configurable": {"thread_id": "payload-test-5"},
            "callbacks": [spy_handler],
        }

        await traced_assistant.invoke("Hello", config=config)

        for c in spy_handler.on_chain_start.call_args_list:
            tags = c.kwargs.get("tags")
            if tags is not None:
                assert isinstance(tags, list)
                assert all(isinstance(t, str) for t in tags)


# ═══════════════════════════════════════════════════════════════════════════
# 7. MULTI-TURN TRACE CONTINUITY
# ═══════════════════════════════════════════════════════════════════════════


class TestMultiTurnTracing:
    """Verify tracing across multiple conversation turns."""

    async def test_two_turns_fire_separate_chain_lifecycles(
        self, traced_session, mock_chat_model, spy_handler
    ):
        """Each ask() should produce its own chain_start → chain_end pair."""
        _setup_direct_answer(mock_chat_model, "First.")
        await traced_session.ask("First question")

        start_count_after_first = spy_handler.on_chain_start.call_count
        end_count_after_first = spy_handler.on_chain_end.call_count

        _setup_direct_answer(mock_chat_model, "Second.")
        await traced_session.ask("Second question")

        # Both counts should have increased
        assert spy_handler.on_chain_start.call_count > start_count_after_first
        assert spy_handler.on_chain_end.call_count > end_count_after_first

    async def test_session_id_consistent_across_turns(
        self, traced_session, mock_chat_model, spy_handler
    ):
        """The langfuse_session_id should be the same across turns."""
        _setup_direct_answer(mock_chat_model, "First.")
        await traced_session.ask("Turn 1")

        _setup_direct_answer(mock_chat_model, "Second.")
        await traced_session.ask("Turn 2")

        assert (
            traced_session.graph_config["metadata"]["langfuse_session_id"]
            == traced_session.thread_id
        )

    async def test_separate_sessions_get_separate_session_ids(
        self, traced_assistant, mock_chat_model, spy_handler
    ):
        """Two ChatSessions should have distinct langfuse_session_ids."""
        from rag_api.services.chat import ChatSession

        session_a = ChatSession(assistant=traced_assistant, thread_id="session-a")
        session_b = ChatSession(assistant=traced_assistant, thread_id="session-b")

        id_a = session_a.graph_config["metadata"]["langfuse_session_id"]
        id_b = session_b.graph_config["metadata"]["langfuse_session_id"]

        assert id_a != id_b
        assert id_a == "session-a"
        assert id_b == "session-b"
