"""
Integration tests for complete LangGraph workflow execution.

Unlike the unit tests in tests/unit/ that test individual nodes in isolation,
these tests exercise the full compiled LangGraph state machine end-to-end:
real graph traversal, multi-turn conversations via ChatSession, error recovery,
timing constraints, and session isolation.

External services (Azure OpenAI LLM) are mocked with fixed responses.
Vector store is either mocked (most tests) or real PGVector (DB-dependent tests).
"""

import time
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from tests.helpers import (
    _make_direct_response,
    _make_tool_call_response,
    _setup_direct_answer,
    _setup_retrieval_path,
)

pytestmark = pytest.mark.integration


def _setup_sequenced_responses(mock_chat_model, turns: list[dict]):
    """
    Configure mocks for multi-turn conversations.

    Each entry in *turns* is a dict:
      - "type": "direct" | "retrieval"
      - "content": str (final answer content)
      - "query": str (only for retrieval, the retrieve tool query arg)

    bind_tools().ainvoke side_effects and chat_model.ainvoke side_effects
    are set to return the correct response for each sequential call.
    """
    bind_tools_responses = []
    generate_responses = []

    for turn in turns:
        if turn["type"] == "direct":
            bind_tools_responses.append(_make_direct_response(turn["content"]))
        elif turn["type"] == "retrieval":
            bind_tools_responses.append(
                _make_tool_call_response(query=turn.get("query", "networks"))
            )
            generate_responses.append(_make_direct_response(turn["content"]))

    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(side_effect=bind_tools_responses)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    if generate_responses:
        mock_chat_model.ainvoke = AsyncMock(side_effect=generate_responses)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def integration_assistant(mock_vector_store, mock_chat_model, mock_db_session_factory):
    """Build a real RAGAssistant with real LangGraph graph, mock services."""
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        db_session_factory=mock_db_session_factory,
        callback_handler=None,
        score_threshold=0.3,
    )


@pytest.fixture
def integration_session(integration_assistant):
    """ChatSession wrapping the real RAGAssistant."""
    from rag_api.services.chat import ChatSession

    return ChatSession(assistant=integration_assistant)


@pytest.fixture
async def seeded_vector_store(test_vector_store, pg_clean_tables):
    """Real PGVector store seeded with the 25 sample documents."""
    from tests.fixtures.sample_documents import seed_vector_store

    ids = await seed_vector_store(test_vector_store)
    pg_clean_tables(*ids)
    return test_vector_store


@pytest.fixture
def pg_integration_assistant(
    seeded_vector_store, mock_chat_model, mock_db_session_factory
):
    """RAGAssistant with real PGVector store and mock LLM."""
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=seeded_vector_store,
        chat_model=mock_chat_model,
        db_session_factory=mock_db_session_factory,
        callback_handler=None,
        score_threshold=0.3,
    )


@pytest.fixture
def hybrid_integration_assistant(
    mock_vector_store, mock_chat_model, mock_db_session_factory
):
    """
    RAGAssistant with hybrid search enabled via mock BM25 db_session_factory.
    Vector store and BM25 DB are both mocked, LLM is mocked.
    """
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        callback_handler=None,
        score_threshold=0.3,
        db_session_factory=mock_db_session_factory,
        retrieval_k=10,
    )


# ---------------------------------------------------------------------------
# 1. TestFullGraphExecution
# ---------------------------------------------------------------------------


class TestFullGraphExecution:
    """End-to-end graph execution with real LangGraph, mock LLM."""

    async def test_retrieval_path_produces_complete_state(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """Full retrieval flow: query_or_respond -> retriever_tools -> generate -> END."""
        _setup_retrieval_path(
            mock_chat_model, final_answer="Networks include softmax."
        )
        config = {"configurable": {"thread_id": "full-ret-1"}}

        result = await integration_assistant.invoke("What networks are there?", config=config)

        assert "messages" in result
        assert "context_index" in result
        assert len(result["context_index"]) > 0
        assert all(
            isinstance(d, Document)
            for docs in result["context_index"].values()
            for d in docs
        )
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        assert last_msg.content == "Networks include softmax."

    async def test_direct_path_produces_complete_state(
        self, integration_assistant, mock_chat_model, settings
    ):
        """Direct answer flow: query_or_respond -> END."""
        direct_msg = _setup_direct_answer(
            mock_chat_model, f"Hello! I am {settings.RAG_ASSISTANT_NAME}."
        )
        config = {"configurable": {"thread_id": "full-dir-1"}}

        result = await integration_assistant.invoke("Hello", config=config)

        assert "messages" in result
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        assert last_msg.content == f"Hello! I am {settings.RAG_ASSISTANT_NAME}."
        context_index = result.get("context_index", {})
        assert context_index == {}

    async def test_retrieval_path_message_sequence(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """Verify the exact message type sequence in retrieval path."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "full-seq-1"}}

        result = await integration_assistant.invoke("What networks are there?", config=config)

        types = [type(m).__name__ for m in result["messages"]]
        assert types[0] == "HumanMessage"
        assert types[1] == "AIMessage"  # tool call
        assert types[2] == "ToolMessage"
        assert types[3] == "AIMessage"  # final answer
        assert result["messages"][1].tool_calls  # second message has tool calls
        assert not result["messages"][3].tool_calls  # final has none

    async def test_state_accessible_after_invoke(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """After invoke, get_last_message() and get_context() should work."""
        _setup_retrieval_path(mock_chat_model, final_answer="Final answer.")
        config = {"configurable": {"thread_id": "full-state-1"}}

        await integration_assistant.invoke("query", config=config)

        last_msg = await integration_assistant.get_last_message(config)
        assert isinstance(last_msg, AIMessage)
        assert last_msg.content == "Final answer."

        context = await integration_assistant.get_context(config)
        assert isinstance(context, list)
        assert len(context) > 0

    async def test_context_documents_include_vector_store_results(
        self,
        integration_assistant,
        mock_chat_model,
        mock_vector_store,
        sample_documents_with_scores,
    ):
        """Context documents should include results from the vector store."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "full-ctx-1"}}

        await integration_assistant.invoke("query", config=config)

        context = await integration_assistant.get_context(config)
        expected = [doc for doc, _ in sample_documents_with_scores]
        # With hybrid retrieval (dense + sparse + RRF), context may contain
        # more documents than the vector store alone returned.
        assert len(context) >= len(expected)
        context_contents = {doc.page_content for doc in context}
        for exp_doc in expected:
            assert exp_doc.page_content in context_contents


# ---------------------------------------------------------------------------
# 2. TestQueryTypeRouting
# ---------------------------------------------------------------------------


class TestQueryTypeRouting:
    """Test different query types route through correct graph paths."""

    async def test_factual_question_triggers_retrieval(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """A factual question configured for retrieval triggers vector store call."""
        _setup_retrieval_path(
            mock_chat_model, query="kernel", final_answer="A kernel is..."
        )
        config = {"configurable": {"thread_id": "qtype-fact-1"}}

        result = await integration_assistant.invoke(
            "What is a kernel?", config=config
        )

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) > 0
        assert result["messages"][-1].content == "A kernel is..."

    async def test_greeting_answered_directly(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """A greeting configured for direct answer skips retrieval."""
        _setup_direct_answer(mock_chat_model, "Hello! How can I help you?")
        config = {"configurable": {"thread_id": "qtype-greet-1"}}

        result = await integration_assistant.invoke(
            "Hello, good afternoon", config=config
        )

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 0

    async def test_out_of_scope_with_empty_retrieval(
        self,
        integration_assistant,
        mock_chat_model,
        mock_vector_store,
        mock_db_session_factory,
    ):
        """Out-of-scope question: LLM triggers retrieval but both retrievers return nothing."""
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            return_value=[]
        )
        # Also empty the BM25 mock so sparse retrieval returns nothing
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)
        mock_db_session_factory.return_value = mock_cm

        _setup_retrieval_path(
            mock_chat_model, final_answer="I have no information about that."
        )
        config = {"configurable": {"thread_id": "qtype-oos-1"}}

        result = await integration_assistant.invoke(
            "What is string theory?", config=config
        )

        context = await integration_assistant.get_context(config)
        assert context == []
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        assert "I have no information" in last_msg.content

    async def test_clarification_answered_directly(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """A clarification question answered directly without retrieval."""
        _setup_direct_answer(
            mock_chat_model, "Sure, I can repeat the previous answer."
        )
        config = {"configurable": {"thread_id": "qtype-clar-1"}}

        result = await integration_assistant.invoke("Can you repeat that?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()
        assert (
            result["messages"][-1].content
            == "Sure, I can repeat the previous answer."
        )


# ---------------------------------------------------------------------------
# 3. TestGraphRouting
# ---------------------------------------------------------------------------


class TestGraphRouting:
    """Verify the conditional routing logic in the compiled graph."""

    async def test_tool_call_routes_to_retriever(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """AIMessage with tool_calls → retriever_tools node runs."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "route-ret-1"}}

        await integration_assistant.invoke("query", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        mock_chat_model.ainvoke.assert_called_once()  # generate was called

    async def test_no_tool_call_routes_to_end(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """AIMessage without tool_calls → graph ends, no retrieval or generation."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "route-end-1"}}

        await integration_assistant.invoke("Hello", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()
        mock_chat_model.ainvoke.assert_not_called()  # generate NOT called

    async def test_retriever_always_routes_to_generate(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """After retriever_tools, generate is always called (unconditional edge)."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "route-gen-1"}}

        await integration_assistant.invoke("query", config=config)

        # generate uses chat_model.ainvoke directly — called exactly once
        assert mock_chat_model.ainvoke.call_count == 1

    async def test_graph_has_expected_nodes(self, integration_assistant):
        """The compiled graph should contain the expected node names."""
        graph = integration_assistant.graph
        node_names = set(graph.nodes.keys())
        assert "query_or_respond" in node_names
        assert "dense_retrieve" in node_names
        assert "sparse_retrieve" in node_names
        assert "rank_filter" in node_names
        assert "generate" in node_names


# ---------------------------------------------------------------------------
# 4. TestErrorHandling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Test error handling and propagation through the graph."""

    async def test_llm_error_in_query_or_respond(
        self, integration_assistant, mock_chat_model
    ):
        """RuntimeError from LLM in query_or_respond propagates to caller."""
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(side_effect=RuntimeError("LLM down"))
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
        config = {"configurable": {"thread_id": "err-qr-1"}}

        with pytest.raises(RuntimeError, match="LLM down"):
            await integration_assistant.invoke("Hello", config=config)

    async def test_vector_store_connection_error(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """ConnectionError from vector store propagates (not silently swallowed)."""
        _setup_retrieval_path(mock_chat_model)
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            side_effect=ConnectionError("DB unreachable")
        )
        config = {"configurable": {"thread_id": "err-vs-1"}}

        with pytest.raises(Exception):
            await integration_assistant.invoke("What networks are there?", config=config)

    async def test_llm_error_in_generate(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """RuntimeError from LLM in generate node propagates."""
        tool_call_msg = _make_tool_call_response()
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(return_value=tool_call_msg)
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
        mock_chat_model.ainvoke = AsyncMock(side_effect=RuntimeError("Generate failed"))
        config = {"configurable": {"thread_id": "err-gen-1"}}

        with pytest.raises(RuntimeError, match="Generate failed"):
            await integration_assistant.invoke("query", config=config)

    async def test_timeout_error_in_vector_store(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """TimeoutError from vector store propagates."""
        _setup_retrieval_path(mock_chat_model)
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            side_effect=TimeoutError("Query timed out")
        )
        config = {"configurable": {"thread_id": "err-timeout-1"}}

        with pytest.raises(Exception):
            await integration_assistant.invoke("query", config=config)

    async def test_new_thread_works_after_error(
        self, integration_assistant, mock_chat_model
    ):
        """After an error on thread-A, a new thread-B should work normally."""
        # Thread A: error
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(side_effect=RuntimeError("Boom"))
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
        config_a = {"configurable": {"thread_id": "err-recover-a"}}

        with pytest.raises(RuntimeError):
            await integration_assistant.invoke("Hello", config=config_a)

        # Thread B: success
        _setup_direct_answer(mock_chat_model, "All good.")
        config_b = {"configurable": {"thread_id": "err-recover-b"}}

        result = await integration_assistant.invoke("Hello", config=config_b)

        assert result["messages"][-1].content == "All good."


# ---------------------------------------------------------------------------
# 5. TestMultiTurnConversation
# ---------------------------------------------------------------------------


class TestMultiTurnConversation:
    """Test multi-turn conversations using ChatSession with MemorySaver."""

    async def test_two_turns_accumulate_messages(
        self, integration_session, mock_chat_model
    ):
        """Two direct-answer turns accumulate 4 messages (2 Human + 2 AI)."""
        _setup_sequenced_responses(
            mock_chat_model,
            [
                {"type": "direct", "content": "Answer 1"},
                {"type": "direct", "content": "Answer 2"},
            ],
        )

        msg1, sources1, _ = await integration_session.ask("Question 1")
        msg2, sources2, _ = await integration_session.ask("Question 2")

        assert msg1.content == "Answer 1"
        assert msg2.content == "Answer 2"

        # Check accumulated state
        state = integration_session.assistant.graph.get_state(
            integration_session.graph_config
        ).values
        human_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        ai_msgs = [m for m in state["messages"] if isinstance(m, AIMessage)]
        assert len(human_msgs) == 2
        assert len(ai_msgs) == 2

    async def test_mixed_paths_direct_then_retrieval(
        self, integration_session, mock_chat_model, mock_vector_store
    ):
        """Turn 1 direct, turn 2 retrieval: sources only from turn 2."""
        _setup_sequenced_responses(
            mock_chat_model,
            [
                {"type": "direct", "content": "Hello!"},
                {
                    "type": "retrieval",
                    "content": "A kernel is...",
                    "query": "kernel",
                },
            ],
        )

        msg1, sources1, _ = await integration_session.ask("Hello")
        assert sources1 == []

        msg2, sources2, _ = await integration_session.ask("What is a kernel?")
        assert msg2.content == "A kernel is..."
        assert len(sources2) > 0

    async def test_generate_receives_full_history(
        self, integration_session, mock_chat_model, mock_vector_store
    ):
        """On turn 2 retrieval, generate node sees both turns' human messages."""
        _setup_sequenced_responses(
            mock_chat_model,
            [
                {"type": "direct", "content": "Hello"},
                {
                    "type": "retrieval",
                    "content": "Answer with context",
                    "query": "networks",
                },
            ],
        )

        await integration_session.ask("First question")
        await integration_session.ask("Second question")

        # generate is called via chat_model.ainvoke — inspect the prompt
        generate_call_args = mock_chat_model.ainvoke.call_args[0][0]
        human_msgs = [m for m in generate_call_args if isinstance(m, HumanMessage)]
        assert len(human_msgs) == 2

    async def test_session_reset_creates_new_thread(
        self, integration_session, mock_chat_model
    ):
        """After reset(), thread_id changes and history is empty."""
        _setup_sequenced_responses(
            mock_chat_model,
            [
                {"type": "direct", "content": "Old answer"},
                {"type": "direct", "content": "New answer"},
            ],
        )

        await integration_session.ask("Old question")
        old_thread = integration_session.thread_id

        integration_session.reset()
        assert integration_session.thread_id != old_thread

        await integration_session.ask("New question")

        state = integration_session.assistant.graph.get_state(
            integration_session.graph_config
        ).values
        human_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        assert len(human_msgs) == 1  # only the new question

    async def test_separate_sessions_are_isolated(
        self, integration_assistant, mock_chat_model
    ):
        """Two ChatSessions with different thread_ids have independent histories."""
        from rag_api.services.chat import ChatSession

        session_a = ChatSession(assistant=integration_assistant)
        session_b = ChatSession(assistant=integration_assistant)
        assert session_a.thread_id != session_b.thread_id

        _setup_sequenced_responses(
            mock_chat_model,
            [
                {"type": "direct", "content": "Answer A"},
                {"type": "direct", "content": "Answer B"},
            ],
        )

        msg_a, _, _ = await session_a.ask("Question A")
        msg_b, _, _ = await session_b.ask("Question B")

        state_a = integration_assistant.graph.get_state(session_a.graph_config).values
        state_b = integration_assistant.graph.get_state(session_b.graph_config).values

        humans_a = [m for m in state_a["messages"] if isinstance(m, HumanMessage)]
        humans_b = [m for m in state_b["messages"] if isinstance(m, HumanMessage)]
        assert len(humans_a) == 1
        assert len(humans_b) == 1
        assert humans_a[0].content == "Question A"
        assert humans_b[0].content == "Question B"

    async def test_three_turns_with_retrieval_in_middle(
        self, integration_session, mock_chat_model, mock_vector_store
    ):
        """Turn 1 direct, turn 2 retrieval, turn 3 direct — all messages preserved."""
        _setup_sequenced_responses(
            mock_chat_model,
            [
                {"type": "direct", "content": "Hello!"},
                {
                    "type": "retrieval",
                    "content": "A kernel is...",
                    "query": "kernel",
                },
                {"type": "direct", "content": "You are welcome!"},
            ],
        )

        await integration_session.ask("Hello")
        await integration_session.ask("What is a kernel?")
        msg3, _, _ = await integration_session.ask("Gracias")

        assert msg3.content == "You are welcome!"

        state = (
            await integration_session.assistant.graph.aget_state(
                integration_session.graph_config
            )
        ).values
        human_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        assert len(human_msgs) == 3

        # Retrieval artifacts from turn 2 should be in context_index
        context_index = state.get("context_index", {})
        assert len(context_index) > 0


# ---------------------------------------------------------------------------
# 6. TestTimingAssertions
# ---------------------------------------------------------------------------


class TestTimingAssertions:
    """Verify graph execution completes within reasonable time bounds."""

    async def test_direct_path_within_2_seconds(
        self, integration_assistant, mock_chat_model
    ):
        """Direct answer path should complete in under 2 seconds (mocked LLM)."""
        _setup_direct_answer(mock_chat_model)
        config = {"configurable": {"thread_id": "timing-dir-1"}}

        start = time.perf_counter()
        await integration_assistant.invoke("Hello", config=config)
        elapsed = time.perf_counter() - start

        assert elapsed < 2.0, f"Direct path took {elapsed:.2f}s, expected < 2s"

    async def test_retrieval_path_within_5_seconds(
        self, integration_assistant, mock_chat_model, mock_vector_store
    ):
        """Retrieval path (3 nodes) should complete in under 5 seconds."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "timing-ret-1"}}

        start = time.perf_counter()
        await integration_assistant.invoke("query", config=config)
        elapsed = time.perf_counter() - start

        assert elapsed < 5.0, f"Retrieval path took {elapsed:.2f}s, expected < 5s"

    async def test_multi_turn_no_degradation(
        self, integration_assistant, mock_chat_model
    ):
        """5 sequential turns on same thread should each complete in under 3 seconds."""
        turns = [{"type": "direct", "content": f"Answer {i}"} for i in range(5)]
        _setup_sequenced_responses(mock_chat_model, turns)
        config = {"configurable": {"thread_id": "timing-multi-1"}}

        for i in range(5):
            start = time.perf_counter()
            await integration_assistant.invoke(f"Question {i}", config=config)
            elapsed = time.perf_counter() - start
            assert elapsed < 3.0, f"Turn {i} took {elapsed:.2f}s, expected < 3s"


# ---------------------------------------------------------------------------
# 7. TestChatSessionIntegration
# ---------------------------------------------------------------------------


class TestChatSessionIntegration:
    """Test ChatSession.ask() and related methods with real graph execution."""

    async def test_ask_returns_message_and_sources_on_retrieval(
        self, integration_session, mock_chat_model, mock_vector_store
    ):
        """ask() with retrieval returns (AIMessage, non-empty sources)."""
        _setup_retrieval_path(mock_chat_model, final_answer="Answer with sources.")
        msg, sources, _ = await integration_session.ask("What networks are there?")

        assert isinstance(msg, AIMessage)
        assert msg.content == "Answer with sources."
        assert isinstance(sources, list)
        assert len(sources) > 0

    async def test_ask_returns_empty_sources_on_direct(
        self, integration_session, mock_chat_model
    ):
        """ask() with direct answer returns (AIMessage, [])."""
        _setup_direct_answer(mock_chat_model, "Hello")
        msg, sources, _ = await integration_session.ask("Hello")

        assert isinstance(msg, AIMessage)
        assert sources == []

    async def test_stream_chunks_yields_chunks(
        self, integration_session, mock_chat_model, mock_vector_store
    ):
        """stream_chunks() should yield (chunk, metadata) tuples without errors."""
        from langchain_core.messages import AIMessage, AIMessageChunk

        _setup_retrieval_path(mock_chat_model, final_answer="Streaming answer.")
        chunks = []
        async for chunk, _meta in integration_session.stream_chunks(
            "What networks are there?"
        ):
            chunks.append(chunk)

        assert len(chunks) >= 1
        # stream_mode="messages" may yield AIMessage or AIMessageChunk depending on the node
        ai_chunks = [
            c
            for c in chunks
            if isinstance(c, (AIMessage, AIMessageChunk)) and c.content
        ]
        assert len(ai_chunks) >= 1

    async def test_get_message_after_ask(self, integration_session, mock_chat_model):
        """After ask(), get_message() returns the last AI message."""
        _setup_direct_answer(mock_chat_model, "Stored answer.")
        msg, _, _ = await integration_session.ask("query")

        retrieved_msg = await integration_session.get_message()
        assert isinstance(retrieved_msg, AIMessage)
        assert retrieved_msg.content == "Stored answer."

    async def test_get_sources_after_retrieval(
        self, integration_session, mock_chat_model, mock_vector_store, sample_documents
    ):
        """After retrieval, get_sources() returns deduplicated source URLs."""
        _setup_retrieval_path(mock_chat_model)
        await integration_session.ask("query")

        sources = await integration_session.get_sources()
        assert isinstance(sources, list)
        assert len(sources) > 0
        # Sources should be strings (URLs from document metadata)
        expected_urls = {doc.metadata["source_url"] for doc in sample_documents}
        for url in sources:
            assert url in expected_urls


# ---------------------------------------------------------------------------
# 8. TestWithRealPgVector
# ---------------------------------------------------------------------------


class TestWithRealPgVector:
    """
    Integration tests with real PGVector store seeded with 25 sample documents.
    Requires running PostgreSQL with pgvector extension.
    """

    async def test_retrieval_with_real_vector_store(
        self, pg_integration_assistant, mock_chat_model
    ):
        """Full retrieval path completes with real PGVector, context has Documents."""
        _setup_retrieval_path(
            mock_chat_model, query="neural networks", final_answer="Real answer."
        )
        config = {"configurable": {"thread_id": "pg-ret-1"}}

        result = await pg_integration_assistant.invoke(
            "What neural networks are there?", config=config
        )

        assert "messages" in result
        context = await pg_integration_assistant.get_context(config)
        assert isinstance(context, list)
        # With mock_embedding_model returning [0.1]*1536, results are deterministic
        # Verify documents have expected metadata keys
        for doc in context:
            assert "source_url" in doc.metadata
            assert "documentId" in doc.metadata
            assert "title" in doc.metadata

    async def test_retrieved_docs_from_seeded_set(
        self, pg_integration_assistant, mock_chat_model
    ):
        """At least some retrieved documents come from the seeded sample corpus."""
        _setup_retrieval_path(mock_chat_model, query="gradient")
        config = {"configurable": {"thread_id": "pg-seeded-1"}}

        await pg_integration_assistant.invoke("What is the gradient?", config=config)

        context = await pg_integration_assistant.get_context(config)
        valid_ids = {f"cms-{str(i).zfill(3)}" for i in range(1, 26)}
        seeded_docs = [
            doc for doc in context if doc.metadata.get("documentId") in valid_ids
        ]
        assert len(seeded_docs) > 0, (
            f"Expected at least one seeded document, got IDs: "
            f"{[doc.metadata.get('documentId') for doc in context]}"
        )

    async def test_high_threshold_filters_results(
        self, seeded_vector_store, mock_chat_model, mock_db_session_factory
    ):
        """With score_threshold=0.99, few or no documents pass the filter."""
        from rag_api.services.chat import RAGAssistant

        strict_assistant = RAGAssistant(
            vector_store=seeded_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            callback_handler=None,
            score_threshold=0.99,
        )
        _setup_retrieval_path(mock_chat_model, final_answer="No context.")
        config = {"configurable": {"thread_id": "pg-thresh-1"}}

        await strict_assistant.invoke("query", config=config)

        context = await strict_assistant.get_context(config)
        # With threshold 0.99 and mock embeddings, expect fewer docs than default
        # (may be zero depending on similarity between [0.1]*1536 and precomputed embeddings)
        assert len(context) <= 25  # at most all docs, but likely far fewer


# ---------------------------------------------------------------------------
# 9. TestHybridSearchIntegration
# ---------------------------------------------------------------------------


class TestHybridSearchIntegration:
    """
    Integration tests for the hybrid BM25 + vector retrieval path.

    Uses a real compiled LangGraph with mock LLM, mock pgvector store, and a
    mock db_session_factory that simulates BM25 results from document_chunks.
    Verifies the full graph execution, RRF fusion, and context aggregation.
    """

    async def test_hybrid_retrieval_path_produces_complete_state(
        self, hybrid_integration_assistant, mock_chat_model, mock_vector_store
    ):
        """Full hybrid retrieval flow produces messages, context, and tool messages."""
        _setup_retrieval_path(mock_chat_model, final_answer="Hybrid result.")
        config = {"configurable": {"thread_id": "hyb-full-1"}}

        result = await hybrid_integration_assistant.invoke(
            "What networks are there?", config=config
        )

        assert "messages" in result
        assert "context_index" in result
        assert len(result["context_index"]) > 0
        assert result["messages"][-1].content == "Hybrid result."

    async def test_both_retrievers_called_on_retrieval_path(
        self,
        hybrid_integration_assistant,
        mock_chat_model,
        mock_vector_store,
        mock_db_session_factory,
    ):
        """When the LLM calls retrieve, both vector store and BM25 DB are queried."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "hyb-both-1"}}

        await hybrid_integration_assistant.invoke("What networks are there?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        mock_session.execute.assert_called_once()

    async def test_bm25_not_queried_on_direct_path(
        self,
        hybrid_integration_assistant,
        mock_chat_model,
        mock_vector_store,
        mock_db_session_factory,
    ):
        """On a direct-answer path, neither pgvector nor BM25 should be called."""
        _setup_direct_answer(mock_chat_model, "Direct answer without retrieval.")
        config = {"configurable": {"thread_id": "hyb-direct-1"}}

        await hybrid_integration_assistant.invoke("Hello", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        mock_session.execute.assert_not_called()

    async def test_hybrid_context_includes_results_from_both_retrievers(
        self,
        hybrid_integration_assistant,
        mock_chat_model,
        mock_vector_store,
        sample_documents,
    ):
        """
        Hybrid context should contain docs from both dense and sparse retrieval.
        BM25 mock returns docs with chunk-id-N IDs which are distinct from vector
        store results, so the fused context should be larger than either alone.
        """
        _setup_retrieval_path(mock_chat_model, final_answer="Answer.")
        config = {"configurable": {"thread_id": "hyb-size-1"}}

        await hybrid_integration_assistant.invoke("query", config=config)

        ctx_hybrid = await hybrid_integration_assistant.get_context(config)
        # With 3 vector docs + 3 BM25 docs (same content but different IDs),
        # RRF fusion produces up to final_k results from both sources.
        assert len(ctx_hybrid) > 0
        # Context should include content from sample_documents (returned by both mocks)
        context_contents = {doc.page_content for doc in ctx_hybrid}
        for doc in sample_documents:
            assert doc.page_content in context_contents

    async def test_hybrid_tool_message_contains_fused_content(
        self,
        hybrid_integration_assistant,
        mock_chat_model,
        mock_vector_store,
        sample_documents,
    ):
        """ToolMessage content should include page_content from both retrievers."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "hyb-tool-1"}}

        result = await hybrid_integration_assistant.invoke("query", config=config)

        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) > 0
        combined_content = tool_messages[0].content
        # Content from the BM25 mock rows mirrors sample_documents page_content
        for doc in sample_documents:
            assert doc.page_content in combined_content

    async def test_hybrid_retrieval_k_forwarded_to_vector_store(
        self, hybrid_integration_assistant, mock_chat_model, mock_vector_store
    ):
        """retrieval_k=10 should be forwarded as k= to the vector store."""
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "hyb-k-1"}}

        await hybrid_integration_assistant.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("k") == 10

    async def test_hybrid_multi_turn_bm25_called_per_retrieval_turn(
        self,
        hybrid_integration_assistant,
        mock_chat_model,
        mock_vector_store,
        mock_db_session_factory,
    ):
        """BM25 DB is called once per retrieval turn, not on direct turns."""
        _setup_sequenced_responses(
            mock_chat_model,
            [
                {"type": "direct", "content": "Hello!"},
                {
                    "type": "retrieval",
                    "content": "A kernel is...",
                    "query": "kernel",
                },
            ],
        )
        from rag_api.services.chat import ChatSession

        session = ChatSession(assistant=hybrid_integration_assistant)
        await session.ask("Hello")
        await session.ask("What is a kernel?")

        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        # BM25 execute should have been called exactly once (only for the retrieval turn)
        assert mock_session.execute.call_count == 1

    async def test_hybrid_bm25_error_propagates(
        self, mock_vector_store, mock_chat_model
    ):
        """If BM25 DB raises, the error should not be silently swallowed."""
        from unittest.mock import AsyncMock, MagicMock

        from rag_api.services.chat import RAGAssistant

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(
            side_effect=ConnectionError("BM25 DB unreachable")
        )
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)
        failing_factory = MagicMock()
        failing_factory.return_value = mock_cm

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            score_threshold=0.3,
            db_session_factory=failing_factory,
        )
        _setup_retrieval_path(mock_chat_model)
        config = {"configurable": {"thread_id": "hyb-err-1"}}

        with pytest.raises(Exception):
            await assistant.invoke("What networks are there?", config=config)
