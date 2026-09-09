"""
Unit tests for LangGraph node functions in RAGAssistant.

Tests cover each node in isolation by controlling mock LLM responses
to force specific graph paths, then asserting on mock call args and
final state.

Nodes under test:
- route_query — classifies user intent (casual / sufficient / retrieve)
- respond_casual — generates casual responses using the router model (nano)
- dense_retrieve / sparse_retrieve — hybrid search
- rank_filter — fuses results with RRF
- generate — builds context-aware prompt and generates final answer

All external services (Azure OpenAI, PostgreSQL) are mocked.
"""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag_api.models.chat import ContextDoc, RouteDecision, RouterOutput

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_direct_response(content: str = "Hello! How can I help you?"):
    """Create an AIMessage with no tool calls (direct answer)."""
    return AIMessage(content=content, id=f"msg-{uuid4()}")


def _make_router_output(
    decision: RouteDecision = RouteDecision.CASUAL,
    reasoning: str = "test",
    retrieval_query: str | None = None,
):
    """Create a RouterOutput for mocking the route_query node."""
    return RouterOutput(
        decision=decision,
        reasoning=reasoning,
        retrieval_query=retrieval_query,
    )


@pytest.fixture
def mock_router_model():
    """Mock for the router model (nano tier)."""
    model = MagicMock()
    model.ainvoke = AsyncMock()
    # with_structured_output returns a new model that returns RouterOutput
    structured = MagicMock()
    structured.ainvoke = AsyncMock()
    model.with_structured_output = MagicMock(return_value=structured)
    return model


@pytest.fixture
def rag_assistant(
    mock_vector_store, mock_chat_model, mock_db_session_factory, mock_router_model
):
    """Build a real RAGAssistant with mocked vector store, chat model, and router."""
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=mock_vector_store,
        chat_model=mock_chat_model,
        router_model=mock_router_model,
        db_session_factory=mock_db_session_factory,
        callback_handler=None,
        score_threshold=0.3,
    )


def _setup_casual_path(
    mock_router_model,
    response_content="Hello! How can I help you?",
):
    """Configure mocks for the casual response path."""
    router_output = _make_router_output(RouteDecision.CASUAL)
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    casual_response = _make_direct_response(response_content)
    mock_router_model.ainvoke = AsyncMock(return_value=casual_response)
    return casual_response


def _setup_sufficient_path(
    mock_router_model,
    mock_chat_model,
    final_answer="Answer from the context.",
):
    """Configure mocks for the sufficient (context-answerable) path."""
    router_output = _make_router_output(RouteDecision.SUFFICIENT)
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    final_msg = _make_direct_response(final_answer)
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return final_msg


def _setup_retrieval_path(
    mock_router_model,
    mock_chat_model,
    query="neural networks",
    final_answer="According to the documents...",
):
    """Configure mocks for the retrieval path."""
    router_output = _make_router_output(
        RouteDecision.RETRIEVE,
        reasoning="needs retrieval",
        retrieval_query=query,
    )
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    final_msg = _make_direct_response(final_answer)
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return final_msg


# ---------------------------------------------------------------------------
# 1. TestRouteQueryNode
# ---------------------------------------------------------------------------


class TestRouteQueryNode:
    """Test the route_query node behaviour."""

    async def test_casual_route_skips_retrieval(
        self, rag_assistant, mock_router_model, mock_vector_store
    ):
        """When router classifies as CASUAL, graph skips retrieval."""
        _setup_casual_path(mock_router_model)
        config = {"configurable": {"thread_id": "route-casual-1"}}

        result = await rag_assistant.invoke("Hello", config=config)

        assert "messages" in result
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()

    async def test_retrieve_route_triggers_retrieval(
        self, rag_assistant, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """When router classifies as RETRIEVE, vector store is queried."""
        _setup_retrieval_path(mock_router_model, mock_chat_model, query="kernel")
        config = {"configurable": {"thread_id": "route-retrieve-1"}}

        await rag_assistant.invoke("What is a kernel?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        call_args = mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        assert call_args[0][0] == "kernel"

    async def test_sufficient_route_skips_retrieval(
        self, rag_assistant, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """When router classifies as SUFFICIENT, generate is called without retrieval."""
        _setup_sufficient_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "route-sufficient-1"}}

        result = await rag_assistant.invoke("What else can you tell me?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()
        # generate was called (chat_model.ainvoke for knowledge answer)
        mock_chat_model.ainvoke.assert_called_once()
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)


# ---------------------------------------------------------------------------
# 2. TestRespondCasualNode
# ---------------------------------------------------------------------------


class TestRespondCasualNode:
    """Test the respond_casual node behaviour."""

    async def test_casual_uses_router_model(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """Casual responses should use the router model (nano), not the general model."""
        _setup_casual_path(mock_router_model)
        config = {"configurable": {"thread_id": "casual-model-1"}}

        await rag_assistant.invoke("Gracias!", config=config)

        # router_model.ainvoke should be called for casual response
        mock_router_model.ainvoke.assert_called_once()
        # general chat_model.ainvoke should NOT be called
        mock_chat_model.ainvoke.assert_not_called()

    async def test_casual_response_content(self, rag_assistant, mock_router_model):
        """Casual path should return the response from the router model."""
        _setup_casual_path(mock_router_model, response_content="You are welcome!")
        config = {"configurable": {"thread_id": "casual-content-1"}}

        result = await rag_assistant.invoke("Gracias", config=config)

        last_msg = result["messages"][-1]
        assert last_msg.content == "You are welcome!"


# ---------------------------------------------------------------------------
# 3. TestRetrievalPath
# ---------------------------------------------------------------------------


class TestRetrievalPath:
    """Test the retrieval pipeline (dense + sparse + rank_filter)."""

    async def test_retrieval_produces_context(
        self,
        rag_assistant,
        mock_router_model,
        mock_chat_model,
        mock_vector_store,
        sample_documents,
    ):
        """Full retrieval path should produce context and a final AIMessage."""
        _setup_retrieval_path(
            mock_router_model,
            mock_chat_model,
            final_answer="Networks include softmax and attention.",
        )
        config = {"configurable": {"thread_id": "ret-ctx-1"}}

        result = await rag_assistant.invoke("What networks are there?", config=config)

        context = await rag_assistant.get_sources(config)
        assert isinstance(context, list)
        assert len(context) > 0
        assert all(isinstance(m, dict) for m in context)
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        assert last_msg.content == "Networks include softmax and attention."

    async def test_retrieval_empty_results(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """When both vector store and BM25 return empty, context is empty."""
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
            router_model=mock_router_model,
            db_session_factory=empty_factory,
            score_threshold=0.3,
        )
        _setup_retrieval_path(
            mock_router_model,
            mock_chat_model,
            final_answer="I have no information about that.",
        )
        config = {"configurable": {"thread_id": "ret-empty-1"}}

        result = await assistant.invoke("What is string theory?", config=config)

        context = await assistant.get_sources(config)
        assert context == []
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)

    async def test_retrieve_score_threshold_passed(
        self, rag_assistant, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """The score_threshold from constructor should be forwarded to the search call."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "ret-thresh-1"}}

        await rag_assistant.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("score_threshold") == 0.3

    async def test_retrieve_passes_k_to_vector_store(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """retrieval_k reaches the vector store scaled by dense_overfetch, which
        compensates for the availability filter applied to the results."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            retrieval_k=15,
        )
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "ret-k-1"}}

        await assistant.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("k") == 15 * assistant.dense_overfetch


# ---------------------------------------------------------------------------
# 4. TestGenerateNode
# ---------------------------------------------------------------------------


class TestGenerateNode:
    """Test the generate node behaviour."""

    async def test_generate_system_prompt_contains_docs(
        self,
        rag_assistant,
        mock_router_model,
        mock_chat_model,
        mock_vector_store,
        sample_documents,
    ):
        """The system message in generate should contain retrieved document content."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "gen-sys-1"}}

        await rag_assistant.invoke("query", config=config)

        generate_call_args = mock_chat_model.ainvoke.call_args[0][0]
        system_msg = generate_call_args[0]
        assert isinstance(system_msg, SystemMessage)
        # Should contain base prompt + context extension
        for doc in sample_documents:
            assert doc.page_content in system_msg.content

    async def test_generate_filters_tool_call_messages(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """AI messages with tool_calls should be excluded from the generate prompt."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "gen-filter-1"}}

        await rag_assistant.invoke("query", config=config)

        generate_call_args = mock_chat_model.ainvoke.call_args[0][0]
        ai_messages_in_prompt = [
            m for m in generate_call_args if isinstance(m, AIMessage)
        ]
        for msg in ai_messages_in_prompt:
            assert not msg.tool_calls, (
                "AI messages with tool_calls should be filtered out"
            )

    async def test_sufficient_path_uses_base_prompt_only(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """SUFFICIENT path with empty active_context should use base prompt only."""
        _setup_sufficient_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "gen-sufficient-1"}}

        await rag_assistant.invoke("What else?", config=config)

        generate_call_args = mock_chat_model.ainvoke.call_args[0][0]
        system_msg = generate_call_args[0]
        assert isinstance(system_msg, SystemMessage)
        # No docs in active_context on a fresh thread → no context extension
        assert "retrieved context" not in system_msg.content


# ---------------------------------------------------------------------------
# 5. TestConditionalRouting
# ---------------------------------------------------------------------------


class TestConditionalRouting:
    """Test the route_decision_edges routing logic."""

    async def test_casual_routes_to_respond_casual(
        self, rag_assistant, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """CASUAL → respond_casual → END, no retrieval."""
        _setup_casual_path(mock_router_model)
        config = {"configurable": {"thread_id": "routing-casual-1"}}

        await rag_assistant.invoke("Hello", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()
        # router_model.ainvoke called for casual response (not general model)
        mock_router_model.ainvoke.assert_called_once()
        mock_chat_model.ainvoke.assert_not_called()

    async def test_retrieve_routes_to_retrieval_and_generate(
        self, rag_assistant, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """RETRIEVE → dense+sparse → rank_filter → generate → END."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "routing-retrieve-1"}}

        await rag_assistant.invoke("What networks are there?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        mock_chat_model.ainvoke.assert_called_once()

    async def test_sufficient_routes_to_generate(
        self, rag_assistant, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """SUFFICIENT → generate → END, no retrieval."""
        _setup_sufficient_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "routing-sufficient-1"}}

        await rag_assistant.invoke("What else can you tell me?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()
        mock_chat_model.ainvoke.assert_called_once()


# ---------------------------------------------------------------------------
# 6. TestStateTransitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    """Test state shape after different graph paths."""

    async def test_state_after_casual_answer(self, rag_assistant, mock_router_model):
        """Casual path: messages present, no context."""
        _setup_casual_path(mock_router_model)
        config = {"configurable": {"thread_id": "state-casual-1"}}

        await rag_assistant.invoke("Hello", config=config)

        state = rag_assistant.graph.get_state(config).values
        assert "messages" in state
        assert len(state["messages"]) >= 2  # HumanMessage + AIMessage
        assert state.get("route_decision") == "casual"

    async def test_state_after_retrieval_path(
        self, rag_assistant, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """Retrieval path: sources_index populated."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "state-ret-1"}}

        await rag_assistant.invoke("What networks are there?", config=config)

        state = rag_assistant.graph.get_state(config).values
        assert "messages" in state
        assert "sources_index" in state
        assert len(state["sources_index"]) > 0
        assert state.get("route_decision") == "retrieve"

    async def test_multiple_invocations_accumulate_messages(
        self, rag_assistant, mock_router_model
    ):
        """Same thread_id across invocations should accumulate message history."""
        config = {"configurable": {"thread_id": "state-multi-1"}}

        _setup_casual_path(mock_router_model, response_content="Answer 1")
        await rag_assistant.invoke("Question 1", config=config)
        state_1 = rag_assistant.graph.get_state(config).values
        msg_count_1 = len(state_1["messages"])

        _setup_casual_path(mock_router_model, response_content="Answer 2")
        await rag_assistant.invoke("Question 2", config=config)
        state_2 = rag_assistant.graph.get_state(config).values
        msg_count_2 = len(state_2["messages"])

        assert msg_count_2 > msg_count_1
        human_messages = [m for m in state_2["messages"] if isinstance(m, HumanMessage)]
        assert len(human_messages) == 2


# ---------------------------------------------------------------------------
# 7. TestEdgeCases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and error scenarios for graph nodes."""

    async def test_empty_message(self, rag_assistant, mock_router_model):
        """Empty string input should not crash the graph."""
        _setup_casual_path(
            mock_router_model, response_content="I did not understand your question."
        )
        config = {"configurable": {"thread_id": "edge-empty-1"}}

        result = await rag_assistant.invoke("", config=config)

        assert "messages" in result
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)

    async def test_router_error_propagates(self, rag_assistant, mock_router_model):
        """If the router LLM raises an exception, it should propagate."""
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            side_effect=RuntimeError("LLM unavailable")
        )
        config = {"configurable": {"thread_id": "edge-router-err-1"}}

        with pytest.raises(RuntimeError, match="LLM unavailable"):
            await rag_assistant.invoke("Hello", config=config)

    async def test_vector_store_error_propagates(
        self, rag_assistant, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """If vector store raises during retrieval, the error should propagate."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            side_effect=ConnectionError("DB unreachable")
        )
        config = {"configurable": {"thread_id": "edge-vs-err-1"}}

        with pytest.raises(Exception):
            await rag_assistant.invoke("What networks are there?", config=config)


# ---------------------------------------------------------------------------
# 8. TestActiveContextPool
# ---------------------------------------------------------------------------


class TestActiveContextPool:
    """Tests for the active_context pool: state shape, dedup, LRU, and cross-turn carry."""

    def _make_context_doc(self, doc_id: str, rrf_score: float = 0.5, turn: int = 0):
        return ContextDoc(
            doc_id=doc_id,
            page_content=f"Content of {doc_id}",
            metadata={"source": doc_id},
            rrf_score=rrf_score,
            turn=turn,
        )

    async def test_retrieval_populates_active_context(
        self,
        rag_assistant,
        mock_router_model,
        mock_chat_model,
        mock_vector_store,
        sample_documents,
    ):
        """After a retrieval turn, active_context should be non-empty."""
        _setup_retrieval_path(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "ac-pop-1"}}

        await rag_assistant.invoke("What networks are there?", config=config)

        state = rag_assistant.graph.get_state(config).values
        active_context = state.get("active_context") or []
        assert len(active_context) > 0
        assert all(isinstance(cd, ContextDoc) for cd in active_context)

    async def test_casual_path_leaves_active_context_empty(
        self, rag_assistant, mock_router_model
    ):
        """Casual path never touches active_context; it stays empty."""
        _setup_casual_path(mock_router_model)
        config = {"configurable": {"thread_id": "ac-casual-1"}}

        await rag_assistant.invoke("Hello", config=config)

        state = rag_assistant.graph.get_state(config).values
        active_context = state.get("active_context") or []
        assert active_context == []

    async def test_active_context_carries_over_to_sufficient_turn(
        self,
        rag_assistant,
        mock_router_model,
        mock_chat_model,
        mock_vector_store,
        sample_documents,
    ):
        """Docs retrieved in turn 1 should still be in active_context on turn 2 (sufficient)."""
        config = {"configurable": {"thread_id": "ac-carryover-1"}}

        # Turn 1: retrieve
        _setup_retrieval_path(
            mock_router_model, mock_chat_model, final_answer="First answer."
        )
        await rag_assistant.invoke("What networks are there?", config=config)

        state_after_t1 = rag_assistant.graph.get_state(config).values
        t1_context = state_after_t1.get("active_context") or []
        assert len(t1_context) > 0, "Turn 1 should populate active_context"

        # Turn 2: sufficient (no new retrieval)
        _setup_sufficient_path(
            mock_router_model, mock_chat_model, final_answer="Second answer."
        )
        await rag_assistant.invoke("Can you expand on that?", config=config)

        state_after_t2 = rag_assistant.graph.get_state(config).values
        t2_context = state_after_t2.get("active_context") or []
        # active_context is preserved on sufficient path
        assert len(t2_context) == len(t1_context)
        t1_ids = {cd.doc_id for cd in t1_context}
        t2_ids = {cd.doc_id for cd in t2_context}
        assert t1_ids == t2_ids

    async def test_generate_uses_context_prompt_when_active_context_present(
        self,
        rag_assistant,
        mock_router_model,
        mock_chat_model,
        mock_vector_store,
        sample_documents,
    ):
        """generate should inject docs into the system prompt when active_context is non-empty."""
        config = {"configurable": {"thread_id": "ac-prompt-1"}}

        # Turn 1: populate active_context via retrieval
        _setup_retrieval_path(mock_router_model, mock_chat_model, final_answer="T1.")
        await rag_assistant.invoke("What networks are there?", config=config)

        # Turn 2: sufficient — generate should still include context from T1
        _setup_sufficient_path(mock_router_model, mock_chat_model, final_answer="T2.")
        await rag_assistant.invoke("Can you expand on that?", config=config)

        generate_call_args = mock_chat_model.ainvoke.call_args[0][0]
        system_msg = generate_call_args[0]
        assert isinstance(system_msg, SystemMessage)
        assert "retrieved context" in system_msg.content

    async def test_lru_cap_limits_pool_size(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """active_context_max cap should prevent pool from growing beyond limit."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            retrieval_k=10,
            final_k=5,
            active_context_max=3,
        )

        # Run two retrieval turns; each contributes up to final_k=5 docs.
        # With cap=3, the pool must never exceed 3 entries.
        config = {"configurable": {"thread_id": "ac-cap-1"}}
        _setup_retrieval_path(mock_router_model, mock_chat_model, final_answer="T1.")
        await assistant.invoke("First question", config=config)

        _setup_retrieval_path(mock_router_model, mock_chat_model, final_answer="T2.")
        await assistant.invoke("Second question", config=config)

        state = assistant.graph.get_state(config).values
        active_context = state.get("active_context") or []
        assert len(active_context) <= 3

    async def test_dedup_on_reretrieved_document(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
        sample_documents,
    ):
        """A document retrieved on two consecutive turns should appear only once in the pool."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )
        config = {"configurable": {"thread_id": "ac-dedup-1"}}

        _setup_retrieval_path(mock_router_model, mock_chat_model, final_answer="T1.")
        await assistant.invoke("query", config=config)
        _setup_retrieval_path(mock_router_model, mock_chat_model, final_answer="T2.")
        await assistant.invoke("query again", config=config)

        state = assistant.graph.get_state(config).values
        active_context = state.get("active_context") or []
        doc_ids = [cd.doc_id for cd in active_context if cd.doc_id is not None]
        assert len(doc_ids) == len(set(doc_ids)), (
            "Duplicate doc_ids found in active_context"
        )


# ---------------------------------------------------------------------------
# 9. TestDetectedLanguage
# ---------------------------------------------------------------------------


class TestDetectedLanguage:
    """Tests that detected_language is set and propagated correctly through the graph."""

    def test_router_output_default_language_is_spanish(self):
        """RouterOutput.detected_language defaults to 'es' when not explicitly set."""
        output = RouterOutput(
            decision=RouteDecision.CASUAL,
            reasoning="small talk",
        )
        assert output.detected_language == "es"

    def test_router_output_accepts_english(self):
        """RouterOutput accepts 'en' as detected_language."""
        output = RouterOutput(
            decision=RouteDecision.RETRIEVE,
            reasoning="knowledge query",
            retrieval_query="decision trees",
            detected_language="en",
        )
        assert output.detected_language == "en"

    async def test_detected_language_in_state_after_casual(
        self, rag_assistant, mock_router_model
    ):
        """Casual path: detected_language is present in final state."""
        router_output = RouterOutput(
            decision=RouteDecision.CASUAL,
            reasoning="greeting",
            detected_language="es",
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_output
        )
        mock_router_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="Hello!", id=f"msg-{uuid4()}")
        )
        config = {"configurable": {"thread_id": "lang-casual-es-1"}}

        result = await rag_assistant.invoke("Hello", config=config)

        assert result.get("detected_language") == "es"

    async def test_detected_language_english_in_state_after_retrieve(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """RETRIEVE path with English query: detected_language='en' is in final state."""
        router_output = RouterOutput(
            decision=RouteDecision.RETRIEVE,
            reasoning="needs retrieval",
            retrieval_query="decision trees depth",
            detected_language="en",
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_output
        )
        mock_chat_model.ainvoke = AsyncMock(
            return_value=AIMessage(
                content="Here are the documents.", id=f"msg-{uuid4()}"
            )
        )
        config = {"configurable": {"thread_id": "lang-retrieve-en-1"}}

        result = await rag_assistant.invoke(
            "What decision trees exist?", config=config
        )

        assert result.get("detected_language") == "en"

    async def test_detected_language_persists_across_turns(
        self, rag_assistant, mock_router_model, mock_chat_model
    ):
        """detected_language from the last router call is preserved in state across turns."""
        config = {"configurable": {"thread_id": "lang-persist-1"}}

        # Turn 1 — Spanish
        router_es = RouterOutput(
            decision=RouteDecision.CASUAL,
            reasoning="greeting",
            detected_language="es",
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_es
        )
        mock_router_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="Hello", id=f"msg-{uuid4()}")
        )
        await rag_assistant.invoke("Hello", config=config)

        # Turn 2 — English
        router_en = RouterOutput(
            decision=RouteDecision.CASUAL,
            reasoning="greeting",
            detected_language="en",
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_en
        )
        mock_router_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="Hello", id=f"msg-{uuid4()}")
        )
        result = await rag_assistant.invoke("Hello", config=config)

        # Last turn sets detected_language to "en" (reducer: _last_value)
        assert result.get("detected_language") == "en"


class TestFormatActiveContext:
    """Verify the _format_active_context helper strips metadata + summary
    prefixes from non-first chunks per source so the LLM context isn't
    cluttered with the same header repeated for every chunk."""

    def test_strips_both_prefixes_for_non_first_chunk(self):
        from rag_api.services.chat import _format_active_context

        meta_prefix = "[Metadatos: Título: T | Autores: A]\n"
        summ_prefix = "[Resumen: summary]\n\n"
        body1 = "Body 1."
        body2 = "Body 2."

        cd1 = ContextDoc(
            doc_id="1",
            page_content=meta_prefix + summ_prefix + body1,
            metadata={"source_url": "http://src/a"},
            rrf_score=0.9,
            turn=1,
        )
        cd2 = ContextDoc(
            doc_id="2",
            page_content=meta_prefix + summ_prefix + body2,
            metadata={"source_url": "http://src/a"},
            rrf_score=0.8,
            turn=1,
        )

        out = _format_active_context([cd1, cd2])

        # First chunk keeps both prefixes (attribution for the LLM)
        assert meta_prefix in out
        assert summ_prefix in out
        # Second chunk has both stripped — exactly one occurrence of each prefix
        assert out.count("[Metadatos:") == 1
        assert out.count("[Resumen:") == 1
        # Both bodies are still present
        assert body1 in out
        assert body2 in out

    def test_strips_metadata_when_summary_prefix_absent(self):
        from rag_api.services.chat import _format_active_context

        meta_prefix = "[Metadatos: Título: T]\n"
        body = "Chunk body."

        cd1 = ContextDoc(
            doc_id="1",
            page_content=meta_prefix + body,
            metadata={"source_url": "http://src/a"},
            rrf_score=0.9,
            turn=1,
        )
        cd2 = ContextDoc(
            doc_id="2",
            page_content=meta_prefix + body,
            metadata={"source_url": "http://src/a"},
            rrf_score=0.8,
            turn=1,
        )

        out = _format_active_context([cd1, cd2])
        # Metadata prefix appears exactly once (first chunk); second chunk stripped.
        assert out.count("[Metadatos:") == 1
        assert out.count(body) == 2

    def test_no_prefix_chunks_pass_through_unchanged(self):
        from rag_api.services.chat import _format_active_context

        body = "Text without prefixes."
        cd = ContextDoc(
            doc_id="1",
            page_content=body,
            metadata={"source_url": "http://src/a"},
            rrf_score=0.9,
            turn=1,
        )
        out = _format_active_context([cd])
        assert body in out
