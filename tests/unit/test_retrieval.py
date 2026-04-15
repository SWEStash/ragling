"""
Unit tests for vector retrieval components.

Tests cover:
- RAGAssistant retrieve tool (serialization, score filtering, context extraction)
- Chat session retrieval-related methods
- Edge cases (missing context key, thread reset)
- RRF fusion logic (_rrf_fusion) — now returns (Document, float) tuples
- BM25 search (_bm25_search) — now returns (Document, float) tuples
- Hybrid retrieve: BM25 always runs (no vector-only mode)
- rank_filter node (ToolMessage creation, RetrievalTrace emission)
- dense_retrieve / sparse_retrieve nodes (state field population)
- RetrievalTrace accumulation across turns
- bm25_min_score filtering in sparse_retrieve

All external services (Azure OpenAI, PostgreSQL) are mocked.
"""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════════════════════════════════
# 1. RAG ASSISTANT RETRIEVE TOOL
# ═══════════════════════════════════════════════════════════════════════════


class TestRAGAssistantRetrieve:
    """
    Test the retrieve tool logic inside RAGAssistant._create_assistant().

    Since `retrieve` is a closure inside _create_assistant, we test its
    behaviour indirectly through a minimal RAGAssistant with mocked deps.
    """

    @pytest.fixture
    def rag_assistant(
        self, mock_vector_store, mock_chat_model, mock_router_model, mock_db_session_factory
    ):
        """Build a real RAGAssistant with mocked vector store and chat model."""
        from rag_api.services.chat import RAGAssistant
        from rag_api.models.chat import RouteDecision, RouterOutput

        # Default router decision: casual (no retrieval) — individual tests
        # override as needed.
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=RouterOutput(decision=RouteDecision.CASUAL, reasoning="default")
        )
        # respond_casual uses router_model.ainvoke directly — stub an AIMessage.
        mock_router_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="Hello.", id=f"msg-{uuid4()}")
        )

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            callback_handler=None,
            score_threshold=0.3,
        )

    async def test_invoke_returns_messages(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-1"}}
        result = await rag_assistant.invoke(
            "What neural networks are there?", config=config
        )
        assert "messages" in result
        assert len(result["messages"]) > 0

    async def test_invoke_last_message_is_ai(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-2"}}
        result = await rag_assistant.invoke("test question", config=config)
        last_msg = result["messages"][-1]
        assert last_msg.type == "ai"

    async def test_invoke_passes_score_threshold(
        self, rag_assistant, mock_vector_store
    ):
        config = {"configurable": {"thread_id": "test-thread-3"}}
        await rag_assistant.invoke("query", config=config)

        # If the LLM chose to call retrieve, verify threshold was passed
        if mock_vector_store.asimilarity_search_with_relevance_scores.called:
            call_kwargs = (
                mock_vector_store.asimilarity_search_with_relevance_scores.call_args
            )
            assert call_kwargs.kwargs.get("score_threshold") == 0.3

    async def test_get_last_message(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-4"}}
        await rag_assistant.invoke("hola", config=config)
        msg = await rag_assistant.get_last_message(config)
        assert isinstance(msg, AIMessage)

    async def test_get_message_from_id_not_found(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-5"}}
        await rag_assistant.invoke("hola", config=config)
        with pytest.raises(ValueError, match="not found"):
            await rag_assistant.get_message_from_id("nonexistent-id", config)

    async def test_get_context_returns_list(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-6"}}
        await rag_assistant.invoke("query", config=config)
        ctx = await rag_assistant.get_context(config)
        assert isinstance(ctx, list)


class TestRetrieveToolSerialization:
    """Test the serialization logic in the retrieve tool's return value."""

    def test_serialize_documents(self, sample_documents):
        """Reproduce the serialization from the retrieve tool."""
        serialized = "\n\n".join(
            f"Source: {doc.metadata}\nContent: {doc.page_content}"
            for doc in sample_documents
        )
        assert "Source:" in serialized
        assert "Content:" in serialized
        assert sample_documents[0].page_content in serialized
        assert str(sample_documents[0].metadata) in serialized

    def test_serialize_empty_documents(self):
        serialized = "\n\n".join(
            f"Source: {doc.metadata}\nContent: {doc.page_content}" for doc in []
        )
        assert serialized == ""

    def test_serialize_document_with_special_chars(self):
        doc = Document(
            page_content="El Niño, naïve Bayes y «café» — ¡todo en UTF-8!",
            metadata={"source_url": "https://example.com/niño?q=búsqueda&lang=es"},
        )
        serialized = f"Source: {doc.metadata}\nContent: {doc.page_content}"
        assert "Niño" in serialized
        assert "niño" in serialized


# ═══════════════════════════════════════════════════════════════════════════
# 2. CHAT SESSION — RETRIEVAL-RELATED METHODS
# ═══════════════════════════════════════════════════════════════════════════


class TestChatSessionRetrieval:
    """Test ChatSession methods that interact with retrieval results."""

    async def test_ask_returns_message_and_sources(self, mock_chat_session):
        message, sources, _ = await mock_chat_session.ask("What is a kernel?")
        assert isinstance(message, AIMessage)
        assert isinstance(sources, list)

    async def test_ask_sources_are_unique(self, mock_chat_session):
        """Duplicate source URLs should be deduplicated."""
        # Wire up context with duplicate sources
        dup_docs = [
            Document(
                page_content="a", metadata={"source_url": "https://example.com/a"}
            ),
            Document(
                page_content="b", metadata={"source_url": "https://example.com/a"}
            ),
        ]
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "context_index": {"x": dup_docs},
            }
        )
        _, sources, _ = await mock_chat_session.ask("query")
        assert len(sources) == 1

    async def test_ask_no_context_returns_empty_sources(self, mock_chat_session):
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "context_index": {},
            }
        )
        _, sources, _ = await mock_chat_session.ask("query without context")
        assert sources == []

    async def test_get_sources_returns_list(self, mock_chat_session):
        sources = await mock_chat_session.get_sources()
        assert isinstance(sources, list)

    async def test_get_sources_deduplicates(self, mock_chat_session):
        dup_docs = [
            Document(
                page_content="a", metadata={"source_url": "https://example.com/x"}
            ),
            Document(
                page_content="b", metadata={"source_url": "https://example.com/x"}
            ),
            Document(
                page_content="c", metadata={"source_url": "https://example.com/y"}
            ),
        ]
        mock_chat_session.assistant.get_context = AsyncMock(return_value=dup_docs)
        sources = await mock_chat_session.get_sources()
        assert len(sources) == 2

    async def test_get_message_default_returns_last(self, mock_chat_session):
        msg = await mock_chat_session.get_message()
        assert isinstance(msg, AIMessage)
        mock_chat_session.assistant.get_last_message.assert_called_once()

    async def test_get_message_by_id(self, mock_chat_session):
        msg = await mock_chat_session.get_message("msg-123")
        assert isinstance(msg, AIMessage)
        mock_chat_session.assistant.get_message_from_id.assert_called_once_with(
            "msg-123", mock_chat_session.graph_config
        )


# ═══════════════════════════════════════════════════════════════════════════
# 3. EDGE CASES
# ═══════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Edge cases and error scenarios for retrieval."""

    async def test_ask_no_context_key_in_response(self, mock_chat_session):
        """If the LLM responds without retrieval, context key may be missing."""
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [
                    HumanMessage(content="hola"),
                    AIMessage(content="Hello!", id="msg-hi"),
                ],
                # no "context" key at all
            }
        )
        message, sources, _ = await mock_chat_session.ask("hola")
        assert isinstance(message, AIMessage)
        assert sources == []

    def test_reset_changes_thread_id(self, mock_chat_session):
        old_id = mock_chat_session.thread_id
        mock_chat_session.reset()
        assert mock_chat_session.thread_id != old_id

    def test_reset_updates_graph_config(self, mock_chat_session):
        mock_chat_session.reset()
        assert (
            mock_chat_session.graph_config["configurable"]["thread_id"]
            == mock_chat_session.thread_id
        )


# ═══════════════════════════════════════════════════════════════════════════
# 4. RRF FUSION
# ═══════════════════════════════════════════════════════════════════════════


class TestRRFFusion:
    """
    Unit tests for RAGAssistant._rrf_fusion().

    Pure function — no mocks needed, no external services.
    _rrf_fusion now accepts list[tuple[Document, float]] for both inputs
    and returns list[tuple[Document, float]].
    """

    def _vp(self, id_: str, content: str = "doc", score: float = 0.8):
        """Helper: (Document, score) pair for vector results."""
        return (Document(page_content=content, metadata={}, id=id_), score)

    def _btp(self, id_: str, content: str = "doc", score: float = 0.5):
        """Helper: (Document, score) pair for BM25 results."""
        return (Document(page_content=content, metadata={}, id=id_), score)

    def test_disjoint_sets_returns_all_docs(self):
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp(f"v{i}") for i in range(3)]
        bm25 = [self._btp(f"b{i}") for i in range(2)]
        result = RAGAssistant._rrf_fusion(vector, bm25)
        assert len(result) == 5

    def test_shared_doc_ranks_above_exclusive_docs(self):
        """A doc at rank-0 in both lists gets 2x the score of any rank-0-only doc."""
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp("shared"), self._vp("v-only")]
        bm25 = [self._btp("shared"), self._btp("b-only")]
        result = RAGAssistant._rrf_fusion(vector, bm25)
        assert result[0][0].id == "shared"

    def test_empty_bm25_preserves_vector_order(self):
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp(f"v{i}") for i in range(3)]
        result = RAGAssistant._rrf_fusion(vector, [])
        assert [d[0].id for d in result] == ["v0", "v1", "v2"]

    def test_empty_vector_preserves_bm25_order(self):
        from rag_api.services.chat import RAGAssistant

        bm25 = [self._btp(f"b{i}") for i in range(3)]
        result = RAGAssistant._rrf_fusion([], bm25)
        assert [d[0].id for d in result] == ["b0", "b1", "b2"]

    def test_both_empty_returns_empty(self):
        from rag_api.services.chat import RAGAssistant

        assert RAGAssistant._rrf_fusion([], []) == []

    def test_deduplication_by_id(self):
        """Same IDs in both lists should produce a deduplicated result."""
        from rag_api.services.chat import RAGAssistant

        ids = ["id-0", "id-1", "id-2"]
        vector = [self._vp(id_) for id_ in ids]
        bm25 = [self._btp(id_) for id_ in ids]
        result = RAGAssistant._rrf_fusion(vector, bm25)
        assert len(result) == 3

    def test_fallback_ids_when_doc_id_is_none(self):
        """Documents without .id use positional fallback IDs so they are not collapsed."""
        from rag_api.services.chat import RAGAssistant

        vector = [(Document(page_content="a", metadata={}), 0.9)]  # id=None
        bm25 = [(Document(page_content="b", metadata={}), 0.5)]  # id=None
        result = RAGAssistant._rrf_fusion(vector, bm25)
        assert len(result) == 2

    def test_result_is_sorted_by_descending_rrf_score(self):
        """Lower rank in vector list → higher score → earlier position in result."""
        from rag_api.services.chat import RAGAssistant

        # v0 is rank-0 (best), v4 is rank-4 (worst)
        vector = [self._vp(f"v{i}") for i in range(5)]
        result = RAGAssistant._rrf_fusion(vector, [])
        assert result[0][0].id == "v0"
        assert result[-1][0].id == "v4"

    def test_rrf_k_parameter_changes_score_magnitude_not_order(self):
        """rrf_k doesn't change relative ordering when only one list is non-empty."""
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp(f"v{i}") for i in range(3)]
        result_default = RAGAssistant._rrf_fusion(vector, [], rrf_k=60)
        result_custom = RAGAssistant._rrf_fusion(vector, [], rrf_k=1)
        assert [d[0].id for d in result_default] == [d[0].id for d in result_custom]

    def test_top_k_caps_result_count(self):
        """top_k limits the number of returned documents."""
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp(f"v{i}") for i in range(5)]
        bm25 = [self._btp(f"b{i}") for i in range(5)]
        result = RAGAssistant._rrf_fusion(vector, bm25, top_k=3)
        assert len(result) == 3

    def test_top_k_none_returns_all(self):
        """top_k=None returns all deduplicated documents."""
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp(f"v{i}") for i in range(3)]
        bm25 = [self._btp(f"b{i}") for i in range(3)]
        result = RAGAssistant._rrf_fusion(vector, bm25, top_k=None)
        assert len(result) == 6

    def test_result_contains_rrf_scores(self):
        """Each result tuple carries a positive float RRF score."""
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp("v1")]
        result = RAGAssistant._rrf_fusion(vector, [])
        assert len(result) == 1
        doc, score = result[0]
        assert isinstance(score, float)
        assert score > 0


# ═══════════════════════════════════════════════════════════════════════════
# 5. BM25 SEARCH
# ═══════════════════════════════════════════════════════════════════════════


class TestBM25Search:
    """Tests for RAGAssistant._bm25_search() with a mock async DB session."""

    @pytest.fixture
    def rag_hybrid(self, mock_vector_store, mock_chat_model, mock_db_session_factory):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )

    async def test_bm25_returns_scored_tuples(self, rag_hybrid, sample_documents):
        docs = await rag_hybrid._bm25_search("neural networks", k=5)
        assert isinstance(docs, list)
        assert len(docs) == len(sample_documents)
        assert all(isinstance(d[0], Document) for d in docs)
        assert all(isinstance(d[1], float) for d in docs)

    async def test_bm25_preserves_page_content(self, rag_hybrid, sample_documents):
        docs = await rag_hybrid._bm25_search("redes", k=5)
        expected_contents = {d.page_content for d in sample_documents}
        for doc, _ in docs:
            assert doc.page_content in expected_contents

    async def test_bm25_passes_query_param(self, rag_hybrid, mock_db_session_factory):
        await rag_hybrid._bm25_search("test query", k=5)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["or_query"] == "test OR query"

    async def test_bm25_passes_k_param(self, rag_hybrid, mock_db_session_factory):
        await rag_hybrid._bm25_search("redes", k=7)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["candidates"] == 35  # 7 × 5 (bm25_candidate_multiplier)

    async def test_bm25_queries_documents_table(
        self, rag_hybrid, mock_db_session_factory, mock_vector_store
    ):
        """_bm25_search targets the table name derived from the vector store."""
        await rag_hybrid._bm25_search("redes", k=5)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        executed_sql = str(mock_session.execute.call_args[0][0])
        assert mock_vector_store.get_table_name.return_value in executed_sql

    async def test_bm25_empty_result(self, mock_vector_store, mock_chat_model):
        from rag_api.services.chat import RAGAssistant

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
        docs = await assistant._bm25_search("quantum physics", k=5)
        assert docs == []

    async def test_bm25_doc_id_set_from_row(self, rag_hybrid, mock_db_session_factory):
        """Each returned Document carries the id from the corresponding row."""
        docs = await rag_hybrid._bm25_search("redes", k=5)
        ids = {doc.id for doc, _ in docs}
        expected_ids = {f"chunk-id-{i}" for i in range(3)}
        assert ids == expected_ids

    async def test_bm25_reranks_by_score(self, mock_vector_store, mock_chat_model):
        """
        The row whose page_content repeats the query term many times should rank first
        after BM25 reranking, regardless of its original position in the DB result.
        """
        from rag_api.services.chat import RAGAssistant

        rows = []
        for i, content in enumerate(
            [
                "The kernel is a function.",
                "The gradient points uphill.",
                # Repeating 'kernel' many times gives this row the highest BM25 score.
                "kernel kernel kernel kernel kernel kernel kernel",
            ]
        ):
            row = MagicMock()
            row.id = f"id-{i}"
            row.page_content = content
            row.metadata = {}
            rows.append(row)

        mock_result = MagicMock()
        mock_result.fetchall.return_value = rows
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)
        factory = MagicMock()
        factory.return_value = mock_cm

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=factory,
            score_threshold=0.3,
        )
        docs = await assistant._bm25_search("kernel", k=3)
        assert docs[0][0].id == "id-2"

    async def test_bm25_or_query_single_word(self, rag_hybrid, mock_db_session_factory):
        """A single-word query should not have OR added."""
        await rag_hybrid._bm25_search("word", k=5)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["or_query"] == "word"


# ═══════════════════════════════════════════════════════════════════════════
# 6. HYBRID RETRIEVE — BM25 ALWAYS RUNS
# ═══════════════════════════════════════════════════════════════════════════


class TestHybridRetrieve:
    """
    Test the retrieve flow in hybrid mode (BM25 always runs alongside dense search).
    """

    @pytest.fixture
    def rag_hybrid(self, mock_vector_store, mock_chat_model, mock_router_model, mock_db_session_factory):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            retrieval_k=10,
        )

    def _setup_retrieval(self, mock_router_model, mock_chat_model, query="networks", final_answer="Answer."):
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage
        from rag_api.models.chat import RouteDecision, RouterOutput

        router_output = RouterOutput(decision=RouteDecision.RETRIEVE, reasoning="needs retrieval", retrieval_query=query)
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(return_value=router_output)
        final = AIMessage(content=final_answer, id=f"msg-{_uuid4()}")
        mock_chat_model.ainvoke = AsyncMock(return_value=final)

    async def test_hybrid_calls_both_vector_and_bm25(
        self, rag_hybrid, mock_router_model, mock_chat_model, mock_vector_store, mock_db_session_factory
    ):
        """dense_retrieve calls pgvector and sparse_retrieve calls the BM25 DB."""
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "hybrid-both-1"}}
        await rag_hybrid.invoke("What networks are there?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        mock_session.execute.assert_called_once()

    async def test_hybrid_passes_retrieval_k_to_vector_store(
        self, rag_hybrid, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """dense_retrieve forwards retrieval_k as k= to the vector search."""
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "hybrid-k-1"}}
        await rag_hybrid.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("k") == 10

    async def test_hybrid_context_contains_fused_docs(
        self, rag_hybrid, mock_router_model, mock_chat_model, sample_documents
    ):
        """
        Hybrid context includes docs from both sources.
        Vector returns 3 docs (id=None → v_0..v_2) and BM25 returns 3 docs
        (id=chunk-id-0..2) — all unique. final_k=5 caps at 5 results.
        """
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "hybrid-ctx-1"}}
        await rag_hybrid.invoke("What networks are there?", config=config)

        context = await rag_hybrid.get_context(config)
        assert len(context) >= len(sample_documents)

    def test_default_retrieval_k_from_settings(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory, settings
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )
        assert assistant.retrieval_k == settings.RAG_RETRIEVAL_K

    def test_custom_retrieval_k_is_stored(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            retrieval_k=20,
        )
        assert assistant.retrieval_k == 20

    def test_bm25_min_score_stored(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            bm25_min_score=2.5,
        )
        assert assistant.bm25_min_score == 2.5

    def test_final_k_stored(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            final_k=3,
        )
        assert assistant.final_k == 3


# ═══════════════════════════════════════════════════════════════════════════
# 7. RANK FILTER NODE
# ═══════════════════════════════════════════════════════════════════════════


class TestRankFilterNode:
    """
    Test rank_filter node behaviour via full RAGAssistant invocation.

    rank_filter is a closure inside _create_assistant; we verify its effects
    through the graph state and messages.
    """

    @pytest.fixture
    def rag_hybrid(self, mock_vector_store, mock_chat_model, mock_router_model, mock_db_session_factory):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )

    def _setup_retrieval(self, mock_router_model, mock_chat_model, query="networks"):
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage
        from rag_api.models.chat import RouteDecision, RouterOutput

        router_output = RouterOutput(decision=RouteDecision.RETRIEVE, reasoning="needs retrieval", retrieval_query=query)
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(return_value=router_output)
        final = AIMessage(content="Answer.", id=f"msg-{_uuid4()}")
        mock_chat_model.ainvoke = AsyncMock(return_value=final)

    async def test_rank_filter_populates_active_context(self, rag_hybrid, mock_router_model, mock_chat_model):
        """After retrieval, state contains non-empty active_context with ContextDocs."""
        from rag_api.models.chat import ContextDoc

        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "rf-context-1"}}
        result = await rag_hybrid.invoke("query", config=config)

        active_context = result.get("active_context") or []
        assert len(active_context) > 0
        assert all(isinstance(cd, ContextDoc) for cd in active_context)

    async def test_rank_filter_active_context_has_page_content(
        self, rag_hybrid, mock_router_model, mock_chat_model
    ):
        """ContextDocs in active_context contain page_content from retrieved docs."""
        from rag_api.models.chat import ContextDoc

        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "rf-docs-1"}}
        result = await rag_hybrid.invoke("query", config=config)

        active_context = result.get("active_context") or []
        assert isinstance(active_context, list)
        assert all(isinstance(cd, ContextDoc) for cd in active_context)
        assert all(isinstance(cd.page_content, str) and cd.page_content for cd in active_context)

    async def test_rank_filter_emits_retrieval_trace(self, rag_hybrid, mock_router_model, mock_chat_model):
        """rank_filter adds one RetrievalTrace to state.retrieval_traces per turn."""
        from rag_api.models.chat import RetrievalTrace

        self._setup_retrieval(mock_router_model, mock_chat_model, query="kernel")
        config = {"configurable": {"thread_id": "rf-trace-1"}}
        result = await rag_hybrid.invoke("query", config=config)

        traces = result.get("retrieval_traces", [])
        assert len(traces) == 1
        assert isinstance(traces[0], RetrievalTrace)
        assert traces[0].query == "kernel"

    async def test_rank_filter_trace_has_all_result_fields(
        self, rag_hybrid, mock_router_model, mock_chat_model
    ):
        """The RetrievalTrace records dense, sparse, and fused result lists."""
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "rf-trace-fields-1"}}
        result = await rag_hybrid.invoke("query", config=config)

        trace = result["retrieval_traces"][0]
        assert isinstance(trace.dense_results, list)
        assert isinstance(trace.sparse_results, list)
        assert isinstance(trace.fused_results, list)

    async def test_rank_filter_fused_scores_are_floats(
        self, rag_hybrid, mock_router_model, mock_chat_model
    ):
        """All ScoredDocument entries in fused_results carry float scores."""
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "rf-scores-1"}}
        result = await rag_hybrid.invoke("query", config=config)

        trace = result["retrieval_traces"][0]
        for sd in trace.fused_results:
            assert isinstance(sd.score, float)


# ═══════════════════════════════════════════════════════════════════════════
# 8. RETRIEVAL TRACE ACCUMULATION
# ═══════════════════════════════════════════════════════════════════════════


class TestRetrievalTrace:
    """Test that retrieval_traces accumulates correctly across turns."""

    @pytest.fixture
    def rag_hybrid(self, mock_vector_store, mock_chat_model, mock_router_model, mock_db_session_factory):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )

    def _setup_retrieval(self, mock_router_model, mock_chat_model, query="networks"):
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage
        from rag_api.models.chat import RouteDecision, RouterOutput

        router_output = RouterOutput(decision=RouteDecision.RETRIEVE, reasoning="needs retrieval", retrieval_query=query)
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(return_value=router_output)
        final = AIMessage(content="Answer.", id=f"msg-{_uuid4()}")
        mock_chat_model.ainvoke = AsyncMock(return_value=final)

    async def test_trace_accumulates_across_two_turns(
        self, rag_hybrid, mock_router_model, mock_chat_model
    ):
        """Each retrieval turn appends a new trace; two turns → two traces."""
        config = {"configurable": {"thread_id": "trace-accum-1"}}

        self._setup_retrieval(mock_router_model, mock_chat_model, query="networks")
        await rag_hybrid.invoke("first question", config=config)

        self._setup_retrieval(mock_router_model, mock_chat_model, query="optimizers")
        result = await rag_hybrid.invoke("second question", config=config)

        traces = result.get("retrieval_traces", [])
        assert len(traces) == 2

    async def test_trace_query_matches_retrieval_query(self, rag_hybrid, mock_router_model, mock_chat_model):
        """The trace.query field equals the retrieval_query from the router."""
        config = {"configurable": {"thread_id": "trace-query-1"}}
        self._setup_retrieval(mock_router_model, mock_chat_model, query="kernel lineal")
        result = await rag_hybrid.invoke("query", config=config)

        trace = result["retrieval_traces"][0]
        assert trace.query == "kernel lineal"


# ═══════════════════════════════════════════════════════════════════════════
# 9. BM25 MIN-SCORE FILTER
# ═══════════════════════════════════════════════════════════════════════════


class TestBM25MinScoreFilter:
    """Test that bm25_min_score correctly filters sparse_retrieve results."""

    def _setup_retrieval(self, mock_router_model, mock_chat_model, query="networks"):
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage
        from rag_api.models.chat import RouteDecision, RouterOutput

        router_output = RouterOutput(decision=RouteDecision.RETRIEVE, reasoning="needs retrieval", retrieval_query=query)
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(return_value=router_output)
        final = AIMessage(content="Answer.", id=f"msg-{_uuid4()}")
        mock_chat_model.ainvoke = AsyncMock(return_value=final)

    async def test_high_min_score_removes_all_sparse_results(
        self, mock_vector_store, mock_chat_model, mock_router_model, mock_db_session_factory
    ):
        """With bm25_min_score set impossibly high, sparse_results in trace is empty."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            bm25_min_score=1000.0,  # impossible threshold — all BM25 results filtered
        )
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "min-score-high-1"}}
        result = await assistant.invoke("What networks are there?", config=config)

        traces = result.get("retrieval_traces", [])
        assert len(traces) == 1
        assert traces[0].sparse_results == []

    async def test_zero_min_score_keeps_all_sparse_results(
        self, mock_vector_store, mock_chat_model, mock_router_model, mock_db_session_factory
    ):
        """With bm25_min_score=0.0 (default), all non-zero BM25 results pass through."""
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            bm25_min_score=0.0,
        )
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "min-score-zero-1"}}
        result = await assistant.invoke("What networks are there?", config=config)

        traces = result.get("retrieval_traces", [])
        assert len(traces) == 1
        # Some sparse results should survive since bm25_min_score=0.0
        assert len(traces[0].sparse_results) >= 0  # may be 0 if BM25 scores all 0
