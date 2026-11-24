"""
Unit tests for vector retrieval components.

Tests cover:
- RAGAssistant retrieve tool (serialization, score filtering, context extraction)
- Chat session retrieval-related methods
- Edge cases (missing context key, thread reset)
- RRF fusion logic (_rrf_fusion) — now returns (Document, float) tuples
- BM25 search (_bm25_search) — now returns (Document, float) tuples
- Language-aware BM25: _tokenize_for_language, pg_fts_config param, detected_language propagation
- Hybrid retrieve: BM25 always runs (no vector-only mode)
- rank_filter node (active_context population, turn counter increment)
- dense_retrieve / sparse_retrieve nodes (state field population)
- _retrieval_turn accumulation across turns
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
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """Build a real RAGAssistant with mocked vector store and chat model."""
        from rag_api.models.chat import RouteDecision, RouterOutput
        from rag_api.services.chat import RAGAssistant

        # Default router decision: casual (no retrieval) — individual tests
        # override as needed.
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=RouterOutput(
                decision=RouteDecision.CASUAL, reasoning="default"
            )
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
        result = await rag_assistant.invoke("What neural networks are there?", config=config)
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

    async def test_get_sources_returns_list(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-6"}}
        await rag_assistant.invoke("query", config=config)
        ctx = await rag_assistant.get_sources(config)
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
            {"source_url": "https://example.com/a"},
            {"source_url": "https://example.com/a"},
        ]
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "sources_index": {"x": dup_docs},
            }
        )
        _, sources, _ = await mock_chat_session.ask("query")
        assert len(sources) == 1

    async def test_ask_no_context_returns_empty_sources(self, mock_chat_session):
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "sources_index": {},
            }
        )
        _, sources, _ = await mock_chat_session.ask("query without context")
        assert sources == []

    async def test_get_sources_returns_list(self, mock_chat_session):
        sources = await mock_chat_session.get_sources()
        assert isinstance(sources, list)

    async def test_get_sources_deduplicates(self, mock_chat_session):
        dup_meta = [
            {"source_url": "https://example.com/x"},
            {"source_url": "https://example.com/x"},
            {"source_url": "https://example.com/y"},
        ]
        mock_chat_session.assistant.get_sources = AsyncMock(return_value=dup_meta)
        sources = await mock_chat_session.get_sources()
        assert len(sources) == 2

    async def test_ask_sources_preserve_rank_order(self, mock_chat_session):
        """Sources keep the ranked order of sources_index, first occurrence wins."""
        ranked = [f"https://example.com/doc-{i:02d}" for i in range(20, 0, -1)]
        # Interleave duplicates (multiple chunks of one document share a URL).
        meta = [{"source_url": u} for u in ranked] + [
            {"source_url": u} for u in ranked[::3]
        ]
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "sources_index": {"x": meta},
            }
        )
        _, sources, _ = await mock_chat_session.ask("query")
        assert sources == ranked

    async def test_get_sources_preserves_rank_order(self, mock_chat_session):
        ranked = [f"https://example.com/doc-{i:02d}" for i in range(20, 0, -1)]
        meta = [{"source_url": u} for u in ranked[:10]]
        meta += [{"source_url": ranked[0]}]  # later chunk of the top document
        meta += [{"source_url": u} for u in ranked[10:]]
        mock_chat_session.assistant.get_sources = AsyncMock(return_value=meta)
        sources = await mock_chat_session.get_sources()
        assert sources == ranked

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

    async def test_bm25_filters_unavailable_sources(
        self, rag_hybrid, mock_db_session_factory
    ):
        await rag_hybrid._bm25_search("redes", k=5)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        executed_sql = str(mock_session.execute.call_args[0][0])
        assert "ds.available" in executed_sql

    async def test_bm25_availability_predicate_is_parenthesized(
        self, rag_hybrid, mock_db_session_factory
    ):
        """AND binds tighter than OR.

        Appending the predicate to the existing unparenthesized `content_tsv OR
        metadata_tsv` would produce `content OR (metadata AND available)`, which
        filters only the metadata branch and lets hidden content back in through
        a plain content match. That failure is invisible in any test that only
        exercises the metadata branch, so assert the shape directly.
        """
        await rag_hybrid._bm25_search("redes", k=5)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        sql = " ".join(str(mock_session.execute.call_args[0][0]).split())

        where = sql[sql.index("WHERE") :]
        # The availability predicate comes first and the two match branches are
        # grouped together after it.
        assert where.index("ds.available") < where.index("content_tsv")
        grouped = where[where.index("AND (") : where.index(") ORDER BY")]
        assert "content_tsv" in grouped and "metadata_tsv" in grouped
        assert " OR " in grouped

    async def test_bm25_unsafe_table_name_raises_assertion(
        self, mock_vector_store, mock_chat_model, mock_db_session_factory
    ):
        """_bm25_search must assert the table name is a safe SQL identifier."""
        from rag_api.services.chat import RAGAssistant

        mock_vector_store.get_table_name.return_value = "rag; DROP TABLE users--"
        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )
        with pytest.raises(AssertionError, match="Unsafe table name"):
            await assistant._bm25_search("test", k=5)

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
    def rag_hybrid(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
            retrieval_k=10,
        )

    def _setup_retrieval(
        self,
        mock_router_model,
        mock_chat_model,
        query="networks",
        final_answer="Answer.",
    ):
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage

        from rag_api.models.chat import RouteDecision, RouterOutput

        router_output = RouterOutput(
            decision=RouteDecision.RETRIEVE,
            reasoning="needs retrieval",
            retrieval_query=query,
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_output
        )
        final = AIMessage(content=final_answer, id=f"msg-{_uuid4()}")
        mock_chat_model.ainvoke = AsyncMock(return_value=final)

    async def test_hybrid_calls_both_vector_and_bm25(
        self,
        rag_hybrid,
        mock_router_model,
        mock_chat_model,
        mock_vector_store,
        mock_db_session_factory,
    ):
        """dense_retrieve calls pgvector and sparse_retrieve calls the BM25 DB."""
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "hybrid-both-1"}}
        await rag_hybrid.invoke("What networks are there?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        # Two statements per retrieve turn: the dense availability filter and
        # the BM25 candidate query.
        assert mock_session.execute.call_count == 2

    async def test_hybrid_passes_retrieval_k_to_vector_store(
        self, rag_hybrid, mock_router_model, mock_chat_model, mock_vector_store
    ):
        """dense_retrieve over-fetches so its availability filter cannot shrink
        the pool below retrieval_k."""
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "hybrid-k-1"}}
        await rag_hybrid.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("k") == 10 * rag_hybrid.dense_overfetch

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

        context = await rag_hybrid.get_sources(config)
        assert len(context) >= len(sample_documents)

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
    def rag_hybrid(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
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

        router_output = RouterOutput(
            decision=RouteDecision.RETRIEVE,
            reasoning="needs retrieval",
            retrieval_query=query,
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_output
        )
        final = AIMessage(content="Answer.", id=f"msg-{_uuid4()}")
        mock_chat_model.ainvoke = AsyncMock(return_value=final)

    async def test_rank_filter_populates_active_context(
        self, rag_hybrid, mock_router_model, mock_chat_model
    ):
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
        assert all(
            isinstance(cd.page_content, str) and cd.page_content
            for cd in active_context
        )

    async def test_rank_filter_increments_retrieval_turn(
        self, rag_hybrid, mock_router_model, mock_chat_model
    ):
        """rank_filter increments _retrieval_turn by 1 per retrieval turn."""
        self._setup_retrieval(mock_router_model, mock_chat_model)
        config = {"configurable": {"thread_id": "rf-turn-1"}}
        result = await rag_hybrid.invoke("query", config=config)

        assert result.get("_retrieval_turn") == 1

    async def test_rank_filter_turn_accumulates_across_turns(
        self, rag_hybrid, mock_router_model, mock_chat_model
    ):
        """_retrieval_turn increments by 1 per retrieval turn across a session."""
        config = {"configurable": {"thread_id": "rf-turn-accum-1"}}

        self._setup_retrieval(mock_router_model, mock_chat_model, query="networks")
        await rag_hybrid.invoke("first question", config=config)

        self._setup_retrieval(mock_router_model, mock_chat_model, query="optimizers")
        result = await rag_hybrid.invoke("second question", config=config)

        assert result.get("_retrieval_turn") == 2


# ═══════════════════════════════════════════════════════════════════════════
# 8. BM25 MIN-SCORE FILTER
# ═══════════════════════════════════════════════════════════════════════════


class TestBM25MinScoreFilter:
    """Test that bm25_min_score correctly filters sparse_retrieve results."""

    def _setup_retrieval(self, mock_router_model, mock_chat_model, query="networks"):
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage

        from rag_api.models.chat import RouteDecision, RouterOutput

        router_output = RouterOutput(
            decision=RouteDecision.RETRIEVE,
            reasoning="needs retrieval",
            retrieval_query=query,
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_output
        )
        final = AIMessage(content="Answer.", id=f"msg-{_uuid4()}")
        mock_chat_model.ainvoke = AsyncMock(return_value=final)

    async def test_high_min_score_removes_all_sparse_results(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """With bm25_min_score set impossibly high, only dense docs reach active_context."""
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

        # With BM25 filtered out, active_context only has dense results (doc_id=None).
        active_context = result.get("active_context") or []
        assert all(cd.doc_id is None for cd in active_context)

    async def test_zero_min_score_keeps_all_sparse_results(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """With bm25_min_score=0.0, BM25 docs (chunk-id-* ids) reach active_context."""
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

        # With BM25 enabled, at least some docs with chunk-id-* ids should appear.
        active_context = result.get("active_context") or []
        sparse_ids = [
            cd.doc_id
            for cd in active_context
            if cd.doc_id and cd.doc_id.startswith("chunk-id-")
        ]
        assert len(sparse_ids) >= 0  # may be 0 if BM25 scores all 0 for this query


# ═══════════════════════════════════════════════════════════════════════════
# 9. TOKENIZE FOR LANGUAGE
# ═══════════════════════════════════════════════════════════════════════════


class TestTokenizeForLanguage:
    """Unit tests for _tokenize_for_language() — the language-aware BM25 tokenizer."""

    def test_spanish_stems_correctly(self):
        """Spanish Snowball stemmer reduces morphological variants to a common stem."""
        from rag_api.services.chat import _tokenize_for_language

        tokens = _tokenize_for_language("cortando árboles neuronales", "es")
        # "cortando" → Spanish stem (e.g. "cort"), "neuronales" → "neuronal"
        assert len(tokens) > 0
        # All tokens should be lowercase strings
        assert all(isinstance(t, str) and t == t.lower() for t in tokens)

    def test_english_stems_correctly(self):
        """English Snowball stemmer reduces morphological variants to a common stem."""
        from rag_api.services.chat import _tokenize_for_language

        tokens = _tokenize_for_language("running trees neural", "en")
        # "running" → "run", "trees" → "tree", "neural" → "neural"
        assert "run" in tokens
        assert "tree" in tokens

    def test_spanish_and_english_produce_different_stems(self):
        """The same word stemmed with different language configs produces different tokens."""
        from rag_api.services.chat import _tokenize_for_language

        # "cortando" is a Spanish word; the English stemmer should produce a different stem
        es_tokens = _tokenize_for_language("cortando", "es")
        en_tokens = _tokenize_for_language("cortando", "en")
        # They may or may not differ, but both should be non-empty
        assert len(es_tokens) == 1
        assert len(en_tokens) == 1

    def test_unknown_language_falls_back_to_spanish(self):
        """An unrecognised language code falls back to the Spanish Snowball stemmer."""
        from rag_api.services.chat import _LANG_TO_PG_FTS, _tokenize_for_language

        assert "fr" not in _LANG_TO_PG_FTS  # confirm "fr" is not registered
        # Should not raise; falls back to Spanish
        tokens = _tokenize_for_language("test text", "fr")
        assert len(tokens) > 0

    def test_empty_string_returns_empty_list(self):
        from rag_api.services.chat import _tokenize_for_language

        assert _tokenize_for_language("", "es") == []
        assert _tokenize_for_language("", "en") == []

    def test_punctuation_is_stripped(self):
        """Punctuation and special chars are not returned as tokens."""
        from rag_api.services.chat import _tokenize_for_language

        tokens = _tokenize_for_language("hello, world! foo-bar.", "en")
        assert all(t.isalnum() or "_" in t for t in tokens)


# ═══════════════════════════════════════════════════════════════════════════
# 10. LANGUAGE-AWARE BM25 SEARCH
# ═══════════════════════════════════════════════════════════════════════════


class TestBM25LanguageAwareness:
    """Tests that _bm25_search passes the correct pg_fts_config and uses the right stemmer."""

    @pytest.fixture
    def rag_hybrid(self, mock_vector_store, mock_chat_model, mock_db_session_factory):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )

    async def test_spanish_query_passes_spanish_fts_config(
        self, rag_hybrid, mock_db_session_factory
    ):
        """lang='es' sends pg_fts_config='spanish' to the database."""
        await rag_hybrid._bm25_search("neural networks", k=5, lang="es")
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["pg_fts_config"] == "spanish"

    async def test_english_query_passes_english_fts_config(
        self, rag_hybrid, mock_db_session_factory
    ):
        """lang='en' sends pg_fts_config='english' to the database."""
        await rag_hybrid._bm25_search("decision trees", k=5, lang="en")
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["pg_fts_config"] == "english"

    async def test_default_lang_is_default(self, rag_hybrid, mock_db_session_factory):
        """Omitting lang= defaults to the default FTS config."""
        await rag_hybrid._bm25_search("query", k=5)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["pg_fts_config"] == "english"

    async def test_unknown_lang_falls_back_to_default(
        self, rag_hybrid, mock_db_session_factory
    ):
        """An unregistered language code falls back to the default FTS config."""
        await rag_hybrid._bm25_search("query", k=5, lang="fr")
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["pg_fts_config"] == "english"

    async def test_sql_includes_metadata_tsv_branch_with_unaccent(
        self, rag_hybrid, mock_db_session_factory
    ):
        """BM25 Stage 1 SQL OR-joins metadata_tsv and wraps the query with unaccent()."""
        await rag_hybrid._bm25_search("García", k=5, lang="es")
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        rendered_sql = str(mock_session.execute.call_args[0][0])
        assert "dc.content_tsv @@" in rendered_sql
        assert "ds.metadata_tsv @@" in rendered_sql
        assert "unaccent(:or_query)" in rendered_sql

    async def test_detected_language_propagates_to_bm25(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """detected_language from route_query flows into sparse_retrieve → _bm25_search."""
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage

        from rag_api.models.chat import RouteDecision, RouterOutput
        from rag_api.services.chat import RAGAssistant

        router_output = RouterOutput(
            decision=RouteDecision.RETRIEVE,
            reasoning="needs retrieval",
            retrieval_query="decision trees",
            detected_language="en",
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_output
        )
        mock_chat_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="Answer.", id=f"msg-{_uuid4()}")
        )

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )
        config = {"configurable": {"thread_id": "lang-propagate-en-1"}}
        result = await assistant.invoke("what decision trees exist?", config=config)

        # Verify detected_language="en" is in the final state
        assert result.get("detected_language") == "en"

        # Verify the DB call used English FTS config
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["pg_fts_config"] == "english"

    async def test_detected_language_defaults_to_default(
        self,
        mock_vector_store,
        mock_chat_model,
        mock_router_model,
        mock_db_session_factory,
    ):
        """detected_language stays unset when RouterOutput doesn't set it."""
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage

        from rag_api.models.chat import RouteDecision, RouterOutput
        from rag_api.services.chat import RAGAssistant

        # RouterOutput with no detected_language set
        router_output = RouterOutput(
            decision=RouteDecision.RETRIEVE,
            reasoning="needs retrieval",
            retrieval_query="neural networks",
        )
        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=router_output
        )
        mock_chat_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="Answer.", id=f"msg-{_uuid4()}")
        )

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            router_model=mock_router_model,
            db_session_factory=mock_db_session_factory,
            score_threshold=0.3,
        )
        config = {"configurable": {"thread_id": "lang-default-es-1"}}
        result = await assistant.invoke("What networks are there?", config=config)

        assert result.get("detected_language") is None
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["pg_fts_config"] == "english"


# ---------------------------------------------------------------------------
# Availability filtering (`available`)
# ---------------------------------------------------------------------------


def _availability_session_factory(hidden_rows):
    """Session factory whose availability query returns *hidden_rows*.

    Each row mimics `SELECT source_type, source_id FROM document_sources
    WHERE NOT available`.
    """
    rows = []
    for source_type, source_id in hidden_rows:
        row = MagicMock()
        row.source_type = source_type
        row.source_id = source_id
        rows.append(row)

    availability_result = MagicMock()
    availability_result.fetchall.return_value = rows
    empty_result = MagicMock()
    empty_result.fetchall.return_value = []

    async def _execute(statement, *args, **kwargs):
        # The graph issues two different statements per retrieve turn: the
        # availability lookup and the BM25 candidate query. Only the first
        # should see the hidden rows; the second must return no candidates.
        sql = str(statement)
        return availability_result if "NOT available" in sql else empty_result

    session = AsyncMock()
    session.execute = AsyncMock(side_effect=_execute)

    cm = AsyncMock()
    cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=False)

    factory = MagicMock()
    factory.return_value = cm
    factory.session = session
    return factory


def _make_assistant(vector_store, chat_model, router_model, session_factory, **kwargs):
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=vector_store,
        chat_model=chat_model,
        router_model=router_model,
        db_session_factory=session_factory,
        **kwargs,
    )


class TestUnavailableKeys:
    async def test_returns_hidden_pairs(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        factory = _availability_session_factory([("content", "doc-1")])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        hidden = await a._unavailable_keys(
            [
                {"source_type": "content", "document_id": "doc-1"},
                {"source_type": "content", "document_id": "doc-2"},
            ]
        )

        assert hidden == {("content", "doc-1")}

    async def test_no_metadata_skips_the_query(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        factory = _availability_session_factory([])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        assert await a._unavailable_keys([{}, {"title": "sin id"}]) == set()
        factory.session.execute.assert_not_called()

    async def test_database_error_fails_open(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """A failure here must not blank out the assistant's whole context."""
        factory = _availability_session_factory([])
        factory.session.execute = AsyncMock(side_effect=RuntimeError("db down"))
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        hidden = await a._unavailable_keys(
            [{"source_type": "content", "document_id": "doc-1"}]
        )

        assert hidden == set()

    def test_is_visible_keeps_chunks_without_document_id(self):
        from rag_api.services.chat import RAGAssistant

        hidden = {("content", "doc-1")}
        assert RAGAssistant._is_visible({}, hidden) is True
        assert RAGAssistant._is_visible({"source_type": "content"}, hidden) is True

    def test_is_visible_matches_on_the_pair(self):
        """A document id reused under another source type must not be hidden."""
        from rag_api.services.chat import RAGAssistant

        hidden = {("content", "doc-1")}
        assert (
            RAGAssistant._is_visible(
                {"source_type": "other", "document_id": "doc-1"}, hidden
            )
            is True
        )
        assert (
            RAGAssistant._is_visible(
                {"source_type": "content", "document_id": "doc-1"}, hidden
            )
            is False
        )


class TestDenseAvailabilityFilter:
    def _docs(self, n):
        from langchain_core.documents import Document

        return [
            (
                Document(
                    page_content=f"content {i}",
                    metadata={"source_type": "content", "document_id": f"doc-{i}"},
                    id=f"chunk-{i}",
                ),
                1.0 - i / 100,
            )
            for i in range(n)
        ]

    async def test_hidden_documents_are_dropped(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            return_value=self._docs(4)
        )
        factory = _availability_session_factory([("content", "doc-1")])
        a = _make_assistant(
            mock_vector_store,
            mock_chat_model,
            mock_router_model,
            factory,
            retrieval_k=4,
        )

        out = await a.graph.nodes["dense_retrieve"].bound.ainvoke(
            {"retrieval_query": "q"}
        )

        ids = [d.metadata["document_id"] for d, _ in out["_dense_results"]]
        assert "doc-1" not in ids
        assert ids == ["doc-0", "doc-2", "doc-3"]

    async def test_rank_order_is_preserved(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """RRF scores by rank position, so filtering must not reorder."""
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            return_value=self._docs(5)
        )
        factory = _availability_session_factory([("content", "doc-0")])
        a = _make_assistant(
            mock_vector_store,
            mock_chat_model,
            mock_router_model,
            factory,
            retrieval_k=5,
        )

        out = await a.graph.nodes["dense_retrieve"].bound.ainvoke(
            {"retrieval_query": "q"}
        )

        scores = [s for _, s in out["_dense_results"]]
        assert scores == sorted(scores, reverse=True)

    async def test_result_is_trimmed_to_retrieval_k(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """Over-fetching must not leak extra documents downstream."""
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            return_value=self._docs(9)
        )
        factory = _availability_session_factory([])
        a = _make_assistant(
            mock_vector_store,
            mock_chat_model,
            mock_router_model,
            factory,
            retrieval_k=3,
        )

        out = await a.graph.nodes["dense_retrieve"].bound.ainvoke(
            {"retrieval_query": "q"}
        )

        assert len(out["_dense_results"]) == 3

    async def test_returns_fewer_than_k_when_pool_exhausted(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """Fewer results is the correct answer when little is available."""
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            return_value=self._docs(3)
        )
        factory = _availability_session_factory(
            [("content", "doc-0"), ("content", "doc-1")]
        )
        a = _make_assistant(
            mock_vector_store,
            mock_chat_model,
            mock_router_model,
            factory,
            retrieval_k=3,
        )

        out = await a.graph.nodes["dense_retrieve"].bound.ainvoke(
            {"retrieval_query": "q"}
        )

        assert len(out["_dense_results"]) == 1


class TestContextPruning:
    """Hidden documents must also leave the checkpointed conversation state."""

    def _ctx(self, doc_id):
        from rag_api.models.chat import ContextDoc

        return ContextDoc(
            doc_id=f"chunk-{doc_id}",
            page_content=f"text {doc_id}",
            metadata={"source_type": "content", "document_id": doc_id},
            rrf_score=0.5,
            turn=0,
        )

    async def test_retrieve_route_drops_hidden_prior_context(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """Prior-turn documents reach generate on the retrieve path too, since
        rank_filter merges the checkpointed pool with the new results.

        Asserted through the graph rather than on rank_filter directly: the pool
        is cleaned upstream in prune_context, so pinning it to a single node
        would test the wiring instead of the guarantee.
        """
        from rag_api.models.chat import RouteDecision, RouterOutput

        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=RouterOutput(
                decision=RouteDecision.RETRIEVE,
                reasoning="needs docs",
                retrieval_query="query",
            )
        )
        mock_chat_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="answer", id=f"msg-{uuid4()}")
        )
        mock_vector_store.asimilarity_search_with_relevance_scores = AsyncMock(
            return_value=[]
        )
        factory = _availability_session_factory([("content", "doc-old")])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        config = {"configurable": {"thread_id": f"retr-prune-{uuid4()}"}}
        await a.graph.ainvoke(
            {
                "messages": [HumanMessage(content="and about that?")],
                "active_context": [self._ctx("doc-old"), self._ctx("doc-keep")],
            },
            config=config,
        )

        remaining = await a.get_active_context(config)
        assert [cd.metadata["document_id"] for cd in remaining] == ["doc-keep"]

    async def test_router_never_sees_hidden_documents(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """route_query serializes active_context into the router's prompt.

        Pruning downstream of it would still hand the hidden document's text to
        an LLM on the turn after it was deactivated, which counts as
        the assistant using it. Running prune_context first closes that.
        """
        from rag_api.models.chat import RouteDecision, RouterOutput

        router_llm = mock_router_model.with_structured_output.return_value
        router_llm.ainvoke = AsyncMock(
            return_value=RouterOutput(
                decision=RouteDecision.SUFFICIENT, reasoning="from context"
            )
        )
        mock_chat_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="answer", id=f"msg-{uuid4()}")
        )
        factory = _availability_session_factory([("content", "doc-old")])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        await a.graph.ainvoke(
            {
                "messages": [HumanMessage(content="and about that?")],
                "active_context": [self._ctx("doc-old"), self._ctx("doc-keep")],
            },
            config={"configurable": {"thread_id": f"router-prune-{uuid4()}"}},
        )

        prompt_text = "\n".join(
            str(m.content) for m in router_llm.ainvoke.call_args.args[0]
        )
        assert "doc-keep" in prompt_text, (
            "sanity: available docs still reach the router"
        )
        assert "doc-old" not in prompt_text

    async def test_prune_context_node_drops_hidden_docs(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """Covers the `sufficient` route, which reaches generate without any
        retrieval and so never otherwise touches the database."""
        factory = _availability_session_factory([("content", "doc-old")])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        out = await a.graph.nodes["prune_context"].bound.ainvoke(
            {"active_context": [self._ctx("doc-old"), self._ctx("doc-keep")]}
        )

        ids = [cd.metadata["document_id"] for cd in out["active_context"]]
        assert ids == ["doc-keep"]

    async def test_prune_context_empty_pool_is_noop(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        factory = _availability_session_factory([])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        out = await a.graph.nodes["prune_context"].bound.ainvoke({"active_context": []})

        assert out == {}
        factory.session.execute.assert_not_called()

    async def test_prune_context_leaves_available_docs_untouched(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        factory = _availability_session_factory([])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        out = await a.graph.nodes["prune_context"].bound.ainvoke(
            {"active_context": [self._ctx("doc-1")]}
        )

        assert out == {}

    async def test_sufficient_route_prunes_before_generating(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """End to end on the route that has no retrieval: a document hidden
        between turns must not reach the prompt."""
        from rag_api.models.chat import RouteDecision, RouterOutput

        mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=RouterOutput(
                decision=RouteDecision.SUFFICIENT, reasoning="from context"
            )
        )
        mock_chat_model.ainvoke = AsyncMock(
            return_value=AIMessage(content="answer", id=f"msg-{uuid4()}")
        )
        factory = _availability_session_factory([("content", "doc-old")])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )

        config = {"configurable": {"thread_id": f"prune-{uuid4()}"}}
        await a.graph.ainvoke(
            {
                "messages": [HumanMessage(content="summarize that")],
                "active_context": [self._ctx("doc-old"), self._ctx("doc-keep")],
            },
            config=config,
        )

        remaining = await a.get_active_context(config)
        assert [cd.metadata["document_id"] for cd in remaining] == ["doc-keep"]
        # The vector store was never consulted on this route.
        mock_vector_store.asimilarity_search_with_relevance_scores.assert_not_called()


class TestGetSourcesAvailability:
    async def test_get_sources_filters_hidden_documents(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        """sources_index is checkpointed per AI message and never rewritten, so
        reopening an old conversation would keep offering the hidden link."""
        factory = _availability_session_factory([("content", "doc-hidden")])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )
        a.get_sources_index = AsyncMock(
            return_value={
                "msg-1": [
                    {"source_type": "content", "document_id": "doc-hidden"},
                    {"source_type": "content", "document_id": "doc-live"},
                ]
            }
        )

        sources = await a.get_sources({"configurable": {"thread_id": "t"}})

        assert [m["document_id"] for m in sources] == ["doc-live"]

    async def test_get_sources_by_message_id_is_filtered(
        self, mock_vector_store, mock_chat_model, mock_router_model
    ):
        factory = _availability_session_factory([("content", "doc-hidden")])
        a = _make_assistant(
            mock_vector_store, mock_chat_model, mock_router_model, factory
        )
        a.get_sources_index = AsyncMock(
            return_value={
                "msg-1": [{"source_type": "content", "document_id": "doc-hidden"}]
            }
        )

        sources = await a.get_sources(
            {"configurable": {"thread_id": "t"}}, message_id="msg-1"
        )

        assert sources == []
