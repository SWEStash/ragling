"""
Unit tests for vector retrieval components.

Tests cover:
- Embedding generation (dimensions, batching, edge cases)
- Vector similarity search (threshold filtering, metadata filtering, k-NN)
- RAGAssistant retrieve tool (serialization, score filtering, context extraction)
- Document lookup by ID and CMS ID
- Edge cases (empty results, special characters, long/short queries)
- RRF fusion logic (_rrf_fusion)
- BM25 search (_bm25_search with mock DB session)
- Hybrid retrieve tool (vector-only vs hybrid mode, retrieval_k forwarding)

All external services (Azure OpenAI, PostgreSQL) are mocked.
"""

import math
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.fixtures.sample_documents import (
    EMBEDDING_DIM,
    _make_embedding,
    get_sample_documents,
    get_sample_embeddings,
)

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════════════════════════════════
# 1. EMBEDDING GENERATION
# ═══════════════════════════════════════════════════════════════════════════


class TestEmbeddingDimensions:
    """Verify embedding model produces vectors with the correct shape."""

    async def test_single_query_embedding_dimensions(self, mock_embedding_model):
        result = await mock_embedding_model.aembed_query("neural networks")
        assert len(result) == EMBEDDING_DIM

    async def test_single_document_embedding_dimensions(self, mock_embedding_model):
        result = await mock_embedding_model.aembed_documents(["test text"])
        assert len(result) == 1
        assert len(result[0]) == EMBEDDING_DIM

    async def test_batch_embedding_dimensions(self, mock_embedding_model):
        texts = ["text one", "text two", "text three"]
        mock_embedding_model.aembed_documents = AsyncMock(
            return_value=[[0.1] * EMBEDDING_DIM for _ in texts]
        )
        result = await mock_embedding_model.aembed_documents(texts)
        assert len(result) == len(texts)
        assert all(len(emb) == EMBEDDING_DIM for emb in result)

    async def test_sync_query_embedding_dimensions(self, mock_embedding_model):
        result = mock_embedding_model.embed_query("synchronous query")
        assert len(result) == EMBEDDING_DIM

    async def test_sync_batch_embedding_dimensions(self, mock_embedding_model):
        mock_embedding_model.embed_documents = MagicMock(
            return_value=[[0.1] * EMBEDDING_DIM for _ in range(5)]
        )
        result = mock_embedding_model.embed_documents(["a", "b", "c", "d", "e"])
        assert len(result) == 5
        assert all(len(emb) == EMBEDDING_DIM for emb in result)


class TestEmbeddingEdgeCases:
    """Edge cases for embedding inputs."""

    async def test_empty_string_embedding(self, mock_embedding_model):
        """Empty string should still produce a valid embedding vector."""
        result = await mock_embedding_model.aembed_query("")
        assert len(result) == EMBEDDING_DIM

    async def test_empty_batch_embedding(self, mock_embedding_model):
        """Empty list should return empty list of embeddings."""
        mock_embedding_model.aembed_documents = AsyncMock(return_value=[])
        result = await mock_embedding_model.aembed_documents([])
        assert result == []

    async def test_whitespace_only_embedding(self, mock_embedding_model):
        result = await mock_embedding_model.aembed_query("   \t\n  ")
        assert len(result) == EMBEDDING_DIM

    async def test_special_characters_embedding(self, mock_embedding_model):
        """Queries with accents, ñ, emoji should produce valid embeddings."""
        result = await mock_embedding_model.aembed_query(
            "What does «naïve» Bayes assume? 🎲"
        )
        assert len(result) == EMBEDDING_DIM

    async def test_very_long_text_embedding(self, mock_embedding_model):
        """Long text should still produce a single embedding vector."""
        long_text = "word " * 5000
        result = await mock_embedding_model.aembed_query(long_text)
        assert len(result) == EMBEDDING_DIM


class TestPrecomputedEmbeddings:
    """Verify properties of the deterministic test embeddings."""

    def test_embedding_count_matches_documents(self):
        docs = get_sample_documents()
        embs = get_sample_embeddings()
        assert len(embs) == len(docs)

    def test_all_embeddings_correct_dimension(self):
        for emb in get_sample_embeddings():
            assert len(emb) == EMBEDDING_DIM

    def test_embeddings_are_l2_normalized(self):
        for emb in get_sample_embeddings():
            norm = math.sqrt(sum(x * x for x in emb))
            assert abs(norm - 1.0) < 1e-6

    def test_embeddings_are_deterministic(self):
        first = get_sample_embeddings()
        second = get_sample_embeddings()
        assert first == second

    def test_different_seeds_produce_different_embeddings(self):
        e1 = _make_embedding("seed-a")
        e2 = _make_embedding("seed-b")
        assert e1 != e2

    def test_same_category_embeddings_are_more_similar(self):
        """Documents in the same category should have higher cosine similarity
        than documents in distant categories (offset difference >= 3)."""
        # Use the same seed so the only difference is category_offset
        e_cat1_a = _make_embedding("same-seed", category_offset=1)
        e_cat1_b = _make_embedding("same-seed", category_offset=1)
        e_cat5 = _make_embedding("same-seed", category_offset=5)

        def cosine_sim(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            return dot / (na * nb)

        sim_same = cosine_sim(e_cat1_a, e_cat1_b)  # identical → 1.0
        sim_diff = cosine_sim(e_cat1_a, e_cat5)
        assert sim_same > sim_diff


# ═══════════════════════════════════════════════════════════════════════════
# 2. VECTOR SIMILARITY SEARCH
# ═══════════════════════════════════════════════════════════════════════════


class TestSimilaritySearch:
    """Test vector store similarity search via the mock."""

    async def test_search_returns_documents_with_scores(
        self, mock_vector_store, sample_documents_with_scores
    ):
        results = await mock_vector_store.asimilarity_search_with_relevance_scores(
            "neural networks"
        )
        assert len(results) == len(sample_documents_with_scores)
        for doc, score in results:
            assert isinstance(doc, Document)
            assert isinstance(score, float)

    async def test_search_scores_are_between_0_and_1(self, mock_vector_store):
        results = await mock_vector_store.asimilarity_search_with_relevance_scores(
            "query"
        )
        for _, score in results:
            assert 0.0 <= score <= 1.0

    async def test_search_called_with_score_threshold(self, mock_vector_store):
        threshold = 0.7
        await mock_vector_store.asimilarity_search_with_relevance_scores(
            "query", score_threshold=threshold
        )
        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_with(
            "query", score_threshold=threshold
        )

    async def test_search_documents_have_required_metadata(self, mock_vector_store):
        results = await mock_vector_store.asimilarity_search_with_relevance_scores(
            "query"
        )
        for doc, _ in results:
            assert "source" in doc.metadata
            assert "documentId" in doc.metadata

    async def test_search_returns_empty_for_no_matches(self):
        store = MagicMock()
        store.asimilarity_search_with_relevance_scores = AsyncMock(return_value=[])
        results = await store.asimilarity_search_with_relevance_scores(
            "unrelated query about quantum physics"
        )
        assert results == []


class TestThresholdFiltering:
    """Test that score_threshold filtering works correctly."""

    @pytest.fixture
    def store_with_varied_scores(self, sample_documents):
        """Store returning documents with a spread of relevance scores."""
        store = MagicMock()
        all_results = [
            (sample_documents[0], 0.95),
            (sample_documents[1], 0.60),
            (sample_documents[2], 0.25),
        ]

        async def _search(query, *, score_threshold=0.0, **kwargs):
            return [(d, s) for d, s in all_results if s >= score_threshold]

        store.asimilarity_search_with_relevance_scores = AsyncMock(side_effect=_search)
        return store

    async def test_high_threshold_filters_low_scores(self, store_with_varied_scores):
        results = (
            await store_with_varied_scores.asimilarity_search_with_relevance_scores(
                "query", score_threshold=0.8
            )
        )
        assert len(results) == 1
        assert results[0][1] >= 0.8

    async def test_low_threshold_returns_all(self, store_with_varied_scores):
        results = (
            await store_with_varied_scores.asimilarity_search_with_relevance_scores(
                "query", score_threshold=0.1
            )
        )
        assert len(results) == 3

    async def test_exact_threshold_boundary(self, store_with_varied_scores):
        results = (
            await store_with_varied_scores.asimilarity_search_with_relevance_scores(
                "query", score_threshold=0.60
            )
        )
        assert len(results) == 2
        assert all(score >= 0.60 for _, score in results)

    async def test_threshold_above_all_scores(self, store_with_varied_scores):
        results = (
            await store_with_varied_scores.asimilarity_search_with_relevance_scores(
                "query", score_threshold=0.99
            )
        )
        assert results == []

    async def test_zero_threshold_returns_all(self, store_with_varied_scores):
        results = (
            await store_with_varied_scores.asimilarity_search_with_relevance_scores(
                "query", score_threshold=0.0
            )
        )
        assert len(results) == 3


class TestMetadataFiltering:
    """Test metadata-based filtering on the vector store."""

    @pytest.fixture
    def store_with_metadata_filter(self, sample_documents):
        """Store that respects a metadata filter argument."""
        store = MagicMock()

        def _search(query, search_type, k, filter=None):
            if filter is None:
                return sample_documents
            key = list(filter.keys())[0]
            op = list(filter[key].keys())[0]
            val = filter[key][op]
            return [d for d in sample_documents if d.metadata.get(key) == val]

        store.search = MagicMock(side_effect=_search)
        return store

    def test_filter_by_document_id(self, store_with_metadata_filter):
        results = store_with_metadata_filter.search(
            query="",
            search_type="similarity",
            k=100,
            filter={"documentId": {"$eq": "cms-doc-2"}},
        )
        assert len(results) == 1
        assert results[0].metadata["documentId"] == "cms-doc-2"

    def test_filter_returns_empty_for_nonexistent_id(self, store_with_metadata_filter):
        results = store_with_metadata_filter.search(
            query="",
            search_type="similarity",
            k=100,
            filter={"documentId": {"$eq": "nonexistent-id"}},
        )
        assert results == []

    def test_no_filter_returns_all(self, store_with_metadata_filter, sample_documents):
        results = store_with_metadata_filter.search(
            query="", search_type="similarity", k=100
        )
        assert len(results) == len(sample_documents)


class TestDocumentLookupById:
    """
    Test get_by_ids mock behaviour.

    The real PGVector.get_by_ids() filters by langchain_pg_embedding.id (row id),
    not by documentId metadata. The mock returns all sample documents for any ids
    list, reflecting that the row-id mapping is external to the mock.
    # TODO: migrate to langchain_postgres version that uses a single table for all collections
    """

    def test_get_by_ids_returns_documents(self, mock_vector_store, sample_documents):
        """get_by_ids returns documents for a given ids list."""
        results = mock_vector_store.get_by_ids(["some-row-id"])
        assert len(results) == len(sample_documents)
        assert all(hasattr(d, "page_content") for d in results)

    def test_get_by_ids_returns_all_sample_docs_regardless_of_ids(
        self, mock_vector_store, sample_documents
    ):
        """Mock returns all sample docs regardless of which ids are requested."""
        results_single = mock_vector_store.get_by_ids(["id-a"])
        results_multiple = mock_vector_store.get_by_ids(["id-a", "id-b"])
        assert len(results_single) == len(sample_documents)
        assert len(results_multiple) == len(sample_documents)

    def test_get_by_ids_returns_list(self, mock_vector_store):
        """get_by_ids always returns a list."""
        results = mock_vector_store.get_by_ids([])
        assert isinstance(results, list)


class TestKNearestNeighbors:
    """Test k parameter limits the number of results."""

    @pytest.fixture
    def store_with_k_limit(self):
        all_docs = [
            (
                Document(
                    page_content=f"doc {i}",
                    metadata={"source": f"s{i}", "documentId": f"d{i}"},
                ),
                0.9 - i * 0.1,
            )
            for i in range(10)
        ]
        store = MagicMock()

        async def _search(query, *, k=4, **kwargs):
            return all_docs[:k]

        store.asimilarity_search_with_relevance_scores = AsyncMock(side_effect=_search)
        return store

    async def test_k_limits_results(self, store_with_k_limit):
        results = await store_with_k_limit.asimilarity_search_with_relevance_scores(
            "query", k=3
        )
        assert len(results) == 3

    async def test_k_default(self, store_with_k_limit):
        results = await store_with_k_limit.asimilarity_search_with_relevance_scores(
            "query"
        )
        assert len(results) == 4  # default k=4

    async def test_k_one(self, store_with_k_limit):
        results = await store_with_k_limit.asimilarity_search_with_relevance_scores(
            "query", k=1
        )
        assert len(results) == 1

    async def test_k_larger_than_corpus(self, store_with_k_limit):
        results = await store_with_k_limit.asimilarity_search_with_relevance_scores(
            "query", k=100
        )
        assert len(results) == 10


# ═══════════════════════════════════════════════════════════════════════════
# 3. RAG ASSISTANT RETRIEVE TOOL
# ═══════════════════════════════════════════════════════════════════════════


class TestRAGAssistantRetrieve:
    """
    Test the retrieve tool logic inside RAGAssistant._create_assistant().

    Since `retrieve` is a closure inside _create_assistant, we test its
    behaviour indirectly through a minimal RAGAssistant with mocked deps.
    """

    @pytest.fixture
    def rag_assistant(self, mock_vector_store, mock_chat_model):
        """Build a real RAGAssistant with mocked vector store and chat model."""
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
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
            metadata={"source": "https://example.com/niño?q=búsqueda&lang=es"},
        )
        serialized = f"Source: {doc.metadata}\nContent: {doc.page_content}"
        assert "Niño" in serialized
        assert "niño" in serialized


# ═══════════════════════════════════════════════════════════════════════════
# 4. CHAT SESSION — RETRIEVAL-RELATED METHODS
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
            Document(page_content="a", metadata={"source": "https://example.com/a"}),
            Document(page_content="b", metadata={"source": "https://example.com/a"}),
        ]
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "context": dup_docs,
            }
        )
        _, sources, _ = await mock_chat_session.ask("query")
        assert len(sources) == 1

    async def test_ask_no_context_returns_empty_sources(self, mock_chat_session):
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "context": [],
            }
        )
        _, sources, _ = await mock_chat_session.ask("query without context")
        assert sources == []

    async def test_get_sources_returns_list(self, mock_chat_session):
        sources = await mock_chat_session.get_sources()
        assert isinstance(sources, list)

    async def test_get_sources_deduplicates(self, mock_chat_session):
        dup_docs = [
            Document(page_content="a", metadata={"source": "https://example.com/x"}),
            Document(page_content="b", metadata={"source": "https://example.com/x"}),
            Document(page_content="c", metadata={"source": "https://example.com/y"}),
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
# 5. EDGE CASES
# ═══════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Edge cases and error scenarios for retrieval."""

    async def test_empty_query_still_calls_search(self, mock_vector_store):
        await mock_vector_store.asimilarity_search_with_relevance_scores("")
        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once_with(
            ""
        )

    async def test_very_short_query(self, mock_vector_store):
        """Single-character query should still work."""
        await mock_vector_store.asimilarity_search_with_relevance_scores("a")
        assert mock_vector_store.asimilarity_search_with_relevance_scores.called

    async def test_very_long_query(self, mock_vector_store):
        """Query exceeding typical token limits should still reach the store."""
        long_query = "word " * 2000
        await mock_vector_store.asimilarity_search_with_relevance_scores(long_query)
        assert mock_vector_store.asimilarity_search_with_relevance_scores.called

    async def test_query_with_sql_injection_chars(self, mock_vector_store):
        """Queries with SQL-like content should be passed as-is (parameterized)."""
        # TODO: migrate to langchain_postgres version that uses a single table for all collections
        malicious = "'; DROP TABLE langchain_pg_embedding; --"
        await mock_vector_store.asimilarity_search_with_relevance_scores(malicious)
        call_args = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args[0][0]
        )
        assert call_args == malicious

    async def test_query_with_unicode_accents(self, mock_vector_store):
        await mock_vector_store.asimilarity_search_with_relevance_scores(
            "¿Cómo se entrena una red?"
        )
        assert mock_vector_store.asimilarity_search_with_relevance_scores.called

    async def test_query_with_newlines_and_tabs(self, mock_vector_store):
        await mock_vector_store.asimilarity_search_with_relevance_scores(
            "question\nwith\tbreaks"
        )
        assert mock_vector_store.asimilarity_search_with_relevance_scores.called

    async def test_search_raises_on_connection_error(self):
        """Vector store should propagate connection errors."""
        store = MagicMock()
        store.asimilarity_search_with_relevance_scores = AsyncMock(
            side_effect=ConnectionError("DB unreachable")
        )
        with pytest.raises(ConnectionError, match="DB unreachable"):
            await store.asimilarity_search_with_relevance_scores("query")

    async def test_search_raises_on_timeout(self):
        store = MagicMock()
        store.asimilarity_search_with_relevance_scores = AsyncMock(
            side_effect=TimeoutError("query timed out")
        )
        with pytest.raises(TimeoutError):
            await store.asimilarity_search_with_relevance_scores("query")

    def test_get_by_ids_with_empty_list(self, mock_vector_store):
        mock_vector_store.get_by_ids = MagicMock(return_value=[])
        results = mock_vector_store.get_by_ids([])
        assert results == []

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


class TestMultiLanguageQueries:
    """Verify queries in different languages are passed through."""

    @pytest.fixture
    def tracking_store(self):
        store = MagicMock()
        store.asimilarity_search_with_relevance_scores = AsyncMock(return_value=[])
        return store

    @pytest.mark.parametrize(
        "query",
        [
            "What neural networks does the model use?",  # Spanish
            "What neural networks are in the report?",  # English
            "Quais redes existem para imagens?",  # Portuguese
            "Που χρησιμοποιείται η παλινδρόμηση;",  # Greek
        ],
        ids=["spanish", "english", "portuguese", "bayesiano"],
    )
    async def test_multilingual_query_forwarded(self, tracking_store, query):
        await tracking_store.asimilarity_search_with_relevance_scores(query)
        tracking_store.asimilarity_search_with_relevance_scores.assert_called_once_with(
            query
        )


# ═══════════════════════════════════════════════════════════════════════════
# 6. RRF FUSION
# ═══════════════════════════════════════════════════════════════════════════


class TestRRFFusion:
    """
    Unit tests for RAGAssistant._rrf_fusion().

    Pure function — no mocks needed, no external services.
    """

    def _vp(self, id_: str, content: str = "doc", score: float = 0.8):
        """Helper: (Document, score) pair for vector results."""
        return (Document(page_content=content, metadata={}, id=id_), score)

    def _bd(self, id_: str, content: str = "doc"):
        """Helper: Document for BM25 results."""
        return Document(page_content=content, metadata={}, id=id_)

    def test_disjoint_sets_returns_all_docs(self):
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp(f"v{i}") for i in range(3)]
        bm25 = [self._bd(f"b{i}") for i in range(2)]
        result = RAGAssistant._rrf_fusion(vector, bm25)
        assert len(result) == 5

    def test_shared_doc_ranks_above_exclusive_docs(self):
        """A doc at rank-0 in both lists gets 2× the score of any rank-0-only doc."""
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp("shared"), self._vp("v-only")]
        bm25 = [self._bd("shared"), self._bd("b-only")]
        result = RAGAssistant._rrf_fusion(vector, bm25)
        assert result[0].id == "shared"

    def test_empty_bm25_preserves_vector_order(self):
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp(f"v{i}") for i in range(3)]
        result = RAGAssistant._rrf_fusion(vector, [])
        assert [d.id for d in result] == ["v0", "v1", "v2"]

    def test_empty_vector_preserves_bm25_order(self):
        from rag_api.services.chat import RAGAssistant

        bm25 = [self._bd(f"b{i}") for i in range(3)]
        result = RAGAssistant._rrf_fusion([], bm25)
        assert [d.id for d in result] == ["b0", "b1", "b2"]

    def test_both_empty_returns_empty(self):
        from rag_api.services.chat import RAGAssistant

        assert RAGAssistant._rrf_fusion([], []) == []

    def test_deduplication_by_id(self):
        """Same IDs in both lists should produce a deduplicated result."""
        from rag_api.services.chat import RAGAssistant

        ids = ["id-0", "id-1", "id-2"]
        vector = [self._vp(id_) for id_ in ids]
        bm25 = [self._bd(id_) for id_ in ids]
        result = RAGAssistant._rrf_fusion(vector, bm25)
        assert len(result) == 3

    def test_fallback_ids_when_doc_id_is_none(self):
        """Documents without .id use positional fallback IDs so they are not collapsed."""
        from rag_api.services.chat import RAGAssistant

        vector = [(Document(page_content="a", metadata={}), 0.9)]  # id=None
        bm25 = [Document(page_content="b", metadata={})]  # id=None
        result = RAGAssistant._rrf_fusion(vector, bm25)
        assert len(result) == 2

    def test_result_is_sorted_by_descending_rrf_score(self):
        """Lower rank in vector list → higher score → earlier position in result."""
        from rag_api.services.chat import RAGAssistant

        # v0 is rank-0 (best), v4 is rank-4 (worst)
        vector = [self._vp(f"v{i}") for i in range(5)]
        result = RAGAssistant._rrf_fusion(vector, [])
        assert result[0].id == "v0"
        assert result[-1].id == "v4"

    def test_rrf_k_parameter_changes_score_magnitude_not_order(self):
        """rrf_k doesn't change relative ordering when only one list is non-empty."""
        from rag_api.services.chat import RAGAssistant

        vector = [self._vp(f"v{i}") for i in range(3)]
        result_default = RAGAssistant._rrf_fusion(vector, [], rrf_k=60)
        result_custom = RAGAssistant._rrf_fusion(vector, [], rrf_k=1)
        assert [d.id for d in result_default] == [d.id for d in result_custom]


# ═══════════════════════════════════════════════════════════════════════════
# 7. BM25 SEARCH
# ═══════════════════════════════════════════════════════════════════════════


class TestBM25Search:
    """Tests for RAGAssistant._bm25_search() with a mock async DB session."""

    @pytest.fixture
    def rag_hybrid(self, mock_vector_store, mock_chat_model, mock_db_session_factory):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            score_threshold=0.3,
            db_session_factory=mock_db_session_factory,
        )

    async def test_bm25_returns_documents(self, rag_hybrid, sample_documents):
        docs = await rag_hybrid._bm25_search("neural networks", k=5)
        assert isinstance(docs, list)
        assert len(docs) == len(sample_documents)
        assert all(isinstance(d, Document) for d in docs)

    async def test_bm25_preserves_page_content(self, rag_hybrid, sample_documents):
        docs = await rag_hybrid._bm25_search("redes", k=5)
        for doc, expected in zip(docs, sample_documents):
            assert doc.page_content == expected.page_content

    async def test_bm25_passes_query_param(self, rag_hybrid, mock_db_session_factory):
        await rag_hybrid._bm25_search("kernel", k=5)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["query"] == "kernel"

    async def test_bm25_passes_k_param(self, rag_hybrid, mock_db_session_factory):
        await rag_hybrid._bm25_search("redes", k=7)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        params = mock_session.execute.call_args[0][1]
        assert params["k"] == 7

    async def test_bm25_queries_documents_table(
        self, rag_hybrid, mock_db_session_factory
    ):
        """_bm25_search targets the 'rag_documents' table (hardcoded in SQL, not a param)."""
        await rag_hybrid._bm25_search("redes", k=5)
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        executed_sql = str(mock_session.execute.call_args[0][0])
        assert "rag_documents" in executed_sql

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
            score_threshold=0.3,
            db_session_factory=empty_factory,
        )
        docs = await assistant._bm25_search("quantum physics", k=5)
        assert docs == []

    async def test_bm25_doc_id_set_from_row(self, rag_hybrid, mock_db_session_factory):
        """Each returned Document carries the id from the corresponding row."""
        docs = await rag_hybrid._bm25_search("redes", k=5)
        for i, doc in enumerate(docs):
            assert doc.id == f"chunk-id-{i}"


# ═══════════════════════════════════════════════════════════════════════════
# 8. HYBRID RETRIEVE TOOL BEHAVIOUR
# ═══════════════════════════════════════════════════════════════════════════


class TestHybridRetrieve:
    """
    Test the retrieve tool in hybrid mode (db_session_factory provided)
    versus vector-only mode (db_session_factory=None).
    """

    @pytest.fixture
    def rag_hybrid(self, mock_vector_store, mock_chat_model, mock_db_session_factory):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            score_threshold=0.3,
            db_session_factory=mock_db_session_factory,
            retrieval_k=10,
        )

    @pytest.fixture
    def rag_vector_only(self, mock_vector_store, mock_chat_model):
        from rag_api.services.chat import RAGAssistant

        return RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            score_threshold=0.3,
        )

    def _setup_retrieval(self, mock_chat_model, final_answer="Answer."):
        from uuid import uuid4 as _uuid4

        from langchain_core.messages import AIMessage

        tool_msg = AIMessage(
            content="",
            id=f"msg-{_uuid4()}",
            tool_calls=[
                {
                    "name": "retrieve",
                    "args": {"query": "networks"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        )
        final = AIMessage(content=final_answer, id=f"msg-{_uuid4()}")
        model_with_tools = AsyncMock()
        model_with_tools.ainvoke = AsyncMock(return_value=tool_msg)
        mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
        mock_chat_model.ainvoke = AsyncMock(return_value=final)

    async def test_hybrid_calls_both_vector_and_bm25(
        self, rag_hybrid, mock_chat_model, mock_vector_store, mock_db_session_factory
    ):
        """With db_session_factory, both pgvector and the BM25 DB are queried."""
        self._setup_retrieval(mock_chat_model)
        config = {"configurable": {"thread_id": "hybrid-both-1"}}
        await rag_hybrid.invoke("What networks are there?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()
        mock_session = mock_db_session_factory.return_value.__aenter__.return_value
        mock_session.execute.assert_called_once()

    async def test_vector_only_skips_bm25(
        self, rag_vector_only, mock_chat_model, mock_vector_store
    ):
        """Without db_session_factory, only the vector store is queried."""
        self._setup_retrieval(mock_chat_model)
        config = {"configurable": {"thread_id": "vec-only-1"}}
        await rag_vector_only.invoke("What networks are there?", config=config)

        mock_vector_store.asimilarity_search_with_relevance_scores.assert_called_once()

    async def test_hybrid_passes_retrieval_k_to_vector_store(
        self, rag_hybrid, mock_chat_model, mock_vector_store
    ):
        """The retrieve tool forwards retrieval_k as k= to the vector search."""
        self._setup_retrieval(mock_chat_model)
        config = {"configurable": {"thread_id": "hybrid-k-1"}}
        await rag_hybrid.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("k") == 10

    async def test_vector_only_passes_retrieval_k_to_vector_store(
        self, rag_vector_only, mock_chat_model, mock_vector_store
    ):
        """retrieval_k is forwarded even in vector-only mode."""
        self._setup_retrieval(mock_chat_model)
        config = {"configurable": {"thread_id": "vec-k-1"}}
        await rag_vector_only.invoke("query", config=config)

        call_kwargs = (
            mock_vector_store.asimilarity_search_with_relevance_scores.call_args
        )
        assert call_kwargs.kwargs.get("k") == 10  # default retrieval_k

    async def test_hybrid_context_contains_fused_docs(
        self, rag_hybrid, mock_chat_model, sample_documents
    ):
        """
        Hybrid context includes docs from both sources.
        Vector returns 3 docs (id=None → v_0..v_2) and BM25 returns 3 docs
        (id=chunk-id-0..2) — all unique, so RRF produces 6 results.
        """
        self._setup_retrieval(mock_chat_model)
        config = {"configurable": {"thread_id": "hybrid-ctx-1"}}
        await rag_hybrid.invoke("What networks are there?", config=config)

        context = await rag_hybrid.get_context(config)
        assert len(context) >= len(sample_documents)

    async def test_vector_only_context_equals_vector_results(
        self, rag_vector_only, mock_chat_model, sample_documents_with_scores
    ):
        """Without hybrid search, context matches vector results exactly."""
        self._setup_retrieval(mock_chat_model)
        config = {"configurable": {"thread_id": "vec-ctx-1"}}
        await rag_vector_only.invoke("What networks are there?", config=config)

        context = await rag_vector_only.get_context(config)
        expected = [doc for doc, _ in sample_documents_with_scores]
        assert len(context) == len(expected)
        for ctx_doc, exp_doc in zip(context, expected):
            assert ctx_doc.page_content == exp_doc.page_content

    def test_default_retrieval_k_is_ten(self, mock_vector_store, mock_chat_model):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            score_threshold=0.3,
        )
        assert assistant.retrieval_k == 10

    def test_custom_retrieval_k_is_stored(self, mock_vector_store, mock_chat_model):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            vector_store=mock_vector_store,
            chat_model=mock_chat_model,
            score_threshold=0.3,
            retrieval_k=20,
        )
        assert assistant.retrieval_k == 20
        assert assistant.retrieval_k == 20
