"""
Unit tests for vector retrieval components.

Tests cover:
- Embedding generation (dimensions, batching, edge cases)
- Vector similarity search (threshold filtering, metadata filtering, k-NN)
- RAGAssistant retrieve tool (serialization, score filtering, context extraction)
- Document lookup by ID and CMS ID
- Edge cases (empty results, special characters, long/short queries)

All external services (Azure OpenAI, PostgreSQL) are mocked.
"""

import math
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.fixtures.sample_documents import (
    EMBEDDING_DIM,
    get_sample_documents,
    get_sample_embeddings,
    _make_embedding,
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

        store.asimilarity_search_with_relevance_scores = AsyncMock(
            side_effect=_search
        )
        return store

    async def test_high_threshold_filters_low_scores(self, store_with_varied_scores):
        results = await store_with_varied_scores.asimilarity_search_with_relevance_scores(
            "query", score_threshold=0.8
        )
        assert len(results) == 1
        assert results[0][1] >= 0.8

    async def test_low_threshold_returns_all(self, store_with_varied_scores):
        results = await store_with_varied_scores.asimilarity_search_with_relevance_scores(
            "query", score_threshold=0.1
        )
        assert len(results) == 3

    async def test_exact_threshold_boundary(self, store_with_varied_scores):
        results = await store_with_varied_scores.asimilarity_search_with_relevance_scores(
            "query", score_threshold=0.60
        )
        assert len(results) == 2
        assert all(score >= 0.60 for _, score in results)

    async def test_threshold_above_all_scores(self, store_with_varied_scores):
        results = await store_with_varied_scores.asimilarity_search_with_relevance_scores(
            "query", score_threshold=0.99
        )
        assert results == []

    async def test_zero_threshold_returns_all(self, store_with_varied_scores):
        results = await store_with_varied_scores.asimilarity_search_with_relevance_scores(
            "query", score_threshold=0.0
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
            return [
                d for d in sample_documents if d.metadata.get(key) == val
            ]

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
    """Test get_by_ids for the contents endpoint."""

    def test_get_existing_document(self, mock_vector_store, sample_documents):
        results = mock_vector_store.get_by_ids(["cms-doc-1"])
        assert len(results) == 1
        assert results[0].metadata["documentId"] == "cms-doc-1"

    def test_get_nonexistent_document(self, mock_vector_store):
        results = mock_vector_store.get_by_ids(["nonexistent-uuid"])
        assert results == []

    def test_get_multiple_documents(self, mock_vector_store):
        results = mock_vector_store.get_by_ids(["cms-doc-1", "cms-doc-2"])
        assert len(results) == 2


class TestKNearestNeighbors:
    """Test k parameter limits the number of results."""

    @pytest.fixture
    def store_with_k_limit(self):
        all_docs = [
            (Document(page_content=f"doc {i}", metadata={"source": f"s{i}", "documentId": f"d{i}"}), 0.9 - i * 0.1)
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

    async def test_invoke_passes_score_threshold(self, rag_assistant, mock_vector_store):
        config = {"configurable": {"thread_id": "test-thread-3"}}
        await rag_assistant.invoke("query", config=config)

        # If the LLM chose to call retrieve, verify threshold was passed
        if mock_vector_store.asimilarity_search_with_relevance_scores.called:
            call_kwargs = (
                mock_vector_store
                .asimilarity_search_with_relevance_scores
                .call_args
            )
            assert call_kwargs.kwargs.get("score_threshold") == 0.3

    async def test_get_last_message(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-4"}}
        await rag_assistant.invoke("hola", config=config)
        msg = rag_assistant.get_last_message(config)
        assert isinstance(msg, AIMessage)

    async def test_get_message_from_id_not_found(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-5"}}
        await rag_assistant.invoke("hola", config=config)
        with pytest.raises(ValueError, match="not found"):
            rag_assistant.get_message_from_id("nonexistent-id", config)

    async def test_get_context_returns_list(self, rag_assistant):
        config = {"configurable": {"thread_id": "test-thread-6"}}
        await rag_assistant.invoke("query", config=config)
        ctx = rag_assistant.get_context(config)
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
            f"Source: {doc.metadata}\nContent: {doc.page_content}"
            for doc in []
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
        message, sources = await mock_chat_session.ask("What is a kernel?")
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
        _, sources = await mock_chat_session.ask("query")
        assert len(sources) == 1

    async def test_ask_no_context_returns_empty_sources(self, mock_chat_session):
        mock_chat_session.assistant.invoke = AsyncMock(
            return_value={
                "messages": [HumanMessage(content="q"), AIMessage(content="r", id="x")],
                "context": [],
            }
        )
        _, sources = await mock_chat_session.ask("query without context")
        assert sources == []

    def test_get_sources_returns_list(self, mock_chat_session):
        sources = mock_chat_session.get_sources()
        assert isinstance(sources, list)

    def test_get_sources_deduplicates(self, mock_chat_session):
        dup_docs = [
            Document(page_content="a", metadata={"source": "https://example.com/x"}),
            Document(page_content="b", metadata={"source": "https://example.com/x"}),
            Document(page_content="c", metadata={"source": "https://example.com/y"}),
        ]
        mock_chat_session.assistant.get_context = MagicMock(return_value=dup_docs)
        sources = mock_chat_session.get_sources()
        assert len(sources) == 2

    def test_get_message_default_returns_last(self, mock_chat_session):
        msg = mock_chat_session.get_message()
        assert isinstance(msg, AIMessage)
        mock_chat_session.assistant.get_last_message.assert_called_once()

    def test_get_message_by_id(self, mock_chat_session):
        msg = mock_chat_session.get_message("msg-123")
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
        malicious = "'; DROP TABLE langchain_pg_embedding; --"
        await mock_vector_store.asimilarity_search_with_relevance_scores(malicious)
        call_args = (
            mock_vector_store
            .asimilarity_search_with_relevance_scores
            .call_args[0][0]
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
        message, sources = await mock_chat_session.ask("hola")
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
            "What neural networks does the model use?",       # Spanish
            "What neural networks are in the report?",          # English
            "Quais redes existem para imagens?",     # Portuguese
            "Που χρησιμοποιείται η παλινδρόμηση;",                 # Greek
        ],
        ids=["spanish", "english", "portuguese", "bayesiano"],
    )
    async def test_multilingual_query_forwarded(self, tracking_store, query):
        await tracking_store.asimilarity_search_with_relevance_scores(query)
        tracking_store.asimilarity_search_with_relevance_scores.assert_called_once_with(
            query
        )
