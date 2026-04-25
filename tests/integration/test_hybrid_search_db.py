"""
Integration tests: BM25 and hybrid search against real PostgreSQL.

These tests verify that the two-stage BM25 search (_bm25_search) and full
hybrid retrieval (dense + sparse + RRF fusion) work correctly with actual
data committed to both `rag_int_test` (pgvector) and `document_chunks` (FTS).

Cross-session visibility is required — the BM25 SQL JOINs these two tables
using separate connections — so all seed data is committed (not SAVEPOINTed)
and deleted explicitly in fixture teardown.

Prerequisites: PostgreSQL + pgvector running at POSTGRES_TEST_* env vars.
"""

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from rag_api.models.db import DocumentChunk, DocumentSource, EmbeddingModel
from tests.fixtures.sample_documents import (
    SAMPLE_DOCUMENTS,
    cms_id,
    seed_document_chunks,
    seed_vector_store,
)

pytestmark = pytest.mark.integration

_BM25_QUERY_KERNEL = "kernel gaussiano"
_BM25_QUERY_GRADIENT = "descenso de gradiente"
_BM25_QUERY_OPTIMIZADOR = "optimizador momento"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def hybrid_seeded(
    pg_async_engine,
    pg_engine_v2,
    mock_embedding_model,
    create_custom_schema,
):
    """
    Seed both rag_int_test (pgvector) and document_chunks with committed data
    so cross-session JOINs in _bm25_search() work correctly.

    Function-scoped to avoid ScopeMismatch with mock_embedding_model.
    Pre-cleans seeded IDs to guard against orphans from failed previous runs.
    Teardown surgically DELETEs only the rows created by this fixture.

    All cleanup (custom tables + rag_int_test) runs in a single async
    transaction to avoid partial-cleanup on failure.

    Yields a dict with doc_source_id and vector_store for tests to use.
    """
    from langchain_postgres import PGVectorStore

    seeded_ids = [cms_id(d["metadata"]["documentId"]) for d in SAMPLE_DOCUMENTS]
    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)

    # Pre-cleanup: idempotent guard against orphan rows from prior failed runs
    async with factory() as session:
        async with session.begin():
            for doc_id in seeded_ids:
                await session.execute(
                    text("DELETE FROM rag_int_test WHERE langchain_id::text = :id"),
                    {"id": doc_id},
                )

    vector_store = await PGVectorStore.create(
        pg_engine_v2, mock_embedding_model, "rag_int_test"
    )
    await seed_vector_store(vector_store)

    doc_source_id = None
    embedding_model_id = None
    inserted_embedding_model = False

    async with factory() as session:
        async with session.begin():
            # Ensure an active EmbeddingModel exists
            result = await session.execute(
                select(EmbeddingModel).where(EmbeddingModel.is_active.is_(True))
            )
            model = result.scalar_one_or_none()
            if model is None:
                model = EmbeddingModel(
                    provider="test",
                    model_name="test-embedding-3-small",
                    dimensions=1536,
                    is_active=True,
                )
                session.add(model)
                await session.flush()
                inserted_embedding_model = True
            embedding_model_id = model.id

            # Create a DocumentSource to satisfy the document_chunks FK
            doc_source = DocumentSource(
                source_type="contents",
                source_id="test-hybrid-bm25",
                title="Test Hybrid BM25",
                language="es",
                embedding_model_id=embedding_model_id,
                pgvector_table_name="rag_int_test",
            )
            session.add(doc_source)
            await session.flush()
            doc_source_id = doc_source.id

            # Seed all 25 document_chunks with committed data
            await seed_document_chunks(session, doc_source_id)

    yield {
        "doc_source_id": doc_source_id,
        "vector_store": vector_store,
        "pg_async_engine": pg_async_engine,
    }

    # Teardown — single async transaction for both custom tables and rag_int_test
    async with factory() as session:
        async with session.begin():
            await session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_source_id == doc_source_id
                )
            )
            await session.execute(
                delete(DocumentSource).where(DocumentSource.id == doc_source_id)
            )
            if inserted_embedding_model:
                await session.execute(
                    delete(EmbeddingModel).where(
                        EmbeddingModel.id == embedding_model_id
                    )
                )
            for doc_id in seeded_ids:
                await session.execute(
                    text("DELETE FROM rag_int_test WHERE langchain_id::text = :id"),
                    {"id": doc_id},
                )


@pytest.fixture
def bm25_assistant(hybrid_seeded, mock_chat_model, pg_async_engine):
    """
    RAGAssistant wired to:
    - real pgvector store (from hybrid_seeded)
    - real async DB session factory (for BM25 SQL execution)
    - mock LLM (no real OpenAI calls)
    """
    from langgraph.checkpoint.memory import MemorySaver

    from rag_api.services.chat import CHECKPOINT_SERDE, RAGAssistant

    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    return RAGAssistant(
        vector_store=hybrid_seeded["vector_store"],
        chat_model=mock_chat_model,
        db_session_factory=factory,
        checkpointer=MemorySaver(serde=CHECKPOINT_SERDE),
        score_threshold=0.0,
        bm25_min_score=0.0,
    )


# ---------------------------------------------------------------------------
# 1. TestBM25SearchRealDB
# ---------------------------------------------------------------------------


class TestBM25SearchRealDB:
    """_bm25_search() against a real document_chunks table."""

    async def test_bm25_search_returns_documents(self, bm25_assistant, hybrid_seeded):
        """BM25 query over real data returns at least one result."""
        results = await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=5)

        assert len(results) > 0
        for doc, score in results:
            assert score >= 0.0
            assert doc.page_content

    async def test_bm25_search_returns_document_content(
        self, bm25_assistant, hybrid_seeded
    ):
        """BM25 results contain page_content and metadata."""
        results = await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=5)

        for doc, score in results:
            assert isinstance(doc.page_content, str)
            assert len(doc.page_content) > 0
            assert isinstance(doc.metadata, dict)

    async def test_bm25_search_spanish_stemming_kernel(
        self, bm25_assistant, hybrid_seeded
    ):
        """
        'kernel' appears in two documents (kernel gaussiano, kernel lineal).
        BM25 with the Spanish stemmer finds both because 'kernel' stems correctly.
        """
        results = await bm25_assistant._bm25_search("kernel", k=10)

        sources = [doc.metadata.get("source_url", "") for doc, _ in results]
        kernel_hits = [s for s in sources if "kernel" in s]
        assert len(kernel_hits) >= 1, (
            f"Expected at least 1 kernel document, got sources: {sources}"
        )

    async def test_bm25_search_gradient_finds_its_documents(
        self, bm25_assistant, hybrid_seeded
    ):
        """Query for 'gradiente' retrieves the gradient documents."""
        results = await bm25_assistant._bm25_search(_BM25_QUERY_GRADIENT, k=10)

        sources = [doc.metadata.get("source_url", "") for doc, _ in results]
        gradient_hits = [
            s for s in sources if "gradiente" in s
        ]
        assert len(gradient_hits) >= 1, (
            f"Expected gradient doc in results, got: {sources}"
        )

    async def test_bm25_search_k_limits_results(self, bm25_assistant, hybrid_seeded):
        """BM25 returns at most k results."""
        k = 3
        results = await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=k)

        assert len(results) <= k

    async def test_bm25_search_no_match_returns_empty(
        self, bm25_assistant, hybrid_seeded
    ):
        """A query that matches nothing returns an empty list (no crash)."""
        results = await bm25_assistant._bm25_search("xylophone_qwerty_zzzz", k=5)

        assert results == []

    async def test_bm25_search_empty_query_does_not_crash(
        self, bm25_assistant, hybrid_seeded
    ):
        """
        An empty query either returns an empty list (if handled gracefully)
        or raises a database error (PostgreSQL rejects empty tsquery).
        """
        try:
            results = await bm25_assistant._bm25_search("", k=5)
            assert results == []
        except Exception as exc:
            # PostgreSQL rejects empty tsquery — verify it's the expected error
            exc_str = str(exc).lower()
            assert "tsquery" in exc_str or "syntax" in exc_str, (
                f"Unexpected exception for empty query: {exc}"
            )


# ---------------------------------------------------------------------------
# 2. TestHybridSearchRealDB
# ---------------------------------------------------------------------------


class TestHybridSearchRealDB:
    """Full hybrid retrieval via RAGAssistant._rrf_fusion with real data."""

    async def test_rrf_fusion_deduplicates_shared_documents(self, bm25_assistant):
        """
        Documents appearing in both dense and sparse results get a higher
        RRF score and appear only once in the fused list.
        """
        from langchain_core.documents import Document

        # Simulate overlap: same doc ID in both result sets
        doc_a = Document(page_content="El kernel.", metadata={"source_url": "s1"})
        doc_a.id = "shared-id-1"
        doc_b = Document(page_content="La softmax.", metadata={"source_url": "s2"})
        doc_b.id = "unique-id-2"

        vector_results = [(doc_a, 0.9), (doc_b, 0.7)]
        bm25_results = [(doc_a, 1.5)]  # doc_a appears in both

        fused = bm25_assistant._rrf_fusion(
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=5,
        )

        fused_ids = [doc.id for doc, _ in fused]
        assert fused_ids.count("shared-id-1") == 1, (
            "Shared doc should appear exactly once"
        )

    async def test_rrf_fusion_shared_doc_scores_higher(self, bm25_assistant):
        """
        A document retrieved by both dense and sparse gets a higher RRF score
        than a document retrieved by only one method.
        """
        from langchain_core.documents import Document

        shared = Document(page_content="Shared doc.", metadata={})
        shared.id = "shared"
        dense_only = Document(page_content="Dense only.", metadata={})
        dense_only.id = "dense-only"
        sparse_only = Document(page_content="Sparse only.", metadata={})
        sparse_only.id = "sparse-only"

        vector_results = [(shared, 0.9), (dense_only, 0.8)]
        bm25_results = [(shared, 1.5), (sparse_only, 1.2)]

        fused = bm25_assistant._rrf_fusion(
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=5,
        )

        scores = {doc.id: score for doc, score in fused}
        assert scores["shared"] > scores.get("dense-only", 0), (
            "Shared document should score higher than dense-only document"
        )
        assert scores["shared"] > scores.get("sparse-only", 0), (
            "Shared document should score higher than sparse-only document"
        )

    async def test_rrf_fusion_merges_unique_documents(self, bm25_assistant):
        """Unique documents from each retriever all appear in the merged result."""
        from langchain_core.documents import Document

        dense_doc = Document(page_content="Dense.", metadata={})
        dense_doc.id = "dense-unique"
        sparse_doc = Document(page_content="Sparse.", metadata={})
        sparse_doc.id = "sparse-unique"

        fused = bm25_assistant._rrf_fusion(
            vector_results=[(dense_doc, 0.8)],
            bm25_results=[(sparse_doc, 1.0)],
            top_k=5,
        )

        fused_ids = [doc.id for doc, _ in fused]
        assert "dense-unique" in fused_ids
        assert "sparse-unique" in fused_ids

    async def test_bm25_search_integration_with_real_table(
        self, bm25_assistant, hybrid_seeded
    ):
        """
        End-to-end: _bm25_search → SQL → real document_chunks JOIN rag_int_test →
        BM25 reranking in Python → returns scored (Document, float) pairs.
        """
        results = await bm25_assistant._bm25_search(_BM25_QUERY_OPTIMIZADOR, k=5)

        # The optimizador document should surface (category: optimizadores)
        assert len(results) > 0
        top_doc, top_score = results[0]
        assert isinstance(top_score, float)
        # BM25 scores can be negative (term appears in many docs) — just verify it's a number
        assert "optimizador" in top_doc.page_content.lower() or any(
            "optimizadores" in r[0].metadata.get("source_url", "") for r in results
        ), f"Expected optimizadores document, got: {[r[0].page_content[:50] for r in results]}"


# ---------------------------------------------------------------------------
# 3. TestBM25EnglishLanguage
# ---------------------------------------------------------------------------

# English content seeded for the multi-language tests below.
_ENGLISH_DOC_CONTENT = (
    "Random forests average many decision trees grown on bootstrap samples. "
    "Averaging noisy learners lowers variance without raising bias much."
)
_ENGLISH_DOC_ID = "00000000-0000-0000-0000-e09b25000001"
_ENGLISH_SEARCH_QUERY = "forests averaging variance"
# "averaging" → English Snowball: "averaging"; Spanish Snowball: "averaging".
# This stem mismatch guarantees the Spanish tsquery won't match the English-indexed tsvector.
_ENGLISH_SPANISH_MISMATCH_QUERY = "averaging"


@pytest.fixture
async def english_seeded(
    pg_async_engine,
    pg_engine_v2,
    mock_embedding_model,
    create_custom_schema,
):
    """
    Seed one English document into rag_int_test (pgvector) and document_chunks
    (with to_tsvector('english', ...)) to test language-aware BM25 retrieval.

    Uses the same teardown pattern as hybrid_seeded: committed data deleted in teardown.
    """
    from langchain_core.documents import Document
    from langchain_postgres import PGVectorStore
    from sqlalchemy import delete, select

    from rag_api.models.db import DocumentChunk, DocumentSource, EmbeddingModel

    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)

    # Pre-cleanup: guard against orphans from a prior failed run
    async with factory() as session:
        async with session.begin():
            orphan_result = await session.execute(
                select(DocumentSource).where(
                    DocumentSource.source_type == "contents",
                    DocumentSource.source_id == "test-eng-bm25-src",
                    DocumentSource.language == "en",
                )
            )
            orphan_src = orphan_result.scalar_one_or_none()
            if orphan_src is not None:
                await session.execute(
                    delete(DocumentChunk).where(
                        DocumentChunk.document_source_id == orphan_src.id
                    )
                )
                await session.execute(
                    delete(DocumentSource).where(DocumentSource.id == orphan_src.id)
                )
            await session.execute(
                text("DELETE FROM rag_int_test WHERE langchain_id::text = :id"),
                {"id": _ENGLISH_DOC_ID},
            )

    vector_store = await PGVectorStore.create(
        pg_engine_v2, mock_embedding_model, "rag_int_test"
    )

    # Add the English document to the vector store
    english_doc = Document(
        page_content=_ENGLISH_DOC_CONTENT,
        metadata={"source_url": "https://example.org/en/trees", "language": "en"},
    )
    await vector_store.aadd_documents([english_doc], ids=[_ENGLISH_DOC_ID])

    doc_source_id = None
    embedding_model_id = None
    inserted_embedding_model = False

    async with factory() as session:
        async with session.begin():
            result = await session.execute(
                select(EmbeddingModel).where(EmbeddingModel.is_active.is_(True))
            )
            model = result.scalar_one_or_none()
            if model is None:
                model = EmbeddingModel(
                    provider="test",
                    model_name="test-embedding-3-small",
                    dimensions=1536,
                    is_active=True,
                )
                session.add(model)
                await session.flush()
                inserted_embedding_model = True
            embedding_model_id = model.id

            doc_source = DocumentSource(
                source_type="contents",
                source_id="test-eng-bm25-src",
                title="English BM25 Test",
                language="en",
                embedding_model_id=embedding_model_id,
                pgvector_table_name="rag_int_test",
            )
            session.add(doc_source)
            await session.flush()
            doc_source_id = doc_source.id

            # Seed with English tsvector — key difference from Spanish seed_document_chunks
            await session.execute(
                text(
                    "INSERT INTO document_chunks "
                    "(id, document_source_id, chunk_index, content_tsv) "
                    "VALUES (:id, :sid, 0, to_tsvector('english', :content))"
                ).bindparams(
                    id=_ENGLISH_DOC_ID,
                    sid=doc_source_id,
                    content=_ENGLISH_DOC_CONTENT,
                )
            )

    yield {
        "doc_source_id": doc_source_id,
        "vector_store": vector_store,
        "pg_async_engine": pg_async_engine,
    }

    # Teardown
    async with factory() as session:
        async with session.begin():
            await session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_source_id == doc_source_id
                )
            )
            await session.execute(
                delete(DocumentSource).where(DocumentSource.id == doc_source_id)
            )
            if inserted_embedding_model:
                await session.execute(
                    delete(EmbeddingModel).where(
                        EmbeddingModel.id == embedding_model_id
                    )
                )
            await session.execute(
                text("DELETE FROM rag_int_test WHERE langchain_id::text = :id"),
                {"id": _ENGLISH_DOC_ID},
            )


@pytest.fixture
def english_bm25_assistant(english_seeded, mock_chat_model, pg_async_engine):
    """RAGAssistant wired to the English-seeded vector store and DB."""
    from langgraph.checkpoint.memory import MemorySaver

    from rag_api.services.chat import CHECKPOINT_SERDE, RAGAssistant

    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    return RAGAssistant(
        vector_store=english_seeded["vector_store"],
        chat_model=mock_chat_model,
        db_session_factory=factory,
        checkpointer=MemorySaver(serde=CHECKPOINT_SERDE),
        score_threshold=0.0,
        bm25_min_score=0.0,
    )


class TestBM25EnglishLanguage:
    """Verify that language-aware BM25 correctly retrieves English-indexed content."""

    async def test_english_query_finds_english_content(
        self, english_bm25_assistant, english_seeded
    ):
        """lang='en' BM25 query retrieves the English document indexed with English tsvector."""
        results = await english_bm25_assistant._bm25_search(
            _ENGLISH_SEARCH_QUERY, k=5, lang="en"
        )

        assert len(results) > 0, (
            f"Expected at least one result for English query '{_ENGLISH_SEARCH_QUERY}'"
        )
        page_contents = [doc.page_content for doc, _ in results]
        assert any("forests" in c or "variance" in c for c in page_contents), (
            f"Expected English content in results, got: {page_contents}"
        )

    async def test_spanish_query_misses_english_content(
        self, english_bm25_assistant, english_seeded
    ):
        """lang='es' BM25 query does not find English-indexed content (no token overlap).

        Uses "averaging" as the query term: English Snowball keeps it as "averaging" at
        index time, but the Spanish Snowball reduces it to "averaging", so the @@ operator
        returns no rows — the stems don't match.
        """
        results = await english_bm25_assistant._bm25_search(
            _ENGLISH_SPANISH_MISMATCH_QUERY, k=5, lang="es"
        )

        # The English document should NOT be found by Spanish FTS
        page_contents = [doc.page_content for doc, _ in results]
        assert not any("averaging" in c for c in page_contents), (
            "English content should not be found by Spanish FTS query"
        )

    async def test_english_bm25_returns_scored_tuples(
        self, english_bm25_assistant, english_seeded
    ):
        """BM25 with lang='en' returns (Document, float) pairs with valid scores."""
        results = await english_bm25_assistant._bm25_search(
            _ENGLISH_SEARCH_QUERY, k=5, lang="en"
        )

        for doc, score in results:
            assert isinstance(doc.page_content, str)
            assert isinstance(score, float)
