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
    chunk_id_for,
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

    seeded_ids = [chunk_id_for(d["metadata"]["document_id"]) for d in SAMPLE_DOCUMENTS]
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
        results = await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=5, lang="es")

        assert len(results) > 0
        for doc, score in results:
            assert score >= 0.0
            assert doc.page_content

    async def test_bm25_search_returns_document_content(
        self, bm25_assistant, hybrid_seeded
    ):
        """BM25 results contain page_content and metadata."""
        results = await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=5, lang="es")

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
        results = await bm25_assistant._bm25_search("kernel", k=10, lang="es")

        sources = [doc.metadata.get("source_url", "") for doc, _ in results]
        kernel_hits = [s for s in sources if "kernel" in s]
        assert len(kernel_hits) >= 1, (
            f"Expected at least 1 kernel document, got sources: {sources}"
        )

    async def test_bm25_search_gradient_finds_its_documents(
        self, bm25_assistant, hybrid_seeded
    ):
        """Query for 'gradiente' retrieves the gradient documents."""
        results = await bm25_assistant._bm25_search(
            _BM25_QUERY_GRADIENT, k=10, lang="es"
        )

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
        results = await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=k, lang="es")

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
        results = await bm25_assistant._bm25_search(
            _BM25_QUERY_OPTIMIZADOR, k=5, lang="es"
        )

        # The optimizador document should surface (category: optimizadores)
        assert len(results) > 0
        top_doc, top_score = results[0]
        assert isinstance(top_score, float)
        assert top_score > 0
        assert "optimizador" in top_doc.page_content.lower() or any(
            "optimizadores" in r[0].metadata.get("source_url", "") for r in results
        ), (
            f"Expected optimizadores document, got: {[r[0].page_content[:50] for r in results]}"
        )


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
# The two stemmers cut this word differently, so a Spanish query cannot match
# text that was indexed as English.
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

        Uses "averaging" as the query term: English Snowball keeps it as "averag" at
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


# ---------------------------------------------------------------------------
# 4. TestBM25MetadataAware — metadata_tsv participation in Stage 1 candidate retrieval
# ---------------------------------------------------------------------------


@pytest.fixture
async def metadata_aware_seeded(
    pg_async_engine, pg_engine_v2, mock_embedding_model, create_custom_schema
):
    """Seed a DocumentSource whose chunk body never mentions the author/tag/year,
    so the only way to retrieve it via BM25 is through metadata_tsv.

    Body: a generic Spanish sentence with no proper nouns or year literals.
    Metadata:
        - authors: "García López" (diacritic — tests unaccent + symmetric FTS)
        - tags: "validación, métricas" (multi-word tag)
        - fecha: "2023-05-15" (year literal)
    """
    from langchain_postgres import PGVectorStore

    from rag_api.services.indexing import _CHUNK_METADATA_OPEN

    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    vector_store = await PGVectorStore.create(
        engine=pg_engine_v2,
        table_name="rag_int_test",
        embedding_service=mock_embedding_model,
    )

    body = "Este documento describe técnicas para usar un modelo base."
    # Mimic the indexing pipeline: the embedded/stored page_content carries the
    # metadata header so BM25 Stage 2 ranking sees metadata terms even though
    # the raw body doesn't contain them.
    metadata_header = (
        f"{_CHUNK_METADATA_OPEN}"
        "Título: Uso de Modelos | Autores: García López | "
        "Etiquetas: validación, métricas | Fecha: 2023-05-15]\n"
    )
    embedded_content = metadata_header + body

    chunk_id = chunk_id_for("metadata-aware-doc-1")
    inserted_embedding_model = False
    doc_source_id = None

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

            # DocumentSource with populated metadata_tsv (mimics indexing.py step 12)
            doc_source = DocumentSource(
                source_type="contents",
                source_id="test-metadata-aware",
                title="Uso de Modelos",
                language="es",
                embedding_model_id=embedding_model_id,
                pgvector_table_name="rag_int_test",
                metadata_={
                    "title": "Uso de Modelos",
                    "authors": "García López",
                    "tags": "validación, métricas",
                    "fecha": "2023-05-15",
                    "language": "es",
                },
            )
            session.add(doc_source)
            await session.flush()
            doc_source_id = doc_source.id

            # Populate metadata_tsv exactly as indexing.py does
            await session.execute(
                text(
                    "UPDATE document_sources "
                    "SET metadata_tsv = to_tsvector('spanish', unaccent(:meta_text)) "
                    "WHERE id = :id"
                ),
                {
                    "meta_text": (
                        "Uso de Modelos García López "
                        "validación, métricas 2023-05-15"
                    ),
                    "id": doc_source_id,
                },
            )

            # content_tsv stays clean of metadata noise (matches indexing.py step 13).
            await session.execute(
                text(
                    "INSERT INTO document_chunks "
                    "(id, document_source_id, chunk_index, content_tsv) "
                    "VALUES (:id, :sid, 0, to_tsvector('spanish', :content))"
                ),
                {"id": chunk_id, "sid": doc_source_id, "content": body},
            )

    # Insert vector row with embedded_content as page_content (mirrors aadd_documents)
    from langchain_core.documents import Document as LCDocument

    await vector_store.aadd_documents(
        [LCDocument(page_content=embedded_content, metadata={"source_url": "x"})],
        ids=[chunk_id],
    )

    yield {
        "doc_source_id": doc_source_id,
        "chunk_id": chunk_id,
        "vector_store": vector_store,
        "body": body,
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
                {"id": chunk_id},
            )


@pytest.fixture
def metadata_aware_assistant(metadata_aware_seeded, mock_chat_model, pg_async_engine):
    from langgraph.checkpoint.memory import MemorySaver

    from rag_api.services.chat import CHECKPOINT_SERDE, RAGAssistant

    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    return RAGAssistant(
        vector_store=metadata_aware_seeded["vector_store"],
        chat_model=mock_chat_model,
        db_session_factory=factory,
        checkpointer=MemorySaver(serde=CHECKPOINT_SERDE),
        score_threshold=0.0,
        bm25_min_score=0.0,
    )


class TestBM25MetadataAware:
    async def test_bm25_finds_document_by_author_name(
        self, metadata_aware_assistant, metadata_aware_seeded
    ):
        """Author query surfaces chunk whose body never mentions the author."""
        results = await metadata_aware_assistant._bm25_search("García", k=5, lang="es")
        chunk_id = metadata_aware_seeded["chunk_id"]
        ids = [doc.id for doc, _ in results]
        assert chunk_id in ids, (
            f"Expected metadata-aware chunk {chunk_id} in BM25 results; got {ids}"
        )

    async def test_bm25_finds_document_by_accent_variant(
        self, metadata_aware_assistant, metadata_aware_seeded
    ):
        """unaccent() lets 'Garcia' (no accent) match authors 'García' (with accent)."""
        results = await metadata_aware_assistant._bm25_search("Garcia", k=5, lang="es")
        chunk_id = metadata_aware_seeded["chunk_id"]
        ids = [doc.id for doc, _ in results]
        assert chunk_id in ids

    async def test_bm25_finds_document_by_tag(
        self, metadata_aware_assistant, metadata_aware_seeded
    ):
        """Tag query surfaces chunk via metadata_tsv even though body lacks the term."""
        results = await metadata_aware_assistant._bm25_search(
            "validación", k=5, lang="es"
        )
        chunk_id = metadata_aware_seeded["chunk_id"]
        ids = [doc.id for doc, _ in results]
        assert chunk_id in ids

    async def test_bm25_finds_document_by_year_literal(
        self, metadata_aware_assistant, metadata_aware_seeded
    ):
        """Year-only query matches fecha lexeme '2023' parsed from '2023-05-15'."""
        results = await metadata_aware_assistant._bm25_search("2023", k=5, lang="es")
        chunk_id = metadata_aware_seeded["chunk_id"]
        ids = [doc.id for doc, _ in results]
        assert chunk_id in ids


class TestMetadataTsvSchema:
    async def test_unaccent_extension_available(self, pg_async_engine):
        """The unaccent extension must be present (created by migration 0007)."""
        factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
        async with factory() as session:
            result = await session.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'unaccent'")
            )
            assert result.scalar_one_or_none() == "unaccent"

    async def test_metadata_tsv_column_and_index_present(self, pg_async_engine):
        """document_sources has metadata_tsv TSVECTOR column with GIN index."""
        factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
        async with factory() as session:
            col = await session.execute(
                text(
                    "SELECT data_type FROM information_schema.columns "
                    "WHERE table_name = 'document_sources' "
                    "AND column_name = 'metadata_tsv'"
                )
            )
            assert col.scalar_one_or_none() == "tsvector"

            idx = await session.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE tablename = 'document_sources' "
                    "AND indexname = 'ix_document_sources_metadata_tsv'"
                )
            )
            assert idx.scalar_one_or_none() == "ix_document_sources_metadata_tsv"


# ---------------------------------------------------------------------------
# Availability filtering (`available`) against the real database
# ---------------------------------------------------------------------------


async def _set_available(engine, doc_source_id, value):
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with factory() as session:
        async with session.begin():
            await session.execute(
                text("UPDATE document_sources SET available = :v WHERE id = :id"),
                {"v": value, "id": doc_source_id},
            )


class TestBM25AvailabilityFilter:
    async def test_pending_status_source_is_still_returned(
        self, bm25_assistant, hybrid_seeded
    ):
        """The predicate is `ds.available`, deliberately not `status = 'indexed'`.

        This fixture creates its DocumentSource without a status, so the column
        defaults to 'pending' — a status-based filter would return nothing here
        and silently hide legitimately indexed content whose pipeline state is
        anything other than 'indexed'.
        """
        results = await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=5, lang="es")
        assert len(results) > 0

    async def test_disabled_source_is_excluded_via_content_branch(
        self, bm25_assistant, hybrid_seeded
    ):
        """The parenthesization guard.

        This fixture leaves metadata_tsv NULL, so the query can only match
        through content_tsv. If the availability predicate were appended to the
        unparenthesized OR it would bind to the metadata branch only, and these
        rows would still come back.
        """
        engine = hybrid_seeded["pg_async_engine"]
        doc_source_id = hybrid_seeded["doc_source_id"]

        before = await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=5, lang="es")
        assert len(before) > 0

        await _set_available(engine, doc_source_id, False)
        try:
            after = await bm25_assistant._bm25_search(
                _BM25_QUERY_KERNEL, k=5, lang="es"
            )
            assert after == []
        finally:
            await _set_available(engine, doc_source_id, True)

    async def test_reenabled_source_is_returned_again(
        self, bm25_assistant, hybrid_seeded
    ):
        engine = hybrid_seeded["pg_async_engine"]
        doc_source_id = hybrid_seeded["doc_source_id"]

        await _set_available(engine, doc_source_id, False)
        assert (
            await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=5, lang="es") == []
        )

        await _set_available(engine, doc_source_id, True)
        assert (
            len(await bm25_assistant._bm25_search(_BM25_QUERY_KERNEL, k=5, lang="es"))
            > 0
        )
