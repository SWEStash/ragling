"""
Integration tests: Indexing pipeline → real PostgreSQL + pgvector.

Tests the parts of IndexingService._handle_index() that test_indexing_pipeline.py
mocks out — specifically, the actual SQL interactions:
- DocumentSource upsert (INSERT + UPDATE)
- DocumentChunk bulk insert with to_tsvector()
- Content-hash change detection (skip on unchanged, re-index on change)
- Delete removes both DocumentChunk rows and pgvector embeddings
- After indexing, BM25 search finds the indexed content

All external I/O is mocked (CMS HTTP, Docling, generate_summary).
Only the database layer (IndexingService + PGVectorStore) is real.

Prerequisites: PostgreSQL + pgvector running at POSTGRES_TEST_* env vars.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from rag_api.models.db import (
    DocumentChunk,
    DocumentSource,
    EmbeddingModel,
    IndexingQueue,
)

pytestmark = pytest.mark.integration

# All test source_ids share this prefix so the safety-net sweep in
# cleanup_source can catch orphans even if a test crashes before registering.
_IDX_PREFIX = "test-idx-"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SPANISH_CONTENT = (
    "El kernel gaussiano mide la semejanza entre dos puntos del espacio. "
    "Su valor decae con el cuadrado de la distancia que los separa. "
    "Un ancho pequeño produce fronteras irregulares y uno grande las suaviza. "
    "El kernel se elige junto con la penalización mediante validación cruzada."
)

_SPANISH_CONTENT_UPDATED = (
    "La softmax convierte un vector de puntajes en probabilidades. "
    "Se usa en la última capa de un clasificador con varias clases. "
    "Sus salidas son positivas y suman uno. "
    "Una temperatura alta reparte más la probabilidad entre las clases."
)

_CMS_RESPONSE = {
    "sources": ["http://localhost:1400/uploads/test_doc.pdf"],
    "metadata": {
        "documentId": "test-doc-001",
        "titulo": "Model Basics",
        "descripcion": "Descripción de las neural networks",
        "fecha": "2024-03-15",
        "autores": "Test Autor",
        "etiquetas": "redes, similitud",
    },
}


def _make_job(source_id: str = "cms-001", operation: str = "index") -> IndexingQueue:
    """Build an IndexingQueue instance (not persisted) for use in _handle_index tests."""
    return IndexingQueue(
        source_type="contents",
        source_id=source_id,
        language="es",
        operation=operation,
        attempts=1,
        document_source_id=None,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def indexing_db_session(pg_async_engine, create_custom_schema):
    """
    Per-test async session that COMMITS — required because IndexingService
    calls db.commit() internally and the vector store uses a separate connection.

    Cleanup is explicit: each test deletes its own rows in teardown via
    the returned cleanup registry.

    The session is explicitly closed before teardown so that cleanup_source
    can acquire locks on rows committed by this session.
    """
    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    async with factory() as session:
        yield session


@pytest.fixture
async def indexing_vector_store(pg_engine_v2, mock_embedding_model):
    """
    Real PGVectorStore connected to the test database (v2 API).
    Rows are cleaned up surgically by cleanup_source in teardown.
    """
    from langchain_postgres import PGVectorStore

    return await PGVectorStore.create(
        pg_engine_v2, mock_embedding_model, "rag_int_test"
    )


@pytest.fixture
async def cleanup_source(pg_async_engine, indexing_db_session):
    """
    Tracks (source_type, source_id) pairs registered before test data is created.
    Teardown deletes DocumentChunk rows, their rag_int_test (pgvector)
    counterparts by langchain_id, and DocumentSource rows — all in a single
    atomic async transaction.

    Depends on indexing_db_session so it is available for closing before
    cleanup runs — avoids row-lock deadlocks between the test session and
    the cleanup session.

    Safety net: also sweeps any DocumentSource rows whose source_id starts
    with _IDX_PREFIX, catching orphans left by crashed tests.
    """
    tracked: list[tuple[str, str]] = []
    yield tracked

    # Close the test session first so its connection releases any row locks
    await indexing_db_session.close()

    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)

    async with factory() as session:
        async with session.begin():
            # Collect DocumentSource IDs from explicit tracking
            ds_ids: set[int] = set()
            for source_type, source_id in tracked:
                result = await session.execute(
                    select(DocumentSource.id).where(
                        DocumentSource.source_type == source_type,
                        DocumentSource.source_id == source_id,
                    )
                )
                ds_ids.update(result.scalars().all())

            # Safety-net sweep: catch any orphans with the test prefix
            sweep = await session.execute(
                select(DocumentSource.id).where(
                    DocumentSource.source_id.like(f"{_IDX_PREFIX}%")
                )
            )
            ds_ids.update(sweep.scalars().all())

            # Collect chunk langchain_ids, then delete chunks + sources
            all_chunk_ids: list[str] = []
            for ds_id in ds_ids:
                chunk_result = await session.execute(
                    select(DocumentChunk.id).where(
                        DocumentChunk.document_source_id == ds_id
                    )
                )
                all_chunk_ids.extend(str(cid) for cid in chunk_result.scalars().all())
                await session.execute(
                    delete(DocumentChunk).where(
                        DocumentChunk.document_source_id == ds_id
                    )
                )
                await session.execute(
                    delete(DocumentSource).where(DocumentSource.id == ds_id)
                )

            # Delete pgvector rows in the same transaction (raw SQL)
            for cid in all_chunk_ids:
                await session.execute(
                    text("DELETE FROM rag_int_test WHERE langchain_id::text = :id"),
                    {"id": cid},
                )


@pytest.fixture
async def embedding_model_row(pg_async_engine, create_custom_schema):
    """
    Ensure exactly one active EmbeddingModel row exists.
    Yields the model; deletes it in teardown unless it already existed.
    """
    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)
    inserted = False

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
                inserted = True
            model_id = model.id

    yield model_id

    if inserted:
        async with factory() as session:
            async with session.begin():
                await session.execute(
                    delete(EmbeddingModel).where(EmbeddingModel.id == model_id)
                )


@pytest.fixture
def indexing_service(
    indexing_db_session,
    indexing_vector_store,
    settings,
):
    """IndexingService wired to real DB + real vector store + test settings."""
    from rag_api.services.indexing import IndexingService

    return IndexingService(
        db=indexing_db_session,
        vector_store=indexing_vector_store,
        settings=settings,
    )


# ---------------------------------------------------------------------------
# 1. TestDocumentSourceUpsert
# ---------------------------------------------------------------------------


class TestDocumentSourceUpsert:
    """_handle_index creates/updates a DocumentSource row."""

    async def test_index_creates_document_source_row(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        cleanup_source,
    ):
        """After indexing, a DocumentSource row exists for the source_id."""
        source_id = f"{_IDX_PREFIX}upsert-001"
        cleanup_source.append(("contents", source_id))

        job = _make_job(source_id=source_id)

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_CMS_RESPONSE),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT,
                            metadata={
                                "source_url": "http://localhost:1400/uploads/test.pdf"
                            },
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="Test summary."),
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(
                DocumentSource.source_id == source_id,
                DocumentSource.source_type == "contents",
            )
        )
        doc_source = result.scalar_one_or_none()

        assert doc_source is not None
        assert doc_source.title == "Model Basics"
        assert doc_source.status == "indexed"
        assert doc_source.content_hash is not None
        assert doc_source.chunk_count > 0

    async def test_reindex_updates_existing_document_source(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        cleanup_source,
    ):
        """
        Calling _handle_index twice with different content updates the DocumentSource
        (title, content_hash, chunk_count) without creating a duplicate row.
        """
        source_id = f"{_IDX_PREFIX}reindex-002"
        cleanup_source.append(("contents", source_id))

        job = _make_job(source_id=source_id)

        first_response = {
            **_CMS_RESPONSE,
            "metadata": {**_CMS_RESPONSE["metadata"], "titulo": "Primera Versión"},
        }
        second_response = {
            **_CMS_RESPONSE,
            "metadata": {**_CMS_RESPONSE["metadata"], "titulo": "Segunda Versión"},
        }

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=first_response),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT,
                            metadata={
                                "source_url": "http://localhost:1400/uploads/test.pdf"
                            },
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        # Re-index with different content
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=second_response),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT_UPDATED,
                            metadata={
                                "source_url": "http://localhost:1400/uploads/test.pdf"
                            },
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(
                DocumentSource.source_id == source_id,
                DocumentSource.source_type == "contents",
            )
        )
        rows = result.scalars().all()

        assert len(rows) == 1, f"Expected 1 row, got {len(rows)}"
        assert rows[0].title == "Segunda Versión"
        assert rows[0].status == "indexed"

    async def test_content_hash_skip_when_unchanged(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        indexing_vector_store,
        cleanup_source,
    ):
        """
        Second call with identical content skips re-embedding.
        The DocumentSource is updated (last_indexed_at) but chunk_count is unchanged.
        """
        source_id = f"{_IDX_PREFIX}hash-003"
        cleanup_source.append(("contents", source_id))

        job = _make_job(source_id=source_id)

        mocked_load = AsyncMock(
            return_value=[
                Document(
                    page_content=_SPANISH_CONTENT,
                    metadata={"source_url": "http://localhost:1400/uploads/test.pdf"},
                )
            ]
        )

        # Track how many times aadd_documents is called
        add_docs_call_count = [0]
        original_aadd = indexing_vector_store.aadd_documents

        async def counting_aadd(*args, **kwargs):
            add_docs_call_count[0] += 1
            return await original_aadd(*args, **kwargs)

        indexing_vector_store.aadd_documents = counting_aadd

        for _ in range(2):
            with (
                patch(
                    "rag_api.services.indexing.fetch_cms_content",
                    AsyncMock(return_value=_CMS_RESPONSE),
                ),
                patch("rag_api.services.indexing._load_source", mocked_load),
                patch(
                    "rag_api.services.indexing.generate_summary",
                    AsyncMock(return_value=""),
                ),
                patch(
                    "rag_api.services.indexing.IndexingService._update_cms_post_index",
                    AsyncMock(),
                ),
            ):
                await indexing_service._handle_index(job)

        indexing_vector_store.aadd_documents = original_aadd

        result = await indexing_db_session.execute(
            select(DocumentSource).where(
                DocumentSource.source_id == source_id,
                DocumentSource.source_type == "contents",
            )
        )
        doc_source = result.scalar_one_or_none()

        assert doc_source is not None
        # aadd_documents should have been called only once (skip on second call)
        assert add_docs_call_count[0] == 1, (
            f"Expected aadd_documents called once (content unchanged), "
            f"got {add_docs_call_count[0]}"
        )


# ---------------------------------------------------------------------------
# 2. TestDocumentChunkPersistence
# ---------------------------------------------------------------------------


class TestDocumentChunkPersistence:
    """document_chunks rows are created, have content_tsv, and can be deleted."""

    async def test_index_populates_document_chunks_table(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        cleanup_source,
    ):
        """After indexing, document_chunks rows exist for the indexed document."""
        source_id = f"{_IDX_PREFIX}persist-001"
        cleanup_source.append(("contents", source_id))

        job = _make_job(source_id=source_id)

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_CMS_RESPONSE),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT,
                            metadata={
                                "source_url": "http://localhost:1400/uploads/test.pdf"
                            },
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one_or_none()

        chunk_result = await indexing_db_session.execute(
            select(DocumentChunk).where(
                DocumentChunk.document_source_id == doc_source.id
            )
        )
        chunks = chunk_result.scalars().all()

        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.document_source_id == doc_source.id
            assert chunk.chunk_index >= 0

    async def test_chunks_have_content_tsv_populated(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        cleanup_source,
    ):
        """
        content_tsv is populated via to_tsvector('spanish', ...) — verified by
        running a FTS query that must find the chunk.
        """
        source_id = f"{_IDX_PREFIX}tsv-002"
        cleanup_source.append(("contents", source_id))

        job = _make_job(source_id=source_id)

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_CMS_RESPONSE),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT,
                            metadata={
                                "source_url": "http://localhost:1400/uploads/test.pdf"
                            },
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one_or_none()

        # FTS query: 'kernel' should match because _SPANISH_CONTENT contains it
        fts_result = await indexing_db_session.execute(
            text(
                "SELECT COUNT(*) FROM document_chunks "
                "WHERE document_source_id = :sid "
                "AND content_tsv @@ plainto_tsquery('spanish', 'kernel')"
            ).bindparams(sid=doc_source.id)
        )
        count = fts_result.scalar()

        assert count > 0, "content_tsv FTS query for 'kernel' returned 0 results"

    async def test_delete_removes_document_chunks(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        cleanup_source,
    ):
        """
        After _handle_delete, all document_chunks for the document are removed
        and the DocumentSource status changes to 'archived'.
        """
        source_id = f"{_IDX_PREFIX}delete-003"
        cleanup_source.append(("contents", source_id))

        index_job = _make_job(source_id=source_id, operation="index")
        delete_job = _make_job(source_id=source_id, operation="delete")

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_CMS_RESPONSE),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT,
                            metadata={
                                "source_url": "http://localhost:1400/uploads/test.pdf"
                            },
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(index_job)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one_or_none()
        assert doc_source is not None

        await indexing_service._handle_delete(delete_job)
        await indexing_db_session.commit()

        chunk_result = await indexing_db_session.execute(
            select(DocumentChunk).where(
                DocumentChunk.document_source_id == doc_source.id
            )
        )
        chunks_after = chunk_result.scalars().all()

        await indexing_db_session.refresh(doc_source)

        assert len(chunks_after) == 0, (
            f"Expected 0 chunks after delete, got {len(chunks_after)}"
        )
        assert doc_source.status == "archived"

    async def test_reindex_replaces_old_chunks(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        cleanup_source,
    ):
        """
        Re-indexing with new content removes old document_chunks and inserts fresh ones.
        The total chunk count may change; old chunk IDs are gone.
        """
        source_id = f"{_IDX_PREFIX}replace-004"
        cleanup_source.append(("contents", source_id))

        job = _make_job(source_id=source_id)

        first_mock = AsyncMock(
            return_value=[
                Document(
                    page_content=_SPANISH_CONTENT,
                    metadata={"source_url": "http://localhost:1400/uploads/test.pdf"},
                )
            ]
        )
        second_mock = AsyncMock(
            return_value=[
                Document(
                    page_content=_SPANISH_CONTENT_UPDATED,
                    metadata={"source_url": "http://localhost:1400/uploads/test.pdf"},
                )
            ]
        )

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_CMS_RESPONSE),
            ),
            patch("rag_api.services.indexing._load_source", first_mock),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one_or_none()
        chunk_result = await indexing_db_session.execute(
            select(DocumentChunk.id).where(
                DocumentChunk.document_source_id == doc_source.id
            )
        )
        first_chunk_ids = set(chunk_result.scalars().all())

        # Re-index with different content
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_CMS_RESPONSE),
            ),
            patch("rag_api.services.indexing._load_source", second_mock),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        chunk_result2 = await indexing_db_session.execute(
            select(DocumentChunk.id).where(
                DocumentChunk.document_source_id == doc_source.id
            )
        )
        second_chunk_ids = set(chunk_result2.scalars().all())

        assert len(second_chunk_ids) > 0, "Expected chunks after re-index"
        assert first_chunk_ids.isdisjoint(second_chunk_ids), (
            "Old chunk IDs should be replaced by new ones after re-index"
        )


# ---------------------------------------------------------------------------
# 3. TestFullIndexCycle
# ---------------------------------------------------------------------------


class TestFullIndexCycle:
    """End-to-end: index → search → delete cycle with real DB + pgvector."""

    async def test_index_then_fts_search_finds_content(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        cleanup_source,
    ):
        """
        After indexing, a PostgreSQL FTS query on document_chunks using a term
        from the indexed content returns at least one result.
        """
        source_id = f"{_IDX_PREFIX}cycle-001"
        cleanup_source.append(("contents", source_id))

        job = _make_job(source_id=source_id)

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_CMS_RESPONSE),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT,
                            metadata={
                                "source_url": "http://localhost:1400/uploads/test.pdf"
                            },
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one_or_none()

        # Run a FTS query on the committed chunks — "kernel" is in _SPANISH_CONTENT
        fts_result = await indexing_db_session.execute(
            text(
                "SELECT COUNT(*) FROM document_chunks dc "
                "WHERE dc.document_source_id = :sid "
                "AND dc.content_tsv @@ websearch_to_tsquery('spanish', 'kernel gaussiano')"
            ).bindparams(sid=doc_source.id)
        )
        count = fts_result.scalar()

        assert count > 0, "FTS query 'kernel gaussiano' found 0 chunks after indexing"

    async def test_delete_removes_from_both_stores(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        indexing_vector_store,
        pg_sync_engine,
        cleanup_source,
    ):
        """
        After _handle_delete: document_chunks are gone AND rag_int_test
        (pgvector) no longer contains the indexed chunks.
        """
        from sqlalchemy import text as sql_text

        source_id = f"{_IDX_PREFIX}cycle-del-002"
        cleanup_source.append(("contents", source_id))

        index_job = _make_job(source_id=source_id, operation="index")
        delete_job = _make_job(source_id=source_id, operation="delete")

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_CMS_RESPONSE),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT,
                            metadata={
                                "source_url": "http://localhost:1400/uploads/test.pdf"
                            },
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(index_job)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one_or_none()
        assert doc_source is not None

        # Record chunk IDs before delete
        chunk_result = await indexing_db_session.execute(
            select(DocumentChunk.id).where(
                DocumentChunk.document_source_id == doc_source.id
            )
        )
        chunk_ids = chunk_result.scalars().all()
        assert len(chunk_ids) > 0

        # Perform delete
        await indexing_service._handle_delete(delete_job)
        await indexing_db_session.commit()

        # document_chunks should be empty
        remaining_chunks = await indexing_db_session.execute(
            select(DocumentChunk).where(
                DocumentChunk.document_source_id == doc_source.id
            )
        )

        # rag_int_test should not contain the old chunk IDs
        with pg_sync_engine.connect() as conn:
            for chunk_id in chunk_ids:
                row = conn.execute(
                    sql_text(
                        "SELECT 1 FROM rag_int_test WHERE langchain_id::text = :cid"
                    ).bindparams(cid=str(chunk_id))
                ).fetchone()
                assert row is None, (
                    f"chunk_id {chunk_id} still present in rag_int_test after delete"
                )

        assert len(remaining_chunks.scalars().all()) == 0
