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

Shared fixtures (indexing_db_session, indexing_vector_store, cleanup_source,
embedding_model_row, indexing_service) live in tests/integration/conftest.py.
"""

from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document
from sqlalchemy import select, text

from rag_api.models.db import (
    DocumentChunk,
    DocumentSource,
    IndexingQueue,
)

# Re-export the prefix so existing references within this file still work.
from tests.integration.conftest import _IDX_PREFIX

pytestmark = pytest.mark.integration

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


class TestMetadataTsvPopulation:
    """_handle_index populates metadata_tsv on DocumentSource with weighted FTS."""

    async def test_metadata_tsv_populated_after_indexing(
        self, indexing_service, indexing_db_session, embedding_model_row, cleanup_source
    ):
        """After indexing, document_sources.metadata_tsv is non-NULL and matches FTS queries."""
        source_id = f"{_IDX_PREFIX}meta-tsv-001"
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
                            metadata={"source_url": "http://localhost:1400/uploads/x.pdf"},
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="resumen"),
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        from sqlalchemy import text

        # 1. metadata_tsv is populated
        row = await indexing_db_session.execute(
            text(
                "SELECT metadata_tsv IS NOT NULL AS has_tsv "
                "FROM document_sources WHERE source_id = :sid"
            ),
            {"sid": source_id},
        )
        assert row.scalar_one() is True

        # 2. FTS query against metadata_tsv matches title/author/tag terms.
        #    _CMS_RESPONSE.metadata uses titulo="Model Basics",
        #    autores="Test Autor", etiquetas="redes, similitud".
        for term in ("redes", "autor", "modelo"):
            match = await indexing_db_session.execute(
                text(
                    "SELECT source_id FROM document_sources "
                    "WHERE source_id = :sid "
                    "AND metadata_tsv @@ websearch_to_tsquery('spanish', unaccent(:q))"
                ),
                {"sid": source_id, "q": term},
            )
            assert match.scalar_one_or_none() == source_id, (
                f"metadata_tsv should match '{term}'"
            )

    async def test_metadata_tsv_null_when_metadata_empty(
        self, indexing_service, indexing_db_session, embedding_model_row, cleanup_source
    ):
        """A document with no titulo/autores/etiquetas/fecha has NULL metadata_tsv."""
        source_id = f"{_IDX_PREFIX}meta-tsv-empty-001"
        cleanup_source.append(("contents", source_id))

        empty_response = {
            "sources": ["http://localhost:1400/uploads/x.pdf"],
            "metadata": {
                "documentId": "doc-empty",
                "titulo": "",
                "descripcion": "",
                "fecha": "",
                "autores": "",
                "etiquetas": "",
            },
        }
        job = _make_job(source_id=source_id)
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=empty_response),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(
                    return_value=[
                        Document(
                            page_content=_SPANISH_CONTENT,
                            metadata={"source_url": "http://localhost:1400/uploads/x.pdf"},
                        )
                    ]
                ),
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="resumen"),
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            await indexing_service._handle_index(job)

        from sqlalchemy import text

        row = await indexing_db_session.execute(
            text(
                "SELECT metadata_tsv FROM document_sources WHERE source_id = :sid"
            ),
            {"sid": source_id},
        )
        assert row.scalar_one() is None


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


class TestDisableIntegration:
    """Soft delete against the real database: hide, keep everything indexed."""

    _LOADED = [
        Document(
            page_content=_SPANISH_CONTENT,
            metadata={"source_url": "http://localhost:1400/uploads/test.pdf"},
        )
    ]

    def _patches(self, cms=None, docs=None):
        return (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms or _CMS_RESPONSE),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(return_value=docs or self._LOADED),
            ),
            patch(
                "rag_api.services.indexing.generate_summary", AsyncMock(return_value="")
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        )

    async def _index(self, svc, source_id, cms=None, docs=None):
        p1, p2, p3, p4 = self._patches(cms, docs)
        with p1, p2, p3, p4:
            await svc._handle_index(_make_job(source_id=source_id, operation="index"))

    async def test_disable_keeps_chunks_and_vectors(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        indexing_vector_store,
        cleanup_source,
    ):
        from sqlalchemy import text as sql_text

        source_id = f"{_IDX_PREFIX}dis-001"
        cleanup_source.append(("contents", source_id))
        await self._index(indexing_service, source_id)

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one()
        chunk_ids = (
            await indexing_db_session.execute(
                select(DocumentChunk.id).where(
                    DocumentChunk.document_source_id == doc_source.id
                )
            )
        ).scalars().all()
        assert len(chunk_ids) > 0

        await indexing_service._handle_disable(
            _make_job(source_id=source_id, operation="disable")
        )
        await indexing_db_session.commit()
        await indexing_db_session.refresh(doc_source)

        assert doc_source.available is False
        # Nothing was removed: this is the observable difference from a delete.
        assert doc_source.status == "indexed"
        assert doc_source.chunk_count == len(chunk_ids)
        remaining = (
            await indexing_db_session.execute(
                select(DocumentChunk).where(
                    DocumentChunk.document_source_id == doc_source.id
                )
            )
        ).scalars().all()
        assert len(remaining) == len(chunk_ids)

        vector_rows = await indexing_db_session.execute(
            sql_text(
                "SELECT count(*) FROM rag_int_test WHERE langchain_id::text = ANY(:ids)"
            ),
            {"ids": [str(c) for c in chunk_ids]},
        )
        assert vector_rows.scalar() == len(chunk_ids)

    async def test_disable_updates_all_null_language_duplicates(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        cleanup_source,
    ):
        """uq_document_sources_type_id_lang does not constrain NULL languages,
        so duplicates are possible — and content has no i18n, which makes NULL
        the normal case. Hiding only the newest row would leave the sibling's
        chunks joinable and still cited."""
        source_id = f"{_IDX_PREFIX}dis-002"
        cleanup_source.append(("contents", source_id))

        for _ in range(2):
            indexing_db_session.add(
                DocumentSource(
                    source_type="contents",
                    source_id=source_id,
                    language=None,
                    status="indexed",
                    available=True,
                    pgvector_table_name="rag_int_test",
                )
            )
        await indexing_db_session.commit()

        job = _make_job(source_id=source_id, operation="disable")
        job.language = None
        await indexing_service._handle_disable(job)
        await indexing_db_session.commit()

        rows = (
            await indexing_db_session.execute(
                select(DocumentSource).where(DocumentSource.source_id == source_id)
            )
        ).scalars().all()
        assert len(rows) == 2
        assert all(r.available is False for r in rows)

    async def test_disable_then_delete_removes_everything(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        indexing_vector_store,
        cleanup_source,
    ):
        source_id = f"{_IDX_PREFIX}dis-003"
        cleanup_source.append(("contents", source_id))
        await self._index(indexing_service, source_id)

        await indexing_service._handle_disable(
            _make_job(source_id=source_id, operation="disable")
        )
        await indexing_service._handle_delete(
            _make_job(source_id=source_id, operation="delete")
        )
        await indexing_db_session.commit()

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one()
        assert doc_source.status == "archived"
        assert doc_source.chunk_count == 0

    async def test_delete_then_disable_leaves_archived_untouched(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        indexing_vector_store,
        cleanup_source,
    ):
        """An archived source has no chunks; marking it unavailable would claim
        retained chunks that do not exist."""
        source_id = f"{_IDX_PREFIX}dis-004"
        cleanup_source.append(("contents", source_id))
        await self._index(indexing_service, source_id)

        await indexing_service._handle_delete(
            _make_job(source_id=source_id, operation="delete")
        )
        await indexing_service._handle_disable(
            _make_job(source_id=source_id, operation="disable")
        )
        await indexing_db_session.commit()

        result = await indexing_db_session.execute(
            select(DocumentSource).where(DocumentSource.source_id == source_id)
        )
        doc_source = result.scalar_one()
        assert doc_source.status == "archived"
        assert doc_source.available is True

    async def test_reenable_replaces_chunks_and_restores_availability(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        indexing_vector_store,
        cleanup_source,
    ):
        source_id = f"{_IDX_PREFIX}dis-005"
        cleanup_source.append(("contents", source_id))
        await self._index(indexing_service, source_id)

        doc_source = (
            await indexing_db_session.execute(
                select(DocumentSource).where(DocumentSource.source_id == source_id)
            )
        ).scalar_one()
        before = set(
            (
                await indexing_db_session.execute(
                    select(DocumentChunk.id).where(
                        DocumentChunk.document_source_id == doc_source.id
                    )
                )
            ).scalars().all()
        )

        await indexing_service._handle_disable(
            _make_job(source_id=source_id, operation="disable")
        )
        await indexing_db_session.commit()

        # Re-enable is a plain re-index: chunks are dropped and rebuilt.
        await self._index(indexing_service, source_id)
        await indexing_db_session.commit()
        await indexing_db_session.refresh(doc_source)

        after = set(
            (
                await indexing_db_session.execute(
                    select(DocumentChunk.id).where(
                        DocumentChunk.document_source_id == doc_source.id
                    )
                )
            ).scalars().all()
        )
        assert doc_source.available is True
        assert doc_source.status == "indexed"
        assert after and after != before

    async def test_content_changed_while_disabled_is_reindexed(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        indexing_vector_store,
        cleanup_source,
    ):
        """The reason re-enable is a re-index and not a flag flip."""
        source_id = f"{_IDX_PREFIX}dis-006"
        cleanup_source.append(("contents", source_id))
        await self._index(indexing_service, source_id)

        doc_source = (
            await indexing_db_session.execute(
                select(DocumentSource).where(DocumentSource.source_id == source_id)
            )
        ).scalar_one()
        original_hash = doc_source.content_hash

        await indexing_service._handle_disable(
            _make_job(source_id=source_id, operation="disable")
        )
        await indexing_db_session.commit()

        edited = [
            Document(
                page_content=_SPANISH_CONTENT_UPDATED,
                metadata={"source_url": "http://localhost:1400/uploads/test.pdf"},
            )
        ]
        await self._index(indexing_service, source_id, docs=edited)
        await indexing_db_session.commit()
        await indexing_db_session.refresh(doc_source)

        assert doc_source.content_hash != original_hash
        assert doc_source.available is True

    async def test_unavailable_entry_disables_instead_of_indexing(
        self,
        indexing_service,
        indexing_db_session,
        embedding_model_row,
        indexing_vector_store,
        cleanup_source,
    ):
        """Covers /enqueue and reindex_all.py, which never see a webhook."""
        source_id = f"{_IDX_PREFIX}dis-007"
        cleanup_source.append(("contents", source_id))
        await self._index(indexing_service, source_id)

        unavailable = {**_CMS_RESPONSE, "available": False}
        await self._index(indexing_service, source_id, cms=unavailable)
        await indexing_db_session.commit()

        doc_source = (
            await indexing_db_session.execute(
                select(DocumentSource).where(DocumentSource.source_id == source_id)
            )
        ).scalar_one()
        assert doc_source.available is False
        assert doc_source.chunk_count > 0
