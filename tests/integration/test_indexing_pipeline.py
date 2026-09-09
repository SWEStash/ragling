"""
Integration tests for the indexing pipeline — OCR routing and job processing.

These tests exercise IndexingService end-to-end with:
- Mocked HTTP (CMS + file downloads)
- Mocked DoclingLoader / DocumentConverter (no real Tesseract binary needed)
- Mock SQLAlchemy DB session
- Mock PGVector store

Focus areas:
- OCR is activated exactly when a source URL has an image extension
- Mixed-source jobs (image + document) route each file correctly
- Full job lifecycle: _handle_index completes, status → "completed"
- _load_source, _load_cms_file, _load_compressed honour the OCR flag
  across the whole pipeline, not just at the helper level
"""

import zipfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from langchain_core.documents import Document

_SAMPLES_DIR = Path(__file__).parent.parent / "samples" / "generated"

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Shared helpers (mirror tests/unit/test_indexing.py style)
# ---------------------------------------------------------------------------


def _make_settings():
    from rag_api.config import Settings

    return Settings()


def _make_mock_db():
    db = AsyncMock()
    db.add = MagicMock()
    db.flush = AsyncMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()
    db.get = AsyncMock()
    no_result = MagicMock()
    no_result.scalar_one_or_none.return_value = None
    no_result.scalars.return_value.all.return_value = []
    # `.first()` must be configured too: the DocumentSource lookups in
    # _handle_index and _handle_delete use it, and an unconfigured MagicMock
    # returns a truthy stub — the code then treats a non-existent source as
    # found and never inserts one.
    no_result.scalars.return_value.first.return_value = None
    db.execute = AsyncMock(return_value=no_result)
    return db


def _make_mock_vector_store():
    store = AsyncMock()
    store.aadd_documents = AsyncMock(return_value=[str(uuid4())])
    store.adelete = AsyncMock()
    # get_table_name is sync — MagicMock avoids coroutine leaking into ORM attributes
    store.get_table_name = MagicMock(return_value="test_embeddings")
    return store


def _make_indexing_service(db=None, vector_store=None, settings=None):
    from rag_api.services.indexing import IndexingService

    return IndexingService(
        db=db or _make_mock_db(),
        vector_store=vector_store or _make_mock_vector_store(),
        settings=settings or _make_settings(),
    )


def _make_job(
    operation="index", source_type="contents", source_id="doc-123", language="es"
):
    from rag_api.models.db import IndexingQueue

    job = IndexingQueue(
        source_type=source_type,
        source_id=source_id,
        language=language,
        operation=operation,
        status="processing",
        attempts=1,
        max_attempts=3,
        priority=0,
    )
    job.id = uuid4()
    job.document_source_id = None
    job.error_message = None
    job.scheduled_at = datetime.now(timezone.utc)
    return job


def _make_cms_result(sources=None, doc_id="doc-abc"):
    return {
        "sources": sources if sources is not None else ["https://example.com/doc.pdf"],
        "metadata": {
            "documentId": doc_id,
            "titulo": "Documento de prueba",
            "descripcion": "Prueba",
            "fecha": "2024-01-01",
            "autores": "Autor",
            "etiquetas": "test",
        },
    }


def _make_doc(text="Test text to index."):
    return Document(page_content=text, metadata={"source_url": "http://example.com"})


# ---------------------------------------------------------------------------
# 1. OCR flag propagation through the full _load_source → _load_with_docling
#    chain when called inside _handle_index
# ---------------------------------------------------------------------------


class TestOcrFlagPropagationInHandleIndex:
    """
    Verify that when _handle_index loads image sources the OCR-enabled path
    is exercised, and when it loads document sources OCR stays off.
    These tests patch _load_with_docling to capture the enable_ocr kwarg.
    """

    async def test_image_source_uses_ocr_in_full_pipeline(self):
        """
        A CMS entry whose only source is an image URL should result in
        _load_with_docling being called with enable_ocr=True.
        """
        image_url = "http://localhost:1400/uploads/scan.jpg"
        cms = _make_cms_result(sources=[image_url])

        # Track all calls to _load_with_docling
        ocr_calls = []

        async def _mock_load_with_docling(path_or_url, enable_ocr=False):
            ocr_calls.append({"path": path_or_url, "enable_ocr": enable_ocr})
            return [_make_doc("texto extraído de imagen")]

        # _load_cms_file downloads then calls _load_with_docling internally
        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"\xff\xd8\xff fake jpeg"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def put(self, *a, **kw):
                r = MagicMock(); r.raise_for_status = MagicMock(); return r
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        mock_client = FakeClient()

        db = _make_mock_db()
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None
        job = _make_job()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                side_effect=_mock_load_with_docling,
            ),
        ):
            await svc._handle_index(job)

        assert len(ocr_calls) == 1
        assert ocr_calls[0]["enable_ocr"] is True

    async def test_document_source_does_not_use_ocr_in_full_pipeline(self):
        """
        A CMS entry with a PDF URL should call _load_with_docling with
        enable_ocr=False.
        """
        pdf_url = "http://localhost:1400/uploads/document.pdf"
        cms = _make_cms_result(sources=[pdf_url])

        ocr_calls = []

        async def _mock_load_with_docling(path_or_url, enable_ocr=False):
            ocr_calls.append({"path": path_or_url, "enable_ocr": enable_ocr})
            return [_make_doc("texto del PDF")]

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"%PDF-1.4 content"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def put(self, *a, **kw):
                r = MagicMock(); r.raise_for_status = MagicMock(); return r
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        mock_client = FakeClient()

        db = _make_mock_db()
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None
        job = _make_job()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                side_effect=_mock_load_with_docling,
            ),
        ):
            await svc._handle_index(job)

        assert len(ocr_calls) == 1
        assert ocr_calls[0]["enable_ocr"] is False

    async def test_mixed_sources_route_ocr_per_file(self):
        """
        A CMS entry with both a PDF and an image source should call
        _load_with_docling twice: once without OCR (PDF) and once with OCR (image).
        """
        pdf_url = "http://localhost:1400/uploads/guide.pdf"
        img_url = "http://localhost:1400/uploads/diagram.png"
        cms = _make_cms_result(sources=[pdf_url, img_url])

        ocr_calls = []

        async def _mock_load_with_docling(path_or_url, enable_ocr=False):
            ocr_calls.append({"path": path_or_url, "enable_ocr": enable_ocr})
            return [_make_doc(f"content de {path_or_url}")]

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"fake content"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def put(self, *a, **kw):
                r = MagicMock(); r.raise_for_status = MagicMock(); return r
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        mock_client = FakeClient()

        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4()), str(uuid4())])
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None
        job = _make_job()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                side_effect=_mock_load_with_docling,
            ),
        ):
            await svc._handle_index(job)

        assert len(ocr_calls) == 2

        # Find each call by which temp-file suffix was requested
        pdf_call = next((c for c in ocr_calls if "file.pdf" in c["path"]), None)
        png_call = next((c for c in ocr_calls if "file.png" in c["path"]), None)

        assert pdf_call is not None and pdf_call["enable_ocr"] is False
        assert png_call is not None and png_call["enable_ocr"] is True


# ---------------------------------------------------------------------------
# 2. OCR-enabled DoclingLoader receives a DocumentConverter
# ---------------------------------------------------------------------------


class TestOcrConverterConfiguration:
    """
    Verify that DocumentConverter + PdfPipelineOptions + TesseractCliOcrOptions
    are wired correctly when _load_with_docling is called with enable_ocr=True.

    _load_with_docling uses DocumentConverter directly (no DoclingLoader).
    Imports happen inside a nested _load() function, so patches target the
    docling package directly.
    """

    async def test_converter_is_created_with_tesseract_options(self):
        from rag_api.services.indexing import _load_with_docling

        mock_result = MagicMock()
        mock_result.document.export_to_markdown.return_value = "OCR text"
        mock_converter_cls = MagicMock()
        mock_converter_cls.return_value.convert.return_value = mock_result
        mock_tesseract_cls = MagicMock(return_value=MagicMock())

        with (
            patch(
                "docling.document_converter.DocumentConverter",
                mock_converter_cls,
            ),
            patch(
                "docling.datamodel.pipeline_options.TesseractCliOcrOptions",
                mock_tesseract_cls,
            ),
        ):
            await _load_with_docling("/tmp/scan.tiff", enable_ocr=True)

        # Converter instantiated with format_options containing OCR pipeline
        mock_converter_cls.assert_called_once()
        call_kwargs = mock_converter_cls.call_args[1]
        assert "format_options" in call_kwargs
        # Tesseract configured with spa + eng
        mock_tesseract_cls.assert_called_once_with(lang=["spa", "eng"])

    async def test_ocr_disabled_does_not_set_tesseract_options(self):
        """When enable_ocr=False, TesseractCliOcrOptions is never instantiated."""
        from rag_api.services.indexing import _load_with_docling

        mock_result = MagicMock()
        mock_result.document.export_to_markdown.return_value = "Non-OCR text"
        mock_converter_cls = MagicMock()
        mock_converter_cls.return_value.convert.return_value = mock_result
        mock_tesseract_cls = MagicMock(return_value=MagicMock())

        with (
            patch(
                "docling.document_converter.DocumentConverter",
                mock_converter_cls,
            ),
            patch(
                "docling.datamodel.pipeline_options.TesseractCliOcrOptions",
                mock_tesseract_cls,
            ),
        ):
            await _load_with_docling("/tmp/document.docx", enable_ocr=False)

        # Converter is always created, but TesseractCliOcrOptions should not be called
        mock_converter_cls.assert_called_once()
        mock_tesseract_cls.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Archive (ZIP) with mixed file types
# ---------------------------------------------------------------------------


class TestArchiveOcrRouting:
    """
    Verify that _load_compressed correctly routes OCR based on each
    extracted file's extension, not the archive's extension.
    """

    def _make_streaming_mock(self, raw_bytes: bytes):
        async def _aiter_bytes(chunk_size=65536):
            yield raw_bytes

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_bytes = _aiter_bytes
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_client = AsyncMock()
        mock_client.stream = MagicMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    async def test_zip_with_pdf_and_image_routes_ocr_per_file(self, tmp_path):
        """PDF in zip → OCR off; PNG in zip → OCR on."""
        from rag_api.services.indexing import _load_compressed

        (tmp_path / "report.pdf").write_bytes(b"%PDF fake")
        (tmp_path / "scan.png").write_bytes(b"\x89PNG fake")
        zip_path = tmp_path / "bundle.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(tmp_path / "report.pdf", arcname="report.pdf")
            zf.write(tmp_path / "scan.png", arcname="scan.png")

        ocr_calls = []

        async def _capture_docling(path_or_url, enable_ocr=False):
            ocr_calls.append({"path": path_or_url, "enable_ocr": enable_ocr})
            return [Document(page_content="content", metadata={})]

        mock_client = self._make_streaming_mock(zip_path.read_bytes())

        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                side_effect=_capture_docling,
            ),
        ):
            docs = await _load_compressed(
                "http://localhost:1400/uploads/bundle.zip",
                "test-token",
                _make_settings(),
            )

        assert len(docs) == 2
        pdf_call = next((c for c in ocr_calls if c["path"].endswith(".pdf")), None)
        png_call = next((c for c in ocr_calls if c["path"].endswith(".png")), None)

        assert pdf_call is not None and pdf_call["enable_ocr"] is False
        assert png_call is not None and png_call["enable_ocr"] is True

    async def test_zip_with_only_images_all_get_ocr(self, tmp_path):
        """All files in a zip that are images should get enable_ocr=True."""
        from rag_api.services.indexing import _load_compressed

        for name in ("a.jpg", "b.tiff"):
            (tmp_path / name).write_bytes(b"fake image")

        zip_path = tmp_path / "images.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for name in ("a.jpg", "b.tiff"):
                zf.write(tmp_path / name, arcname=name)

        ocr_flags = []

        async def _capture(path_or_url, enable_ocr=False):
            ocr_flags.append(enable_ocr)
            return [Document(page_content="img", metadata={})]

        mock_client = self._make_streaming_mock(zip_path.read_bytes())

        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch("rag_api.services.indexing._load_with_docling", side_effect=_capture),
        ):
            await _load_compressed(
                "http://localhost:1400/uploads/images.zip", "tok", _make_settings()
            )

        assert all(flag is True for flag in ocr_flags)


# ---------------------------------------------------------------------------
# 4. Full job lifecycle with OCR source
# ---------------------------------------------------------------------------


class TestFullJobLifecycleWithImageSource:
    """
    Verify that process_job completes successfully end-to-end when the
    CMS entry has an image source and OCR is enabled.
    """

    async def test_process_job_completes_with_image_source(self):
        """process_job should set status=completed for an image-sourced entry."""
        image_url = "http://localhost:1400/uploads/flyer.jpg"
        cms = _make_cms_result(sources=[image_url], doc_id="img-doc-1")

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"\xff\xd8\xff fake jpeg"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        mock_client = FakeClient()

        db = _make_mock_db()
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None
        job = _make_job()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(return_value=[_make_doc()]),
            ),
            # Post-index summary generation uses the LLM — skip it
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="Summary generated."),
            ),
            patch.object(svc, "_update_cms_post_index", AsyncMock()),
        ):
            await svc.process_job(job)

        assert job.status == "completed"
        assert job.error_message is None

    async def test_image_indexing_calls_vector_store_aadd_documents(self):
        """Chunks from an image source must be stored in the vector store."""
        image_url = "http://localhost:1400/uploads/photo.png"
        cms = _make_cms_result(sources=[image_url])

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"\x89PNG fake"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        mock_client = FakeClient()

        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None
        job = _make_job()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(return_value=[_make_doc()]),
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value=""),
            ),
            patch.object(svc, "_update_cms_post_index", AsyncMock()),
        ):
            await svc._handle_index(job)

        vs.aadd_documents.assert_called_once()


# ---------------------------------------------------------------------------
# 5. Real sample file bytes through loading helpers
# ---------------------------------------------------------------------------


class TestRealSampleFiles:
    """
    Feed actual generated file bytes through the service's loading helpers.
    DB and pgvector are mocked; Docling runs for real on TXT/HTML/ZIP/PPTX/DOCX inner files.
    PNG test mocks _load_with_docling to verify the enable_ocr=True flag.
    """

    async def test_md_file_loads_with_anchor_phrase(self):
        """mlops_lifecycle_small.md → ≥1 Document; text contains a BM25 anchor phrase.

        Note: Docling does not support plain .txt files (raises ConversionError).
        Markdown (.md) is supported and used here instead.
        """
        from rag_api.services.indexing import _load_with_docling
        from tests.samples.content import mlops_lifecycle

        md_path = str(_SAMPLES_DIR / "mlops_lifecycle_small.md")
        docs = await _load_with_docling(md_path)

        assert len(docs) >= 1, "Expected at least one Document from mlops_lifecycle_small.md"
        all_text = " ".join(d.page_content for d in docs)
        assert any(phrase in all_text for phrase in mlops_lifecycle.BM25_ANCHOR_PHRASES), (
            f"Expected one of {mlops_lifecycle.BM25_ANCHOR_PHRASES} in extracted text. "
            f"Got: {all_text[:300]!r}"
        )

    async def test_html_file_loads_with_anchor_phrase(self):
        """gradient_descent_small.html → ≥1 Document; text contains a gradient_descent anchor."""
        from rag_api.services.indexing import _load_with_docling
        from tests.samples.content import gradient_descent

        html_path = str(_SAMPLES_DIR / "gradient_descent_small.html")
        docs = await _load_with_docling(html_path)

        assert len(docs) >= 1, (
            "Expected at least one Document from gradient_descent_small.html"
        )
        all_text = " ".join(d.page_content for d in docs)
        assert any(phrase in all_text for phrase in gradient_descent.BM25_ANCHOR_PHRASES), (
            f"Expected one of {gradient_descent.BM25_ANCHOR_PHRASES} in extracted text. "
            f"Got: {all_text[:300]!r}"
        )

    async def test_zip_extracts_multiple_documents(self):
        """ensemble_methods_small.zip → ≥1 Document; text contains ensemble_methods anchor.

        The ZIP contains a .txt file and a .md file. Docling skips .txt (format not
        supported), so only the .md file produces Documents. The assertion is ≥1.
        """
        from rag_api.services.indexing import _load_compressed
        from tests.samples.content import ensemble_methods

        zip_bytes = (_SAMPLES_DIR / "ensemble_methods_small.zip").read_bytes()

        async def _aiter_bytes(chunk_size=65536):
            yield zip_bytes

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_bytes = _aiter_bytes
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_client = AsyncMock()
        mock_client.stream = MagicMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
        ):
            docs = await _load_compressed(
                "http://example.com/ensemble_methods_small.zip",
                "test-token",
                _make_settings(),
            )

        assert len(docs) >= 1, (
            f"Expected ≥1 Document from ensemble_methods_small.zip (.md inner file), got {len(docs)}"
        )
        all_text = " ".join(d.page_content for d in docs)
        assert any(
            phrase in all_text for phrase in ensemble_methods.BM25_ANCHOR_PHRASES
        ), (
            f"Expected one of {ensemble_methods.BM25_ANCHOR_PHRASES} in ZIP content. "
            f"Got: {all_text[:300]!r}"
        )

    async def test_pptx_file_loads_with_content(self):
        """neural_architectures_small.pptx → ≥1 Document via Docling."""
        from rag_api.services.indexing import _load_with_docling
        from tests.samples.content import neural_architectures

        pptx_path = str(_SAMPLES_DIR / "neural_architectures_small.pptx")
        docs = await _load_with_docling(pptx_path)

        assert len(docs) >= 1, (
            "Expected at least one Document from neural_architectures_small.pptx"
        )
        all_text = " ".join(d.page_content for d in docs)
        assert any(phrase in all_text for phrase in neural_architectures.BM25_ANCHOR_PHRASES), (
            f"Expected one of {neural_architectures.BM25_ANCHOR_PHRASES} in extracted PPTX text. "
            f"Got: {all_text[:300]!r}"
        )

    async def test_docx_file_loads_with_content(self):
        """model_evaluation_small.docx → ≥1 Document via Docling."""
        from rag_api.services.indexing import _load_with_docling
        from tests.samples.content import model_evaluation

        docx_path = str(_SAMPLES_DIR / "model_evaluation_small.docx")
        docs = await _load_with_docling(docx_path)

        assert len(docs) >= 1, (
            "Expected at least one Document from model_evaluation_small.docx"
        )
        all_text = " ".join(d.page_content for d in docs)
        assert any(
            phrase in all_text for phrase in model_evaluation.BM25_ANCHOR_PHRASES
        ), (
            f"Expected one of {model_evaluation.BM25_ANCHOR_PHRASES} in extracted DOCX text. "
            f"Got: {all_text[:300]!r}"
        )

    @pytest.mark.slow
    async def test_png_ocr_enabled_flag_set(self):
        """bias_variance_small.png → _load_with_docling is called with enable_ocr=True."""
        png_bytes = (_SAMPLES_DIR / "bias_variance_small.png").read_bytes()

        ocr_flags: list[bool] = []

        async def _mock_load_with_docling(path_or_url, enable_ocr: bool = False):
            ocr_flags.append(enable_ocr)
            # Content must exceed INDEXING_MIN_CONTENT_CHARS (200) to pass _is_thin check
            return [
                _make_doc(
                    "Texto extraído de imagen PNG con content suficiente. " * 10
                )
            ]

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield png_bytes
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        mock_client = FakeClient()

        svc = _make_indexing_service()
        svc._active_embedding_model = None
        job = _make_job(source_id="bias_variance-png-001")

        cms = _make_cms_result(
            sources=["http://example.com/bias_variance_small.png"], doc_id="bias_variance-001"
        )

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                side_effect=_mock_load_with_docling,
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value=""),
            ),
            patch.object(svc, "_update_cms_post_index", AsyncMock()),
        ):
            await svc._handle_index(job)

        assert len(ocr_flags) == 1, "Expected exactly one call to _load_with_docling"
        assert ocr_flags[0] is True, "PNG source must trigger enable_ocr=True"


# ---------------------------------------------------------------------------
# Multi-locale support
# ---------------------------------------------------------------------------


class TestMultiLocaleIndexing:
    """
    Two jobs for the same source_id with different language values must each
    complete and produce separate DocumentSource rows.
    """

    async def test_two_locales_same_source_id_produce_separate_document_sources(self):
        from rag_api.models.db import DocumentSource

        # Content must exceed INDEXING_MIN_CONTENT_CHARS (200) to pass _is_thin check
        docs = [
            Document(
                page_content="Texto de prueba para indexación multilingüe. " * 10,
                metadata={"source_url": "http://example.com/doc.pdf"},
            )
        ]

        added_objects = []

        def _capture_add(obj):
            added_objects.append(obj)

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"%PDF-1.4 content"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        mock_client = FakeClient()

        for lang in ("es", "en"):
            db = _make_mock_db()
            db.add.side_effect = _capture_add
            vs = _make_mock_vector_store()
            vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])
            svc = _make_indexing_service(db=db, vector_store=vs)
            svc._active_embedding_model = None

            job = _make_job(source_id="shared-doc", language=lang)
            cms = _make_cms_result(
                sources=["http://example.com/doc.pdf"], doc_id="shared-doc"
            )

            with (
                patch(
                    "rag_api.services.indexing.fetch_cms_content",
                    AsyncMock(return_value=cms),
                ),
                patch(
                    "rag_api.services.indexing._load_with_docling",
                    AsyncMock(return_value=docs),
                ),
                patch(
                    "rag_api.services.indexing.httpx.AsyncClient",
                    return_value=mock_client,
                ),
                patch(
                    "rag_api.services.indexing.generate_summary",
                    AsyncMock(return_value=""),
                ),
                patch.object(svc, "_update_cms_post_index", AsyncMock()),
            ):
                await svc._handle_index(job)

        doc_sources = [o for o in added_objects if isinstance(o, DocumentSource)]
        assert len(doc_sources) == 2
        languages = {ds.language for ds in doc_sources}
        assert languages == {"es", "en"}
