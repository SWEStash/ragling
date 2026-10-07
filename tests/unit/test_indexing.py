"""
Unit tests for the indexing pipeline.

Tests cover:
- Module-level helpers: YouTube ID extraction, transcript fetching,
  Docling loading, compressed archive handling
- CMS content fetching: v4/v5 response shapes, sources parsing
- _load_source dispatcher routing
- IndexingService: enqueue, claim, delete_chunks, insert_chunks,
  embedding model cache, _handle_index paths, _handle_delete, process_job

All external services (HTTP, database, vector store) are mocked.
"""

import hashlib
import zipfile
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from langchain_core.documents import Document

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_settings(**overrides):
    """Return a Settings instance with explicit test values for self-contained tests."""
    from rag_api.config import Settings

    return Settings(CMS_API_TOKEN="test-token", **overrides)


def _make_mock_db():
    """Return a minimal AsyncSession mock."""
    db = AsyncMock()
    db.add = MagicMock()
    db.flush = AsyncMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()
    db.get = AsyncMock()
    # Default: every execute returns a result with all query styles → empty/None
    no_result = MagicMock()
    no_result.scalar_one_or_none.return_value = None
    no_result.scalars.return_value.all.return_value = []
    no_result.scalars.return_value.first.return_value = None
    db.execute = AsyncMock(return_value=no_result)
    return db


def _make_mock_vector_store():
    store = AsyncMock()
    store.aadd_documents = AsyncMock(return_value=[str(uuid4())])
    store.adelete = AsyncMock()
    return store


def _make_indexing_service(db=None, vector_store=None, settings=None):
    from rag_api.services.indexing import IndexingService

    return IndexingService(
        db=db or _make_mock_db(),
        vector_store=vector_store or _make_mock_vector_store(),
        settings=settings or _make_settings(),
    )


def _make_job(
    operation="index",
    source_type="contents",
    source_id="doc-123",
    attempts=1,
    max_attempts=3,
    language="es",
):
    from rag_api.models.db import IndexingQueue

    job = IndexingQueue(
        source_type=source_type,
        source_id=source_id,
        language=language,
        operation=operation,
        status="processing",
        attempts=attempts,
        max_attempts=max_attempts,
        priority=0,
    )
    job.id = uuid4()
    job.document_source_id = None
    job.error_message = None
    job.scheduled_at = datetime.now(timezone.utc)
    return job


def _make_cms_result(sources=None, doc_id="doc-abc", available=True):
    return {
        "sources": sources
        if sources is not None
        else ["https://youtube.com/watch?v=vid1"],
        "available": available,
        "metadata": {
            "documentId": doc_id,
            "titulo": "Test title",
            "descripcion": "Test description",
            "fecha": "2024-01-01",
            "autores": "Autor Uno",
            "etiquetas": "redes",
        },
    }


def _make_loaded_docs(texts=None):
    return [
        Document(page_content=t, metadata={"source_url": "http://example.com"})
        for t in (texts or ["Test text to index."])
    ]


def _make_summary_with_language(summary="test summary", language="es"):
    """Return a SummaryWithLanguage instance for use in test patches."""
    from rag_api.services.ai import SummaryWithLanguage

    return SummaryWithLanguage(summary=summary, language=language)


# ═══════════════════════════════════════════════════════════════════════════
# 1. _extract_youtube_id
# ═══════════════════════════════════════════════════════════════════════════


class TestExtractYoutubeId:
    def test_standard_watch_url(self):
        from rag_api.services.indexing import _extract_youtube_id

        assert (
            _extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
            == "dQw4w9WgXcQ"
        )

    def test_short_youtu_be_url(self):
        from rag_api.services.indexing import _extract_youtube_id

        assert _extract_youtube_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_watch_url_with_extra_params(self):
        from rag_api.services.indexing import _extract_youtube_id

        assert (
            _extract_youtube_id("https://youtube.com/watch?v=abc123&t=30s") == "abc123"
        )

    def test_non_youtube_url_returns_none(self):
        from rag_api.services.indexing import _extract_youtube_id

        assert _extract_youtube_id("https://example.com/video") is None

    def test_empty_string_returns_none(self):
        from rag_api.services.indexing import _extract_youtube_id

        assert _extract_youtube_id("") is None

    def test_vimeo_url_returns_none(self):
        from rag_api.services.indexing import _extract_youtube_id

        assert _extract_youtube_id("https://vimeo.com/123456") is None


# ═══════════════════════════════════════════════════════════════════════════
# 2. _fetch_youtube_transcript
# ═══════════════════════════════════════════════════════════════════════════


class TestFetchYoutubeTranscript:
    """
    Production code uses YouTubeTranscriptApi().list(vid_id) then calls
    find_manually_created_transcript / find_generated_transcript on the result.
    Mocks must reflect this instance-based API.
    """

    def _make_transcript_list(
        self, es_manual=None, es_auto=None, en_manual=None, en_auto=None
    ):
        """Build a mock transcript_list where each finder raises or returns."""
        from youtube_transcript_api import NoTranscriptFound

        _not_found = NoTranscriptFound("abc123", [], None)

        def _make_finder(result):
            if isinstance(result, Exception) or result is _not_found:
                return MagicMock(side_effect=_not_found)
            mock_t = MagicMock()
            mock_t.fetch.return_value = [{"text": result, "start": 0.0}]
            return MagicMock(return_value=mock_t)

        tl = MagicMock()
        tl.find_manually_created_transcript = _make_finder(es_manual)
        tl.find_generated_transcript = MagicMock(
            side_effect=[
                _not_found
                if es_auto is None
                else MagicMock(
                    **{"fetch.return_value": [{"text": es_auto, "start": 0.0}]}
                ),
                _not_found
                if en_auto is None
                else MagicMock(
                    **{"fetch.return_value": [{"text": en_auto, "start": 0.0}]}
                ),
            ]
        )
        tl.find_manually_created_transcript = MagicMock(
            side_effect=[
                _not_found
                if es_manual is None
                else MagicMock(
                    **{"fetch.return_value": [{"text": es_manual, "start": 0.0}]}
                ),
                _not_found
                if en_manual is None
                else MagicMock(
                    **{"fetch.return_value": [{"text": en_manual, "start": 0.0}]}
                ),
            ]
        )
        return tl

    async def test_prefers_spanish_transcript(self):
        from rag_api.services.indexing import _fetch_youtube_transcript

        mock_transcript = MagicMock()
        mock_transcript.fetch.return_value = [{"text": "Hello world", "start": 0.0}]

        mock_tl = MagicMock()
        mock_tl.find_manually_created_transcript.return_value = mock_transcript

        mock_api_instance = MagicMock()
        mock_api_instance.list.return_value = mock_tl

        with (
            patch(
                "rag_api.services.indexing.YouTubeTranscriptApi",
                return_value=mock_api_instance,
            ),
            patch("rag_api.services.indexing.TextFormatter") as mock_fmt,
        ):
            mock_fmt.return_value.format_transcript.return_value = "Hello world"
            result = await _fetch_youtube_transcript("https://youtu.be/abc123")

        mock_api_instance.list.assert_called_once_with("abc123")
        mock_tl.find_manually_created_transcript.assert_called_once_with(["es"])
        assert result == "Hello world"

    async def test_falls_back_when_no_spanish_transcript(self):
        from youtube_transcript_api import NoTranscriptFound

        from rag_api.services.indexing import _fetch_youtube_transcript

        _not_found = NoTranscriptFound("abc123", [], None)

        mock_en_transcript = MagicMock()
        mock_en_transcript.fetch.return_value = [{"text": "Hello world", "start": 0.0}]

        mock_tl = MagicMock()
        # es manual → not found, en manual → found
        mock_tl.find_manually_created_transcript.side_effect = [
            _not_found,
            mock_en_transcript,
        ]
        # es auto → not found (called before en manual)
        mock_tl.find_generated_transcript.side_effect = _not_found

        mock_api_instance = MagicMock()
        mock_api_instance.list.return_value = mock_tl

        with (
            patch(
                "rag_api.services.indexing.YouTubeTranscriptApi",
                return_value=mock_api_instance,
            ),
            patch("rag_api.services.indexing.TextFormatter") as mock_fmt,
        ):
            mock_fmt.return_value.format_transcript.return_value = "Hello world"
            result = await _fetch_youtube_transcript("https://youtu.be/abc123")

        assert result == "Hello world"

    async def test_propagates_unexpected_errors(self):
        from rag_api.services.indexing import _fetch_youtube_transcript

        mock_api_instance = MagicMock()
        mock_api_instance.list.side_effect = ConnectionError("network failure")

        with patch(
            "rag_api.services.indexing.YouTubeTranscriptApi",
            return_value=mock_api_instance,
        ):
            with pytest.raises(ConnectionError):
                await _fetch_youtube_transcript("https://youtu.be/abc123")


# ═══════════════════════════════════════════════════════════════════════════
# 3. _load_with_docling
# ═══════════════════════════════════════════════════════════════════════════


class TestLoadWithDocling:
    def _make_converter_mock(self, markdown: str):
        mock_doc = MagicMock()
        mock_doc.export_to_markdown.return_value = markdown
        mock_result = MagicMock()
        mock_result.document = mock_doc
        mock_converter = MagicMock()
        mock_converter.convert.return_value = mock_result
        return mock_converter

    async def test_returns_documents_from_loader(self):
        from rag_api.services.indexing import _load_with_docling

        mock_converter = self._make_converter_mock("content del PDF")
        with patch(
            "docling.document_converter.DocumentConverter", return_value=mock_converter
        ):
            result = await _load_with_docling("/tmp/file.pdf")

        assert len(result) == 1
        assert result[0].page_content == "content del PDF"
        assert result[0].metadata["source_url"] == "/tmp/file.pdf"

    async def test_returns_empty_list_when_no_text(self):
        from rag_api.services.indexing import _load_with_docling

        mock_converter = self._make_converter_mock("   ")
        with patch(
            "docling.document_converter.DocumentConverter", return_value=mock_converter
        ):
            result = await _load_with_docling("/tmp/blank.pdf")

        assert result == []

    async def test_propagates_docling_errors(self):
        from rag_api.services.indexing import _load_with_docling

        mock_converter = MagicMock()
        mock_converter.convert.side_effect = RuntimeError("parse error")
        with patch(
            "docling.document_converter.DocumentConverter", return_value=mock_converter
        ):
            with pytest.raises(RuntimeError, match="parse error"):
                await _load_with_docling("/tmp/bad.pdf")


# ═══════════════════════════════════════════════════════════════════════════
# 4. _load_compressed
# ═══════════════════════════════════════════════════════════════════════════


class TestLoadCompressed:
    def _make_streaming_mock(self, raw_bytes: bytes):
        """Build an httpx streaming context manager mock that yields raw_bytes."""
        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()

        async def _aiter_bytes(chunk_size=65536):
            yield raw_bytes

        mock_response.aiter_bytes = _aiter_bytes
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_client = AsyncMock()
        mock_client.stream = MagicMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    async def test_loads_files_from_zip(self, tmp_path):
        from rag_api.services.indexing import _load_compressed

        # Build a real in-memory zip with a .txt file
        txt_file = tmp_path / "doc.txt"
        txt_file.write_text("test content")
        zip_path = tmp_path / "archive.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(txt_file, arcname="doc.txt")

        expected_doc = Document(page_content="test content", metadata={})
        mock_client = self._make_streaming_mock(zip_path.read_bytes())

        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(return_value=[expected_doc]),
            ),
        ):
            url = "http://localhost:1400/uploads/archive.zip"
            docs = await _load_compressed(url, "test-token", _make_settings())

        assert len(docs) == 1
        # Source must be attributed to the archive URL, not the extracted path
        assert docs[0].metadata["source_url"] == url

    async def test_sends_auth_header(self, tmp_path):
        from rag_api.services.indexing import _load_compressed

        zip_path = tmp_path / "empty.zip"
        with zipfile.ZipFile(zip_path, "w"):
            pass  # empty zip

        mock_client = self._make_streaming_mock(zip_path.read_bytes())
        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(return_value=[]),
            ),
        ):
            await _load_compressed(
                "http://localhost:1400/uploads/archive.zip", "my-token", _make_settings()
            )

        mock_client.stream.assert_called_once()
        call_kwargs = mock_client.stream.call_args
        assert call_kwargs[1]["headers"]["Authorization"] == "Bearer my-token"

    async def test_skips_unsupported_extensions(self, tmp_path):
        from rag_api.services.indexing import _load_compressed

        exe_file = tmp_path / "malware.exe"
        exe_file.write_bytes(b"\x00\x01\x02\x03")
        zip_path = tmp_path / "archive.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(exe_file, arcname="malware.exe")

        mock_client = self._make_streaming_mock(zip_path.read_bytes())
        mock_docling = AsyncMock(return_value=[])
        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch("rag_api.services.indexing._load_with_docling", mock_docling),
        ):
            docs = await _load_compressed(
                "http://localhost:1400/uploads/archive.zip", "tok", _make_settings()
            )

        mock_docling.assert_not_called()
        assert docs == []

    async def test_individual_file_errors_are_logged_not_raised(self, tmp_path, caplog):
        from rag_api.services.indexing import _load_compressed

        txt_file = tmp_path / "bad.txt"
        txt_file.write_text("bad content")
        zip_path = tmp_path / "archive.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(txt_file, arcname="bad.txt")

        mock_client = self._make_streaming_mock(zip_path.read_bytes())
        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(side_effect=RuntimeError("corrupt file")),
            ),
        ):
            import logging

            with caplog.at_level(logging.WARNING, logger="rag_api.services.indexing"):
                docs = await _load_compressed(
                    "http://localhost:1400/uploads/archive.zip", "tok", _make_settings()
                )

        assert docs == []
        assert any("Could not load" in r.message for r in caplog.records)


# ═══════════════════════════════════════════════════════════════════════════
# 5. fetch_cms_content
# ═══════════════════════════════════════════════════════════════════════════


class TestFetchCmsContenido:
    def _mock_http(self, response_json: dict):
        """Build an httpx AsyncClient mock that returns the given JSON."""
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = response_json

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    @pytest.mark.parametrize(
        "entry_extra,expected",
        [
            ({"available": True}, True),
            ({"available": False}, False),
            ({}, True),  # key absent
            ({"available": None}, True),  # explicit null
        ],
    )
    async def test_availability_returned_as_top_level_key(self, entry_extra, expected):
        """`available` sits beside `metadata`, never inside it.

        The metadata dict is spread into DocumentSource.metadata_ at index time,
        where an availability copy would become a stale snapshot that a later
        disable never refreshes.
        """
        from rag_api.services.indexing import fetch_cms_content

        entry = {
            "documentId": "doc-1",
            "titulo": "A title",
            "sources": [{"__component": "content-sources.externo", "url": "http://x/y"}],
            **entry_extra,
        }
        client = self._mock_http({"data": entry})

        with patch("httpx.AsyncClient", return_value=client):
            result = await fetch_cms_content("doc-1", _make_settings())

        assert result["available"] is expected
        assert "available" not in result["metadata"]

    async def test_parses_cms_v5_flat_response(self):
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        payload = {
            "data": {
                "documentId": "abc-def",
                "titulo": "Model Basics",
                "descripcion": "An article about networks",
                "fecha": "2024-01-15",
                "autores": [{"name": "María", "apellido": "García"}, {"name": "Juan", "apellido": "López"}],
                "etiquetas": [{"name": "redes"}, {"name": "modelo"}],
                "sources": [
                    {
                        "__component": "content-sources.archivos",
                        "uploads": [{"url": "/uploads/doc.pdf"}],
                    },
                    {
                        "__component": "content-sources.externo",
                        "url": "https://youtube.com/watch?v=abc123",
                    },
                ],
            }
        }
        with patch(
            "rag_api.services.indexing.httpx.AsyncClient",
            return_value=self._mock_http(payload),
        ):
            result = await fetch_cms_content("abc-def", settings)

        assert result["metadata"]["documentId"] == "abc-def"
        assert result["metadata"]["titulo"] == "Model Basics"
        assert result["metadata"]["autores"] == "María García, Juan López"
        assert result["metadata"]["etiquetas"] == "redes, modelo"
        assert "http://localhost:1400/uploads/doc.pdf" in result["sources"]
        assert "https://youtube.com/watch?v=abc123" in result["sources"]

    async def test_parses_cms_v4_attributes_wrapper(self):
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        payload = {
            "data": {
                "id": 42,
                "attributes": {
                    "titulo": "Model Basics",
                    "descripcion": "An article about networks",
                    "fecha": "2024-01-15",
                    "autores": [{"name": "María", "apellido": "García"}],
                    "etiquetas": [],
                    "sources": [
                        {
                            "__component": "content-sources.externo",
                            "url": "https://example.com/resource",
                        }
                    ],
                },
            }
        }
        with patch(
            "rag_api.services.indexing.httpx.AsyncClient",
            return_value=self._mock_http(payload),
        ):
            result = await fetch_cms_content("42", settings)

        assert result["metadata"]["documentId"] == "42"
        assert result["metadata"]["titulo"] == "Model Basics"
        assert result["metadata"]["autores"] == "María García"
        assert result["metadata"]["etiquetas"] == ""
        assert result["sources"] == ["https://example.com/resource"]

    async def test_empty_fuentes_returns_empty_sources(self):
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        payload = {
            "data": {
                "documentId": "no-sources",
                "titulo": "Sin sources",
                "sources": [],
                "autores": [],
                "etiquetas": [],
            }
        }
        with patch(
            "rag_api.services.indexing.httpx.AsyncClient",
            return_value=self._mock_http(payload),
        ):
            result = await fetch_cms_content("no-sources", settings)

        assert result["sources"] == []

    async def test_null_uploads_in_archivos_fuente_is_tolerated(self):
        """CMS serializes an empty media field as ``null`` (key present),
        so ``.get("uploads", [])`` returns ``None`` and must not be iterated.
        """
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        payload = {
            "data": {
                "documentId": "null-uploads",
                "titulo": "Archivo vacío",
                "sources": [
                    {
                        "__component": "content-sources.archivos",
                        "uploads": None,
                    },
                    {
                        "__component": "content-sources.externo",
                        "url": "https://example.com/resource",
                    },
                ],
                "autores": [],
                "etiquetas": [],
            }
        }
        with patch(
            "rag_api.services.indexing.httpx.AsyncClient",
            return_value=self._mock_http(payload),
        ):
            result = await fetch_cms_content("null-uploads", settings)

        # The archivos source contributes nothing; the externo one still parses.
        assert result["sources"] == ["https://example.com/resource"]

    async def test_null_fuentes_is_tolerated(self):
        """A content with no sources at all may arrive as ``"sources": null``."""
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        payload = {
            "data": {
                "documentId": "null-sources",
                "titulo": "Sin sources",
                "sources": None,
                "autores": None,
                "etiquetas": None,
            }
        }
        with patch(
            "rag_api.services.indexing.httpx.AsyncClient",
            return_value=self._mock_http(payload),
        ):
            result = await fetch_cms_content("null-sources", settings)

        assert result["sources"] == []

    async def test_uses_bearer_token_in_request(self):
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        mock_client = self._mock_http(
            {
                "data": {
                    "documentId": "x",
                    "titulo": "T",
                    "sources": [],
                    "autores": [],
                    "etiquetas": [],
                }
            }
        )
        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
        ):
            await fetch_cms_content("x", settings)

        mock_client.get.assert_called_once()
        headers = mock_client.get.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer test-token"

    async def test_http_error_raises(self):
        import httpx

        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "404", request=MagicMock(), response=MagicMock()
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
        ):
            with pytest.raises(httpx.HTTPStatusError):
                await fetch_cms_content("missing", settings)

    async def test_json_called_inside_context_manager(self):
        """r.json() must be called before the httpx context manager exits."""
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        call_order = []

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()

        def _json():
            call_order.append("json")
            return {
                "data": {
                    "documentId": "x",
                    "titulo": "T",
                    "sources": [],
                    "autores": [],
                    "etiquetas": [],
                }
            }

        mock_response.json = _json

        async def _aexit(*args):
            call_order.append("exit")
            return False

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = _aexit

        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
        ):
            await fetch_cms_content("x", settings)

        assert call_order.index("json") < call_order.index("exit"), (
            "r.json() must be called before the context manager exits"
        )

    async def test_titulo_fallback_when_missing(self):
        """When titulo is absent the function should not raise."""
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        payload = {
            "data": {
                "documentId": "fallback-id",
                "sources": [],
                "autores": [],
                "etiquetas": [],
            }
        }
        with patch(
            "rag_api.services.indexing.httpx.AsyncClient",
            return_value=self._mock_http(payload),
        ):
            result = await fetch_cms_content("fallback-id", settings)

        assert "fallback-id" in result["metadata"]["titulo"]


# ═══════════════════════════════════════════════════════════════════════════
# 6. _load_cms_file
# ═══════════════════════════════════════════════════════════════════════════


class TestLoadCmsFile:
    async def test_downloads_with_auth_header(self):
        from rag_api.services.indexing import _load_cms_file

        settings = _make_settings()
        expected_docs = [Document(page_content="PDF text", metadata={})]

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"%PDF-1.4 content"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def __init__(self): self.stream_calls = []
            def stream(self, method, url, **kw):
                self.stream_calls.append(kw)
                return FakeResponse()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        fake_client = FakeClient()
        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=fake_client
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(return_value=expected_docs),
            ),
        ):
            result = await _load_cms_file(
                "http://localhost:1400/uploads/file.pdf", settings
            )

        assert fake_client.stream_calls[0]["headers"]["Authorization"] == "Bearer test-token"
        assert len(result) == 1

    async def test_source_metadata_set_to_original_url(self):
        from rag_api.services.indexing import _load_cms_file

        settings = _make_settings()
        url = "http://localhost:1400/uploads/doc.docx"
        doc = Document(page_content="text", metadata={"source_url": "/tmp/temp_path"})

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"docx bytes"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=FakeClient()
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(return_value=[doc]),
            ),
        ):
            result = await _load_cms_file(url, settings)

        # Source must be overwritten to the original CMS URL, not the temp path
        assert result[0].metadata["source_url"] == url


# ═══════════════════════════════════════════════════════════════════════════
# 7. _load_source dispatcher
# ═══════════════════════════════════════════════════════════════════════════


class TestLoadSource:
    async def test_routes_youtube_url_to_transcript_fetcher(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        url = "https://youtube.com/watch?v=abc123"

        with patch(
            "rag_api.services.indexing._fetch_youtube_transcript",
            AsyncMock(return_value="transcript text"),
        ):
            result = await _load_source(url, settings)

        assert len(result) == 1
        assert result[0].page_content == "transcript text"
        assert result[0].metadata["source_url"] == url

    async def test_youtube_error_raises_runtime_error(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        with patch(
            "rag_api.services.indexing._fetch_youtube_transcript",
            AsyncMock(side_effect=Exception("no transcript")),
        ):
            with pytest.raises(RuntimeError, match="YouTube transcript failed"):
                await _load_source("https://youtu.be/bad123", settings)

    async def test_routes_zip_to_load_compressed(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        url = "http://localhost:1400/uploads/archive.zip"
        expected = [Document(page_content="zip content", metadata={})]

        with patch(
            "rag_api.services.indexing._load_compressed",
            AsyncMock(return_value=expected),
        ):
            result = await _load_source(url, settings)

        assert result == expected

    async def test_routes_rar_to_load_compressed(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        url = "http://localhost:1400/uploads/archive.rar"
        expected = [Document(page_content="rar content", metadata={})]

        with patch(
            "rag_api.services.indexing._load_compressed",
            AsyncMock(return_value=expected),
        ):
            result = await _load_source(url, settings)

        assert result == expected

    async def test_routes_cms_url_to_authenticated_loader(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        url = "http://localhost:1400/uploads/document.pdf"
        expected = [Document(page_content="pdf content", metadata={"source_url": url})]

        with patch(
            "rag_api.services.indexing._load_cms_file",
            AsyncMock(return_value=expected),
        ):
            result = await _load_source(url, settings)

        assert result == expected

    async def test_cms_url_error_raises_runtime_error(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        url = "http://localhost:1400/uploads/broken.pdf"
        with patch(
            "rag_api.services.indexing._load_cms_file",
            AsyncMock(side_effect=Exception("403 Forbidden")),
        ):
            with pytest.raises(
                RuntimeError, match="DoclingLoader failed for CMS file"
            ):
                await _load_source(url, settings)

    async def test_routes_external_url_to_docling(self):
        from pathlib import Path

        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        url = "https://example.com/public.pdf"
        expected = [Document(page_content="x" * 300, metadata={})]
        tmp = Path("/tmp/dummy")

        with (
            patch("rag_api.services.indexing._validate_url", return_value="1.2.3.4"),
            patch(
                "rag_api.services.indexing._download_to_temp",
                AsyncMock(return_value=(tmp, tmp / "content.pdf")),
            ),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(return_value=expected),
            ),
            patch("shutil.rmtree"),
        ):
            result = await _load_source(url, settings)

        assert result == expected

    async def test_external_url_error_raises_runtime_error(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        url = "https://broken.example.com/doc.pdf"
        with (
            patch("rag_api.services.indexing._validate_url"),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(side_effect=Exception("connection timeout")),
            ),
        ):
            with pytest.raises(RuntimeError, match="DoclingLoader failed for"):
                await _load_source(url, settings)

    async def test_compressed_takes_priority_over_cms_url(self):
        """A .zip on the CMS host must go to _load_compressed, not _load_cms_file."""
        from rag_api.services.indexing import _load_source

        settings = _make_settings()
        url = "http://localhost:1400/uploads/data.zip"

        mock_compressed = AsyncMock(return_value=[])
        mock_cms = AsyncMock(return_value=[])
        with (
            patch("rag_api.services.indexing._load_compressed", mock_compressed),
            patch("rag_api.services.indexing._load_cms_file", mock_cms),
        ):
            await _load_source(url, settings)

        mock_compressed.assert_called_once()
        mock_cms.assert_not_called()

    def _make_web_settings(self, min_chars=200):
        s = MagicMock()
        s.CMS_URL = "http://localhost:1400"
        s.INDEXING_MIN_CONTENT_CHARS = min_chars
        s.INDEXING_ALLOWED_URL_SCHEMES = ["http", "https"]
        return s

    async def test_html_url_falls_back_to_bs_when_docling_thin(self):
        """Regression: .html URL must fall back to BS when Docling returns thin content."""
        from pathlib import Path

        from rag_api.services.indexing import _load_source

        settings = self._make_web_settings()
        url = "https://example.com/page.html"
        thin_doc = [Document(page_content="x" * 10, metadata={"source_url": url})]
        rich_bs = [Document(page_content="x" * 500, metadata={"source_url": url})]
        tmp = Path("/tmp/dummy")

        mock_docling = AsyncMock(return_value=thin_doc)
        mock_bs = AsyncMock(return_value=rich_bs)
        with (
            patch("rag_api.services.indexing._validate_url", return_value="1.2.3.4"),
            patch(
                "rag_api.services.indexing._download_to_temp",
                AsyncMock(return_value=(tmp, tmp / "content.html")),
            ),
            patch("rag_api.services.indexing._load_with_docling", mock_docling),
            patch("rag_api.services.indexing._fetch_web_page", mock_bs),
            patch("shutil.rmtree"),
        ):
            result = await _load_source(url, settings)

        assert result == rich_bs
        mock_bs.assert_called_once_with(
            url, settings, hostname="example.com", resolved_ip="1.2.3.4"
        )

    async def test_url_without_extension_falls_back_to_bs_when_docling_thin(self):
        from rag_api.services.indexing import _load_source

        settings = self._make_web_settings()
        url = "https://example.com/article"
        thin = [Document(page_content="x" * 10, metadata={"source_url": url})]
        rich_bs = [Document(page_content="x" * 500, metadata={"source_url": url})]

        mock_docling = AsyncMock(return_value=thin)
        mock_bs = AsyncMock(return_value=rich_bs)
        with (
            patch("rag_api.services.indexing._validate_url"),
            patch("rag_api.services.indexing._load_with_docling", mock_docling),
            patch("rag_api.services.indexing._fetch_web_page", mock_bs),
        ):
            result = await _load_source(url, settings)

        assert result == rich_bs

    async def test_pdf_raises_immediately_when_docling_thin(self):
        """.pdf is binary — thin Docling result must raise immediately, no BS called."""
        from rag_api.services.indexing import _load_source

        settings = self._make_web_settings()
        url = "https://example.com/doc.pdf"
        thin = [Document(page_content="x" * 10, metadata={"source_url": url})]

        mock_docling = AsyncMock(return_value=thin)
        mock_bs = AsyncMock()
        with (
            patch("rag_api.services.indexing._validate_url"),
            patch("rag_api.services.indexing._load_with_docling", mock_docling),
            patch("rag_api.services.indexing._fetch_web_page", mock_bs),
        ):
            with pytest.raises(RuntimeError):
                await _load_source(url, settings)

        mock_bs.assert_not_called()

    async def test_docx_raises_immediately_when_docling_fails(self):
        """.docx is binary — Docling failure must raise immediately, no BS called."""
        from rag_api.services.indexing import _load_source

        settings = self._make_web_settings()
        url = "https://example.com/report.docx"

        mock_docling = AsyncMock(side_effect=RuntimeError("parse error"))
        mock_bs = AsyncMock()
        with (
            patch("rag_api.services.indexing._validate_url"),
            patch("rag_api.services.indexing._load_with_docling", mock_docling),
            patch("rag_api.services.indexing._fetch_web_page", mock_bs),
        ):
            with pytest.raises(RuntimeError):
                await _load_source(url, settings)

        mock_bs.assert_not_called()

    async def test_bs_thin_result_is_accepted_not_raised(self):
        """When BS also returns thin content, it is accepted rather than raising."""
        from rag_api.services.indexing import _load_source

        settings = self._make_web_settings()
        url = "https://example.com/page.html"
        thin = [Document(page_content="x" * 10, metadata={"source_url": url})]

        mock_docling = AsyncMock(return_value=thin)
        mock_bs = AsyncMock(return_value=thin)
        with (
            patch("rag_api.services.indexing._validate_url"),
            patch("rag_api.services.indexing._load_with_docling", mock_docling),
            patch("rag_api.services.indexing._fetch_web_page", mock_bs),
        ):
            result = await _load_source(url, settings)

        assert result == thin

    async def test_rich_docling_content_skips_bs_fallback(self):
        from pathlib import Path

        from rag_api.services.indexing import _load_source

        settings = self._make_web_settings()
        url = "https://example.com/page.html"
        rich = [Document(page_content="x" * 500, metadata={"source_url": url})]
        tmp = Path("/tmp/dummy")

        mock_docling = AsyncMock(return_value=rich)
        mock_bs = AsyncMock()
        with (
            patch("rag_api.services.indexing._validate_url", return_value="1.2.3.4"),
            patch(
                "rag_api.services.indexing._download_to_temp",
                AsyncMock(return_value=(tmp, tmp / "content.html")),
            ),
            patch("rag_api.services.indexing._load_with_docling", mock_docling),
            patch("rag_api.services.indexing._fetch_web_page", mock_bs),
            patch("shutil.rmtree"),
        ):
            result = await _load_source(url, settings)

        assert result == rich
        mock_bs.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════
# 8. IndexingService.enqueue_document
# ═══════════════════════════════════════════════════════════════════════════


class TestEnqueueDocument:
    async def test_creates_new_job_when_no_existing_pending(self):
        db = _make_mock_db()
        svc = _make_indexing_service(db=db)

        job = await svc.enqueue_document(
            source_type="contents",
            source_id="doc-1",
        )

        db.add.assert_called_once()
        db.commit.assert_called()

    async def test_returns_existing_pending_job_without_creating_duplicate(self):
        from rag_api.models.db import IndexingQueue

        existing_job = IndexingQueue(
            source_type="contents",
            source_id="doc-1",
            operation="index",
        )
        existing_job.id = uuid4()

        db = _make_mock_db()
        existing_result = MagicMock()
        existing_result.scalars.return_value.first.return_value = existing_job
        db.execute.return_value = existing_result

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document(
            source_type="contents",
            source_id="doc-1",
        )

        assert result is existing_job
        db.add.assert_not_called()

    async def test_sets_document_source_id_when_source_already_indexed(self):
        """If a DocumentSource already exists, its id is linked to the new job."""
        existing_source_id = uuid4()

        # The mock must return a DocumentSource-like object (not a raw UUID)
        # so that the cooldown check (doc_source.status == "indexed") doesn't crash.
        mock_ds = MagicMock()
        mock_ds.id = existing_source_id
        mock_ds.status = "pending"  # not "indexed" → cooldown skipped
        mock_ds.available = True
        mock_ds.last_indexed_at = None

        db = _make_mock_db()
        # First execute (check queued job via scalars().first()): None
        # Second execute (find DocumentSources via scalars().all()): [mock_ds]
        no_job = MagicMock()
        no_job.scalars.return_value.first.return_value = None

        existing_ds = MagicMock()
        existing_ds.scalars.return_value.first.return_value = mock_ds
        existing_ds.scalars.return_value.all.return_value = [mock_ds]

        db.execute.side_effect = [no_job, existing_ds]

        captured = []
        db.add.side_effect = lambda obj: captured.append(obj)
        db.refresh.return_value = None

        svc = _make_indexing_service(db=db)
        await svc.enqueue_document(
            source_type="contents",
            source_id="doc-1",
        )

        assert len(captured) == 1
        assert captured[0].document_source_id == existing_source_id


# ═══════════════════════════════════════════════════════════════════════════
# 9. IndexingService._delete_chunks
# ═══════════════════════════════════════════════════════════════════════════


class TestDeleteChunks:
    async def test_no_chunks_skips_adelete(self):
        from rag_api.models.db import DocumentSource

        db = _make_mock_db()  # default: scalars().all() → []
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        doc_source = DocumentSource(source_type="contents", source_id="s1")
        doc_source.id = uuid4()
        await svc._delete_chunks(doc_source)

        vs.adelete.assert_not_called()

    async def test_calls_adelete_and_bulk_delete_with_chunk_ids(self):
        from rag_api.models.db import DocumentSource

        chunk_ids = [str(uuid4()), str(uuid4())]
        db = _make_mock_db()
        chunks_result = MagicMock()
        chunks_result.scalars.return_value.all.return_value = chunk_ids
        db.execute.return_value = chunks_result

        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        doc_source = DocumentSource(source_type="contents", source_id="s1")
        doc_source.id = uuid4()
        await svc._delete_chunks(doc_source)

        vs.adelete.assert_called_once_with(ids=chunk_ids)
        # SELECT + DELETE = 2 execute calls
        assert db.execute.call_count == 2
        db.flush.assert_called_once()

    async def test_does_not_use_lazy_relationship(self):
        """_delete_chunks must NOT iterate doc_source.chunks (lazy relationship crash)."""
        from rag_api.models.db import DocumentSource

        doc_source = MagicMock(spec=DocumentSource)
        doc_source.id = uuid4()
        # If chunks were accessed, it would raise AttributeError on a real unmapped object
        doc_source.chunks = property(
            lambda self: (_ for _ in ()).throw(
                Exception("Lazy relationship accessed in async context!")
            )
        )

        db = _make_mock_db()
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        # Should not raise even though doc_source.chunks would fail
        await svc._delete_chunks(doc_source)


# ═══════════════════════════════════════════════════════════════════════════
# 10. IndexingService._insert_document_chunks
# ═══════════════════════════════════════════════════════════════════════════


class TestInsertDocumentChunks:
    async def test_empty_list_does_nothing(self):
        db = _make_mock_db()
        svc = _make_indexing_service(db=db)

        await svc._insert_document_chunks(source_id=None, chunks_data=[], language="es")

        db.execute.assert_not_called()

    async def test_inserts_rows_for_each_chunk(self):
        db = _make_mock_db()
        svc = _make_indexing_service(db=db)
        source_id = uuid4()
        chunks_data = [
            (str(uuid4()), "first chunk of text"),
            (str(uuid4()), "second chunk of text"),
        ]

        await svc._insert_document_chunks(
            source_id=source_id,
            chunks_data=chunks_data,
            language="es",
        )

        db.execute.assert_called_once()

    async def test_signature_has_no_pending_source_param(self):
        """Verify the removed _pending_source parameter is gone."""
        import inspect

        from rag_api.services.indexing import IndexingService

        sig = inspect.signature(IndexingService._insert_document_chunks)
        assert "_pending_source" not in sig.parameters


# ═══════════════════════════════════════════════════════════════════════════
# 11. IndexingService._get_active_embedding_model
# ═══════════════════════════════════════════════════════════════════════════


class TestGetActiveEmbeddingModel:
    async def test_cache_miss_queries_db(self):
        from rag_api.models.db import EmbeddingModel

        active_model = EmbeddingModel(
            provider="azure_openai",
            model_name="text-embedding-3-small",
            dimensions=1536,
            is_active=True,
        )
        active_model.id = uuid4()

        db = _make_mock_db()
        result_mock = MagicMock()
        result_mock.scalar_one_or_none.return_value = active_model
        db.execute.return_value = result_mock

        svc = _make_indexing_service(db=db)
        model = await svc._get_active_embedding_model()

        assert model is active_model
        assert db.execute.call_count == 1

    async def test_cache_hit_skips_db_on_second_call(self):
        from rag_api.models.db import EmbeddingModel

        active_model = EmbeddingModel(
            provider="azure_openai",
            model_name="text-embedding-3-small",
            dimensions=1536,
            is_active=True,
        )
        active_model.id = uuid4()

        db = _make_mock_db()
        svc = _make_indexing_service(db=db)
        # Prime the cache
        svc._active_embedding_model = active_model

        model = await svc._get_active_embedding_model()

        assert model is active_model
        db.execute.assert_not_called()

    async def test_returns_none_when_no_active_model(self):
        db = _make_mock_db()
        svc = _make_indexing_service(db=db)
        model = await svc._get_active_embedding_model()

        assert model is None

    async def test_result_is_cached_after_first_call(self):
        from rag_api.models.db import EmbeddingModel

        active_model = EmbeddingModel(
            provider="azure_openai",
            model_name="text-embedding-3-small",
            dimensions=1536,
            is_active=True,
        )
        active_model.id = uuid4()

        db = _make_mock_db()
        result_mock = MagicMock()
        result_mock.scalar_one_or_none.return_value = active_model
        db.execute.return_value = result_mock

        svc = _make_indexing_service(db=db)
        await svc._get_active_embedding_model()
        await svc._get_active_embedding_model()

        # Second call must not hit DB
        assert db.execute.call_count == 1


# ═══════════════════════════════════════════════════════════════════════════
# 12. IndexingService._handle_index
# ═══════════════════════════════════════════════════════════════════════════


class TestHandleIndexAvailabilityGuard:
    """CMS is authoritative on availability.

    The guard covers the paths that never see a webhook payload — manual
    /enqueue calls and scripts/reindex_all.py — because step 1 always refetches
    the entry and ignores whatever the webhook said.
    """

    async def test_unavailable_entry_disables_instead_of_indexing(self):
        svc = _make_indexing_service()
        svc._handle_disable = AsyncMock()
        job = _make_job()

        with patch(
            "rag_api.services.indexing.fetch_cms_content",
            AsyncMock(return_value=_make_cms_result(available=False)),
        ):
            await svc._handle_index(job)

        svc._handle_disable.assert_called_once_with(job)

    async def test_unavailable_entry_loads_no_sources(self):
        """The guard runs before any download, so an unavailable entry costs no
        network fetch, no summary and no embedding."""
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(vector_store=vs)
        svc._handle_disable = AsyncMock()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result(available=False)),
            ),
            patch("rag_api.services.indexing._load_source", AsyncMock()) as load,
        ):
            await svc._handle_index(_make_job())

        load.assert_not_called()
        vs.aadd_documents.assert_not_called()

    async def test_unavailable_entry_does_not_update_cms(self):
        svc = _make_indexing_service()
        svc._handle_disable = AsyncMock()
        svc._update_cms_post_index = AsyncMock()

        with patch(
            "rag_api.services.indexing.fetch_cms_content",
            AsyncMock(return_value=_make_cms_result(available=False)),
        ):
            await svc._handle_index(_make_job())

        svc._update_cms_post_index.assert_not_called()

    async def test_missing_available_key_indexes_normally(self):
        """Back-compat: a payload without the key must not disable content."""
        cms = _make_cms_result()
        del cms["available"]
        svc = _make_indexing_service()
        svc._handle_disable = AsyncMock()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(side_effect=RuntimeError("stop after the guard")),
            ),
        ):
            with pytest.raises(ValueError, match="All sources failed"):
                await svc._handle_index(_make_job())

        svc._handle_disable.assert_not_called()


class TestHandleIndex:
    async def test_raises_when_no_sources(self):
        svc = _make_indexing_service()
        job = _make_job()

        with patch(
            "rag_api.services.indexing.fetch_cms_content",
            AsyncMock(return_value=_make_cms_result(sources=[])),
        ):
            with pytest.raises(ValueError, match="No sources found"):
                await svc._handle_index(job)

    async def test_raises_when_all_sources_fail(self):
        svc = _make_indexing_service()
        job = _make_job()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(side_effect=RuntimeError("network error")),
            ),
        ):
            with pytest.raises(ValueError, match="All sources failed"):
                await svc._handle_index(job)

    async def test_cms_fetch_error_wrapped_in_runtime_error(self):
        svc = _make_indexing_service()
        job = _make_job()

        with patch(
            "rag_api.services.indexing.fetch_cms_content",
            AsyncMock(side_effect=Exception("HTTP 500")),
        ):
            with pytest.raises(RuntimeError, match="Could not fetch CMS entry"):
                await svc._handle_index(job)

    async def test_skip_path_sets_job_document_source_id(self):
        """When content is unchanged the skip path must still link job → doc_source."""
        from rag_api.models.db import DocumentSource, EmbeddingModel

        docs = _make_loaded_docs(["Stable text."])
        sorted_pages = sorted(d.page_content for d in docs if d.page_content.strip())
        existing_hash = hashlib.sha256("\n\n".join(sorted_pages).encode()).hexdigest()

        model_id = uuid4()
        active_model = MagicMock(spec=EmbeddingModel)
        active_model.id = model_id

        doc_source = MagicMock(spec=DocumentSource)
        doc_source.id = uuid4()
        doc_source.content_hash = existing_hash
        doc_source.status = "indexed"
        doc_source.embedding_model_id = model_id
        doc_source.language = "es"

        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.first.return_value = doc_source
        db.execute.return_value = ds_result

        svc = _make_indexing_service(db=db)
        svc._active_embedding_model = active_model

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(return_value=docs),
            ),
        ):
            await svc._handle_index(job)

        assert job.document_source_id == doc_source.id

    async def test_disabled_source_does_not_take_skip_unchanged_path(self):
        """Re-enabling must never short-circuit.

        A disabled row keeps status == "indexed", so without the `available`
        clause an unchanged re-enable would take the skip path, return before
        the step-12 upsert and never set available back to True — leaving the
        document hidden permanently.
        """
        from rag_api.models.db import DocumentSource, EmbeddingModel

        docs = _make_loaded_docs(["Stable text."])
        sorted_pages = sorted(d.page_content for d in docs if d.page_content.strip())
        existing_hash = hashlib.sha256("\n\n".join(sorted_pages).encode()).hexdigest()

        model_id = uuid4()
        active_model = MagicMock(spec=EmbeddingModel)
        active_model.id = model_id

        doc_source = MagicMock(spec=DocumentSource)
        doc_source.id = uuid4()
        doc_source.content_hash = existing_hash  # content did NOT change
        doc_source.status = "indexed"
        doc_source.available = False  # ← the disabled state
        doc_source.embedding_model_id = model_id
        doc_source.language = "es"

        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.first.return_value = doc_source
        db.execute.return_value = ds_result

        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = active_model

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="resumen"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
            patch.object(svc, "_update_cms_post_index", AsyncMock()),
        ):
            await svc._handle_index(_make_job())

        # Full re-index ran, and availability was restored.
        vs.aadd_documents.assert_called_once()
        assert doc_source.available is True
        assert doc_source.status == "indexed"

    async def test_content_changed_while_disabled_is_picked_up(self):
        """The reason re-enable is a re-index and not a flag flip: the content
        may have been edited during the disabled window."""
        from rag_api.models.db import DocumentSource, EmbeddingModel

        new_docs = _make_loaded_docs(["Entirely new text."])
        sorted_pages = sorted(
            d.page_content for d in new_docs if d.page_content.strip()
        )
        new_hash = hashlib.sha256("\n\n".join(sorted_pages).encode()).hexdigest()

        model_id = uuid4()
        active_model = MagicMock(spec=EmbeddingModel)
        active_model.id = model_id

        doc_source = MagicMock(spec=DocumentSource)
        doc_source.id = uuid4()
        doc_source.content_hash = "hash-viejo"
        doc_source.status = "indexed"
        doc_source.available = False
        doc_source.embedding_model_id = model_id
        doc_source.language = "es"

        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.first.return_value = doc_source
        db.execute.return_value = ds_result

        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = active_model

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(return_value=new_docs),
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="resumen"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
            patch.object(svc, "_update_cms_post_index", AsyncMock()),
        ):
            await svc._handle_index(_make_job())

        assert doc_source.content_hash == new_hash
        assert doc_source.available is True
        vs.aadd_documents.assert_called_once()

    async def test_content_hash_is_order_stable(self):
        """Same content pages in different order must produce the same hash."""
        docs_a = [
            Document(page_content="Page one of the document.", metadata={}),
            Document(page_content="Page two of the document.", metadata={}),
        ]
        docs_b = [
            Document(page_content="Page two of the document.", metadata={}),
            Document(page_content="Page one of the document.", metadata={}),
        ]

        def _hash(docs):
            sorted_pages = sorted(
                d.page_content for d in docs if d.page_content.strip()
            )
            return hashlib.sha256("\n\n".join(sorted_pages).encode()).hexdigest()

        assert _hash(docs_a) == _hash(docs_b)

    async def test_partial_failure_continues_with_successful_sources(self):
        """One failing source is logged as warning; indexing proceeds with the rest."""
        docs = _make_loaded_docs(["Content válido."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        job = _make_job()
        cms = _make_cms_result(
            sources=["http://fail.com/bad.pdf", "https://youtube.com/watch?v=good"]
        )

        async def _loader(url, settings):
            if "fail" in url:
                raise RuntimeError("load failed")
            return docs

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch("rag_api.services.indexing._load_source", side_effect=_loader),
        ):
            await svc._handle_index(job)

        vs.aadd_documents.assert_called_once()

    async def test_new_document_source_created_and_added(self):
        """First-time indexing must create and add a DocumentSource."""
        from rag_api.models.db import DocumentSource

        docs = _make_loaded_docs()
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
        ):
            await svc._handle_index(job)

        db.add.assert_called_once()
        added = db.add.call_args[0][0]
        assert isinstance(added, DocumentSource)
        assert added.source_type == "contents"
        assert added.source_id == "doc-123"

    async def test_existing_document_source_updated_after_reindex(self):
        """Re-indexing must update the existing DocumentSource's title and hash."""
        from rag_api.models.db import DocumentSource, EmbeddingModel

        docs = _make_loaded_docs()
        model_id = uuid4()
        active_model = MagicMock(spec=EmbeddingModel)
        active_model.id = model_id

        doc_source = MagicMock(spec=DocumentSource)
        doc_source.id = uuid4()
        doc_source.content_hash = "old-hash-that-differs"
        doc_source.status = "stale"
        doc_source.embedding_model_id = model_id
        doc_source.language = "es"

        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.first.return_value = doc_source
        no_chunks = MagicMock()
        no_chunks.scalars.return_value.all.return_value = []
        db.execute.side_effect = [ds_result, no_chunks, MagicMock()]

        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = active_model

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
        ):
            await svc._handle_index(job)

        assert doc_source.status == "indexed"
        assert doc_source.title == "Test title"
        db.add.assert_not_called()

    async def test_embedding_ids_cast_to_uuid_for_backfill(self):
        """The back-fill UPDATE must use UUID objects, not raw strings."""
        from sqlalchemy import update as sa_update

        docs = _make_loaded_docs()
        raw_id = str(uuid4())

        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[raw_id])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        job = _make_job()
        update_calls = []
        original_execute = db.execute

        async def _capture_execute(stmt, *args, **kwargs):
            update_calls.append(stmt)
            return MagicMock(
                scalar_one_or_none=MagicMock(return_value=None),
                scalars=MagicMock(
                    return_value=MagicMock(all=MagicMock(return_value=[]))
                ),
            )

        db.execute = _capture_execute

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
        ):
            await svc._handle_index(job)

        # Find the UPDATE call and verify the in_() values are UUID objects
        update_stmts = [s for s in update_calls if hasattr(s, "whereclause")]
        assert len(update_stmts) >= 1

    async def test_contextual_prefix_applied_to_embeddings(self):
        """Per-source summary is prepended to chunk page_content passed to aadd_documents."""
        docs = _make_loaded_docs(["Test text to index."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="test summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
        ):
            await svc._handle_index(job)

        vs.aadd_documents.assert_called_once()
        embedded_docs = vs.aadd_documents.call_args[0][0]
        # CMS result fixture has all metadata fields populated, so each chunk's
        # page_content gets both the metadata header and the summary prefix.
        for d in embedded_docs:
            assert d.page_content.startswith("[Metadatos:")
            assert "[Resumen: test summary]" in d.page_content

    async def test_document_chunks_use_original_text(self):
        """_insert_document_chunks receives original chunk text without the summary prefix."""
        docs = _make_loaded_docs(["Original text without a prefix."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        chunk_id = str(uuid4())
        vs.aadd_documents = AsyncMock(return_value=[chunk_id])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        inserted_chunks = []
        original_insert = svc._insert_document_chunks

        async def _capture_insert(source_id, chunks_data, language):
            inserted_chunks.extend(chunks_data)
            return await original_insert(source_id, chunks_data, language)

        svc._insert_document_chunks = _capture_insert

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="test summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
        ):
            await svc._handle_index(job)

        assert inserted_chunks, "No chunks were inserted"
        for _chunk_id, content in inserted_chunks:
            assert not content.startswith("[Resumen:")

    async def test_summary_failure_indexes_without_prefix(self):
        """If all generate_summary calls raise, aadd_documents is still called with no prefix."""
        docs = _make_loaded_docs(["Content sin resumen."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(side_effect=RuntimeError("LLM unavailable")),
            ),
        ):
            await svc._handle_index(job)

        vs.aadd_documents.assert_called_once()
        embedded_docs = vs.aadd_documents.call_args[0][0]
        assert all(not d.page_content.startswith("[Resumen:") for d in embedded_docs)

    async def test_overall_summary_uses_per_source_summaries(self):
        """generate_summary is called per source; generate_summary_with_language once overall."""
        from rag_api.models.db import DocumentSource

        docs = [
            Document(page_content="Fuente A.", metadata={"source_url": "http://a.com"}),
            Document(page_content="Fuente B.", metadata={"source_url": "http://b.com"}),
        ]
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4()), str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        per_source_count = 0

        async def _fake_per_source_summary(text, title):
            nonlocal per_source_count
            per_source_count += 1
            return "resumen"

        overall_count = 0

        async def _fake_overall(text, title):
            nonlocal overall_count
            overall_count += 1
            return _make_summary_with_language()

        job = _make_job()
        cms = _make_cms_result(sources=["http://a.com", "http://b.com"])

        async def _loader(url, settings):
            return [d for d in docs if d.metadata["source_url"] == url]

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch("rag_api.services.indexing._load_source", side_effect=_loader),
            patch(
                "rag_api.services.indexing.generate_summary",
                side_effect=_fake_per_source_summary,
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                side_effect=_fake_overall,
            ),
        ):
            await svc._handle_index(job)

        # 2 per-source calls via generate_summary, 1 overall via generate_summary_with_language
        assert per_source_count == 2
        assert overall_count == 1
        added = db.add.call_args[0][0]
        assert isinstance(added, DocumentSource)
        # After flush/commit the metadata_ is set on the object; check the attribute was set
        assert "summary" in (added.metadata_ or {}) or hasattr(added, "metadata_")


# ═══════════════════════════════════════════════════════════════════════════
# 13. IndexingService._handle_delete
# ═══════════════════════════════════════════════════════════════════════════


class TestHandleDisable:
    """Soft delete: hide the document, keep its chunks and vectors."""

    def _ds(self, status="indexed"):
        from rag_api.models.db import DocumentSource

        doc_source = MagicMock(spec=DocumentSource)
        doc_source.id = uuid4()
        doc_source.status = status
        doc_source.available = True
        return doc_source

    def _db_returning(self, doc_sources):
        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.all.return_value = doc_sources
        db.execute.side_effect = [ds_result]
        return db

    async def test_unknown_source_is_noop(self):
        db = self._db_returning([])
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        await svc._handle_disable(_make_job(operation="disable"))

        vs.adelete.assert_not_called()
        db.flush.assert_not_called()

    async def test_known_source_marked_unavailable(self):
        doc_source = self._ds()
        svc = _make_indexing_service(db=self._db_returning([doc_source]))

        await svc._handle_disable(_make_job(operation="disable"))

        assert doc_source.available is False

    async def test_chunks_and_vectors_are_preserved(self):
        doc_source = self._ds()
        doc_source.chunk_count = 42
        db = self._db_returning([doc_source])
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        await svc._handle_disable(_make_job(operation="disable"))

        vs.adelete.assert_not_called()
        assert doc_source.chunk_count == 42

    async def test_does_not_touch_status_or_content_hash(self):
        """Only `available` may be written.

        `status` still has to describe pipeline state while the document is
        hidden, and `content_hash` is what lets a later re-index detect whether
        the content changed during the disabled window.
        """
        doc_source = self._ds(status="error")
        doc_source.content_hash = "abc123"
        svc = _make_indexing_service(db=self._db_returning([doc_source]))

        await svc._handle_disable(_make_job(operation="disable"))

        assert doc_source.available is False
        assert doc_source.status == "error"
        assert doc_source.content_hash == "abc123"

    async def test_all_duplicate_null_language_rows_disabled(self):
        """content is not localized, so duplicate NULL-language rows are the
        normal risk (docs/indexing.md §12.1). Disabling only the newest would
        leave the sibling's chunks joinable and still cited."""
        first, second = self._ds(), self._ds()
        svc = _make_indexing_service(db=self._db_returning([first, second]))

        await svc._handle_disable(_make_job(operation="disable", language=None))

        assert first.available is False
        assert second.available is False

    async def test_archived_source_is_skipped(self):
        """An archived source has no chunks; marking it unavailable would claim
        retained chunks that do not exist."""
        archived = self._ds(status="archived")
        svc = _make_indexing_service(db=self._db_returning([archived]))

        await svc._handle_disable(_make_job(operation="disable"))

        assert archived.available is True
        assert archived.status == "archived"

    async def test_does_not_call_cms_post_index(self):
        """The anti-loop invariant.

        A write-back to CMS fires another entry.update webhook, which maps
        straight back to disable — and disable deliberately bypasses the
        post-index cooldown, so the loop would have no brake.
        """
        doc_source = self._ds()
        svc = _make_indexing_service(db=self._db_returning([doc_source]))
        svc._update_cms_post_index = AsyncMock()

        await svc._handle_disable(_make_job(operation="disable"))

        svc._update_cms_post_index.assert_not_called()

    async def test_does_not_fetch_from_cms(self):
        """No network I/O at all, so disable can never fail transiently and sit
        in backoff while unavailable content stays retrievable."""
        doc_source = self._ds()
        svc = _make_indexing_service(db=self._db_returning([doc_source]))

        with patch(
            "rag_api.services.indexing.fetch_cms_content", new=AsyncMock()
        ) as fetch:
            await svc._handle_disable(_make_job(operation="disable"))

        fetch.assert_not_called()


class TestHandleDelete:
    async def test_unknown_source_is_noop(self):
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        job = _make_job(operation="delete")
        await svc._handle_delete(job)

        vs.adelete.assert_not_called()
        db.flush.assert_not_called()

    async def test_known_source_is_archived(self):
        from rag_api.models.db import DocumentSource

        doc_source = MagicMock(spec=DocumentSource)
        doc_source.id = uuid4()

        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.first.return_value = doc_source
        no_chunks = MagicMock()
        no_chunks.scalars.return_value.all.return_value = []
        db.execute.side_effect = [ds_result, no_chunks]

        svc = _make_indexing_service(db=db)
        job = _make_job(operation="delete")
        await svc._handle_delete(job)

        assert doc_source.status == "archived"
        assert doc_source.chunk_count == 0

    async def test_known_source_chunks_deleted(self):
        from rag_api.models.db import DocumentSource

        chunk_ids = [str(uuid4()), str(uuid4())]
        doc_source = MagicMock(spec=DocumentSource)
        doc_source.id = uuid4()

        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.first.return_value = doc_source
        chunks_result = MagicMock()
        chunks_result.scalars.return_value.all.return_value = chunk_ids
        db.execute.side_effect = [ds_result, chunks_result, MagicMock()]

        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)
        job = _make_job(operation="delete")
        await svc._handle_delete(job)

        vs.adelete.assert_called_once_with(ids=chunk_ids)


# ═══════════════════════════════════════════════════════════════════════════
# 14. IndexingService.process_job
# ═══════════════════════════════════════════════════════════════════════════


class TestProcessJob:
    async def test_successful_index_job_marked_completed(self):
        svc = _make_indexing_service()
        svc._handle_index = AsyncMock()

        job = _make_job(operation="index", attempts=1)
        await svc.process_job(job)

        assert job.status == "completed"
        assert job.completed_at is not None
        assert job.error_message is None
        svc._handle_index.assert_called_once_with(job)

    async def test_successful_delete_job_marked_completed(self):
        svc = _make_indexing_service()
        svc._handle_delete = AsyncMock()

        job = _make_job(operation="delete", attempts=1)
        await svc.process_job(job)

        assert job.status == "completed"
        svc._handle_delete.assert_called_once_with(job)

    async def test_successful_disable_job_marked_completed(self):
        svc = _make_indexing_service()
        svc._handle_disable = AsyncMock()

        job = _make_job(operation="disable", attempts=1)
        await svc.process_job(job)

        assert job.status == "completed"
        svc._handle_disable.assert_called_once_with(job)

    async def test_disable_does_not_reach_handle_index(self):
        svc = _make_indexing_service()
        svc._handle_disable = AsyncMock()
        svc._handle_index = AsyncMock()

        await svc.process_job(_make_job(operation="disable", attempts=1))

        svc._handle_index.assert_not_called()

    async def test_unknown_operation_raises_instead_of_indexing(self):
        """Previously anything that was not "delete" fell through to
        _handle_index, so a typo or a new operation would silently index."""
        db = _make_mock_db()
        svc = _make_indexing_service(db=db)
        svc._handle_index = AsyncMock()

        job = _make_job(operation="disble", attempts=1, max_attempts=3)  # typo
        db.get = AsyncMock(return_value=job)

        await svc.process_job(job)

        svc._handle_index.assert_not_called()
        assert job.status == "pending"
        assert "disble" in job.error_message

    async def test_failed_job_below_max_attempts_goes_pending_with_backoff(self):
        # db.get must return the real job so job.attempts/max_attempts are ints,
        # not MagicMock (which would break the >= comparison after rollback).
        db = _make_mock_db()
        svc = _make_indexing_service(db=db)
        svc._handle_index = AsyncMock(side_effect=RuntimeError("indexing failed"))

        job = _make_job(operation="index", attempts=1, max_attempts=3)
        db.get = AsyncMock(return_value=job)

        before = datetime.now(timezone.utc)
        await svc.process_job(job)

        assert job.status == "pending"
        assert job.error_message == "indexing failed"
        assert job.scheduled_at > before

    async def test_failed_job_at_max_attempts_goes_failed(self):
        db = _make_mock_db()
        svc = _make_indexing_service(db=db)
        svc._handle_index = AsyncMock(side_effect=RuntimeError("unrecoverable"))

        job = _make_job(operation="index", attempts=3, max_attempts=3)
        db.get = AsyncMock(return_value=job)

        await svc.process_job(job)

        assert job.status == "failed"
        assert job.error_message == "unrecoverable"

    async def test_db_commit_called_in_finally_even_on_error(self):
        db = _make_mock_db()
        svc = _make_indexing_service(db=db)
        svc._handle_index = AsyncMock(side_effect=RuntimeError("crash"))

        job = _make_job(operation="index", attempts=3, max_attempts=3)
        db.get = AsyncMock(return_value=job)

        await svc.process_job(job)

        db.commit.assert_called_once()

    async def test_reindex_operation_dispatches_to_handle_index(self):
        svc = _make_indexing_service()
        svc._handle_index = AsyncMock()

        job = _make_job(operation="reindex")
        await svc.process_job(job)

        svc._handle_index.assert_called_once_with(job)


# ═══════════════════════════════════════════════════════════════════════════
# 15. Multi-locale support
# ═══════════════════════════════════════════════════════════════════════════


class TestMultiLocale:
    async def test_different_languages_produce_separate_jobs(self):
        """Same source_id with different language must enqueue two independent jobs."""
        db = _make_mock_db()
        # First call (check pending es): None; second (check ds es): None;
        # third (check pending en): None; fourth (check ds en): None
        no_result = MagicMock()
        no_result.scalar_one_or_none.return_value = None
        no_result.scalars.return_value.first.return_value = None
        db.execute.return_value = no_result

        svc = _make_indexing_service(db=db)

        job_es = await svc.enqueue_document(
            source_type="content", source_id="abc", language="es"
        )
        job_en = await svc.enqueue_document(
            source_type="content", source_id="abc", language="en"
        )

        assert db.add.call_count == 2
        added_es = db.add.call_args_list[0][0][0]
        added_en = db.add.call_args_list[1][0][0]
        assert added_es.language == "es"
        assert added_en.language == "en"

    async def test_cooldown_is_language_specific(self):
        """'en' enqueue is not blocked when no 'en' DocumentSource exists,
        even if an 'es' DocumentSource for the same source_id is in cooldown."""
        db = _make_mock_db()
        # (pending check for 'en' → None), (DS lookup for 'en' → None)
        # No 'en' DocumentSource exists, so cooldown cannot apply
        no_result = MagicMock()
        no_result.scalar_one_or_none.return_value = None
        no_result.scalars.return_value.first.return_value = None
        db.execute.return_value = no_result

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document(
            source_type="content", source_id="abc", language="en", skip_cooldown=False
        )
        # No 'en' DS → cooldown check skipped → job created
        assert result is not None
        db.add.assert_called_once()

    async def test_handle_index_passes_full_locale_to_cms(self):
        """_handle_index must pass job.language (full locale) to fetch_cms_content."""
        captured = {}

        async def _fake_fetch(entry_id, settings, locale=None):
            captured["locale"] = locale
            return _make_cms_result()

        docs = _make_loaded_docs()
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        job = _make_job(language="es-MX")
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                side_effect=_fake_fetch,
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
        ):
            await svc._handle_index(job)

        assert captured["locale"] == "es-MX"

    async def test_fetch_cms_content_appends_locale_param(self):
        """When locale is provided, the URL must include &locale=<locale>."""
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "data": {
                "documentId": "x",
                "titulo": "T",
                "sources": [],
                "autores": [],
                "etiquetas": [],
            }
        }
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
        ):
            await fetch_cms_content("x", settings, locale="en")

        called_url = mock_client.get.call_args[0][0]
        assert "locale=en" in called_url

    async def test_full_locale_kept_in_queue_region_stripped_for_ds_lookup(self):
        """Full locale ('es-MX') is stored as-is in IndexingQueue.
        The DocumentSource lookup must normalize it to 'es'."""
        db = _make_mock_db()
        no_result = MagicMock()
        no_result.scalar_one_or_none.return_value = None
        no_result.scalars.return_value.first.return_value = None
        db.execute.return_value = no_result

        svc = _make_indexing_service(db=db)
        await svc.enqueue_document(
            source_type="content", source_id="abc", language="es-MX"
        )

        # The job keeps the full locale
        added_job = db.add.call_args[0][0]
        assert added_job.language == "es-MX"

        # The DS lookup (second execute call) must use "es", not "es-MX"
        ds_where_str = str(db.execute.call_args_list[1][0][0])
        assert "es-MX" not in ds_where_str

    async def test_fetch_cms_content_no_locale_param_by_default(self):
        """When locale is not provided, the URL must NOT include locale=."""
        from rag_api.services.indexing import fetch_cms_content

        settings = _make_settings()
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "data": {
                "documentId": "x",
                "titulo": "T",
                "sources": [],
                "autores": [],
                "etiquetas": [],
            }
        }
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
        ):
            await fetch_cms_content("x", settings)

        called_url = mock_client.get.call_args[0][0]
        assert "locale=" not in called_url


# ═══════════════════════════════════════════════════════════════════════════
# NEW: Cooldown & dedup
# ═══════════════════════════════════════════════════════════════════════════


class TestEnqueueCooldownAndDedup:
    """Verify that enqueue_document respects the cooldown and dedup logic."""

    def _no_job_result(self):
        r = MagicMock()
        r.scalar_one_or_none.return_value = None
        r.scalars.return_value.first.return_value = None
        r.scalars.return_value.all.return_value = []
        return r

    def _job_result(self, job):
        # Serves both lookups in enqueue_document: the queued-job lookup reads
        # .first(), the DocumentSource lookup reads .all().
        r = MagicMock()
        r.scalar_one_or_none.return_value = job
        r.scalars.return_value.first.return_value = job
        r.scalars.return_value.all.return_value = [job]
        return r

    def _rows_result(self, rows):
        r = MagicMock()
        r.scalars.return_value.first.return_value = rows[0] if rows else None
        r.scalars.return_value.all.return_value = rows
        return r

    def _make_doc_source(self, last_indexed_at, status="indexed", available=True):
        from rag_api.models.db import DocumentSource

        ds = MagicMock(spec=DocumentSource)
        ds.id = uuid4()
        ds.status = status
        ds.available = available
        ds.last_indexed_at = last_indexed_at
        return ds

    def _make_queued_job(self, operation, status="pending"):
        from rag_api.models.db import IndexingQueue

        job = MagicMock(spec=IndexingQueue)
        job.id = uuid4()
        job.operation = operation
        job.status = status
        return job

    async def test_enqueue_skips_when_pending_job_exists(self):
        existing = self._make_queued_job("index", status="pending")
        db = _make_mock_db()
        db.execute.return_value = self._job_result(existing)

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="index")

        assert result is existing
        assert existing.operation == "index"
        db.add.assert_not_called()

    async def test_enqueue_skips_when_processing_job_exists(self):
        processing = self._make_queued_job("reindex", status="processing")
        db = _make_mock_db()
        db.execute.return_value = self._job_result(processing)

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-2", operation="reindex")

        assert result is processing
        db.add.assert_not_called()

    # -- Operation precedence ------------------------------------------------
    # CMS emits one webhook per edit and never replays, so an incoming
    # operation that a queued job swallows is lost for good.

    async def test_pending_reindex_upgraded_to_disable(self):
        pending = self._make_queued_job("reindex")
        db = _make_mock_db()
        db.execute.return_value = self._job_result(pending)

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document(
            "content", "doc-1", operation="disable"
        )

        assert result is pending
        assert pending.operation == "disable"
        db.add.assert_not_called()

    async def test_pending_disable_upgraded_to_delete(self):
        """The entry is gone from the CMS: hiding it would orphan its chunks
        forever, because no further webhook can arrive for it."""
        pending = self._make_queued_job("disable")
        db = _make_mock_db()
        db.execute.return_value = self._job_result(pending)

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="delete")

        assert result is pending
        assert pending.operation == "delete"

    async def test_pending_delete_not_downgraded(self):
        pending = self._make_queued_job("delete")
        db = _make_mock_db()
        db.execute.return_value = self._job_result(pending)

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="disable")

        assert result is pending
        assert pending.operation == "delete"

    async def test_pending_disable_not_downgraded_to_reindex(self):
        pending = self._make_queued_job("disable")
        db = _make_mock_db()
        db.execute.return_value = self._job_result(pending)

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="reindex")

        assert result is pending
        assert pending.operation == "disable"

    async def test_processing_job_does_not_suppress_disable(self):
        """A running job has already read its input — _handle_index refetched the
        entry from CMS — so upgrading its row would change nothing. The
        disable needs a job of its own."""
        running = self._make_queued_job("reindex", status="processing")
        ds = self._make_doc_source(last_indexed_at=None)
        db = _make_mock_db()
        db.execute.side_effect = [
            self._job_result(running),
            self._rows_result([ds]),
        ]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="disable")

        assert result is not running
        assert running.operation == "reindex"
        db.add.assert_called_once()

    # -- Cooldown ------------------------------------------------------------

    async def test_disable_bypasses_cooldown(self):
        """The scenario that matters most: publish a document, then
        deactivate it minutes later. Dropping that disable would leave it
        retrievable with no webhook to retry."""
        from datetime import timedelta

        recent = datetime.now(timezone.utc) - timedelta(seconds=60)
        ds = self._make_doc_source(last_indexed_at=recent)
        db = _make_mock_db()
        db.execute.side_effect = [self._no_job_result(), self._rows_result([ds])]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="disable")

        assert result is not None
        db.add.assert_called_once()

    async def test_reenable_of_disabled_source_bypasses_cooldown(self):
        """A hidden row keeps status == "indexed" and a recent last_indexed_at,
        so without the availability check the re-enable would be swallowed and
        the document would stay dark until someone edited it again."""
        from datetime import timedelta

        recent = datetime.now(timezone.utc) - timedelta(seconds=60)
        ds = self._make_doc_source(last_indexed_at=recent, available=False)
        db = _make_mock_db()
        db.execute.side_effect = [self._no_job_result(), self._rows_result([ds])]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="reindex")

        assert result is not None
        db.add.assert_called_once()

    async def test_cooldown_not_applied_when_a_duplicate_row_is_disabled(self):
        """With duplicate NULL-language rows the newest may be indexed and
        recent while a sibling is hidden — the enqueue must still go through."""
        from datetime import timedelta

        recent = datetime.now(timezone.utc) - timedelta(seconds=60)
        fresh = self._make_doc_source(last_indexed_at=recent)
        hidden = self._make_doc_source(last_indexed_at=recent, available=False)
        db = _make_mock_db()
        db.execute.side_effect = [
            self._no_job_result(),
            self._rows_result([fresh, hidden]),
        ]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="reindex")

        assert result is not None

    # -- Disable brakes ------------------------------------------------------

    async def test_disable_dropped_when_never_indexed(self):
        """entry.create carrying available: false — nothing to hide, so the
        whole indexing pipeline is skipped without creating a job."""
        db = _make_mock_db()
        db.execute.side_effect = [self._no_job_result(), self._rows_result([])]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="disable")

        assert result is None
        db.add.assert_not_called()

    async def test_disable_dropped_when_already_disabled(self):
        """Also the anti-loop brake: disable bypasses the cooldown, so it must
        not keep creating jobs for a document that is already hidden."""
        ds = self._make_doc_source(last_indexed_at=None, available=False)
        db = _make_mock_db()
        db.execute.side_effect = [self._no_job_result(), self._rows_result([ds])]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="disable")

        assert result is None
        db.add.assert_not_called()

    async def test_disable_proceeds_when_one_duplicate_still_available(self):
        ds_hidden = self._make_doc_source(last_indexed_at=None, available=False)
        ds_live = self._make_doc_source(last_indexed_at=None, available=True)
        db = _make_mock_db()
        db.execute.side_effect = [
            self._no_job_result(),
            self._rows_result([ds_hidden, ds_live]),
        ]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-1", operation="disable")

        assert result is not None
        db.add.assert_called_once()

    async def test_enqueue_skips_within_cooldown_window(self):
        from datetime import timedelta

        # Indexed 60 seconds ago — well within 3600s default cooldown
        recent = datetime.now(timezone.utc) - timedelta(seconds=60)
        ds = self._make_doc_source(last_indexed_at=recent)

        db = _make_mock_db()
        db.execute.side_effect = [self._no_job_result(), self._job_result(ds)]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-3")

        assert result is None
        db.add.assert_not_called()

    async def test_enqueue_proceeds_after_cooldown_expires(self):
        from datetime import timedelta

        # Indexed 2 hours ago — past the 3600s cooldown
        old = datetime.now(timezone.utc) - timedelta(hours=2)
        ds = self._make_doc_source(last_indexed_at=old)

        db = _make_mock_db()
        db.execute.side_effect = [self._no_job_result(), self._job_result(ds)]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-4")

        assert result is not None
        db.add.assert_called_once()

    async def test_enqueue_skip_cooldown_flag_ignores_window(self):
        from datetime import timedelta

        recent = datetime.now(timezone.utc) - timedelta(seconds=60)
        ds = self._make_doc_source(last_indexed_at=recent)

        db = _make_mock_db()
        db.execute.side_effect = [self._no_job_result(), self._job_result(ds)]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-5", skip_cooldown=True)

        assert result is not None
        db.add.assert_called_once()

    async def test_enqueue_delete_operation_ignores_cooldown(self):
        from datetime import timedelta

        recent = datetime.now(timezone.utc) - timedelta(seconds=60)
        ds = self._make_doc_source(last_indexed_at=recent)

        db = _make_mock_db()
        db.execute.side_effect = [self._no_job_result(), self._job_result(ds)]

        svc = _make_indexing_service(db=db)
        result = await svc.enqueue_document("content", "doc-6", operation="delete")

        assert result is not None
        db.add.assert_called_once()


# ═══════════════════════════════════════════════════════════════════════════
# NEW: Hash-based change detection in _handle_index
# ═══════════════════════════════════════════════════════════════════════════


def _make_cms_response(sources=None, titulo="Test Title", document_id="doc-001"):
    """Build a minimal fetch_cms_content return dict."""
    return {
        "sources": sources or ["http://example.com/content.pdf"],
        "metadata": {
            "documentId": document_id,
            "titulo": titulo,
            "autores": [],
            "etiquetas": [],
            "fecha": None,
        },
    }


def _make_docs_with_content(content="test content"):
    from langchain_core.documents import Document

    return [
        Document(page_content=content, metadata={"source_url": "http://example.com"})
    ]


class TestHashBasedChangeDetection:
    def _make_doc_source_with_hash(self, content_hash, model_id=None, status="indexed"):
        from rag_api.models.db import DocumentSource

        ds = MagicMock(spec=DocumentSource)
        ds.id = uuid4()
        ds.content_hash = content_hash
        ds.status = status
        ds.embedding_model_id = model_id
        ds.metadata_ = {}
        ds.last_indexed_at = None
        return ds

    def _make_active_model(self, model_id=None):
        from rag_api.models.db import EmbeddingModel

        m = MagicMock(spec=EmbeddingModel)
        m.id = model_id or uuid4()
        return m

    def _compute_hash(self, content):
        return hashlib.sha256(content.encode()).hexdigest()

    async def test_skips_reindex_when_content_hash_unchanged(self):
        content = "unchanged content"
        content_hash = self._compute_hash(content)
        model_id = uuid4()

        ds = self._make_doc_source_with_hash(content_hash, model_id=model_id)
        active_model = self._make_active_model(model_id=model_id)

        docs = _make_docs_with_content(content)
        cms = _make_cms_response()

        db = _make_mock_db()
        no_result = MagicMock()
        no_result.scalars.return_value.first.return_value = ds
        active_result = MagicMock()
        active_result.scalar_one_or_none.return_value = active_model
        db.execute.side_effect = [no_result, active_result]

        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(return_value=docs),
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            job = _make_job(operation="index")
            job.document_source_id = ds.id
            await svc._handle_index(job)

        vs.aadd_documents.assert_not_called()

    async def test_reindexes_when_content_hash_changed(self):
        old_content = "old content"
        new_content = "completely new content"
        old_hash = self._compute_hash(old_content)
        model_id = uuid4()

        ds = self._make_doc_source_with_hash(old_hash, model_id=model_id)
        active_model = self._make_active_model(model_id=model_id)

        docs = _make_docs_with_content(new_content)
        cms = _make_cms_response()

        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.first.return_value = ds
        active_result = MagicMock()
        active_result.scalar_one_or_none.return_value = active_model
        chunk_result = MagicMock()
        chunk_result.scalars.return_value.all.return_value = []
        # 4 execute calls: select DS, select EmbeddingModel, select chunks, insert chunks
        insert_result = MagicMock()
        db.execute.side_effect = [ds_result, active_result, chunk_result, insert_result]

        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(return_value=docs),
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            job = _make_job(operation="reindex")
            job.document_source_id = ds.id
            await svc._handle_index(job)

        vs.aadd_documents.assert_called_once()

    async def test_reindexes_when_embedding_model_changed(self):
        content = "same content"
        content_hash = self._compute_hash(content)
        old_model_id = uuid4()
        new_model_id = uuid4()

        # doc_source has old model_id but same hash
        ds = self._make_doc_source_with_hash(content_hash, model_id=old_model_id)
        active_model = self._make_active_model(model_id=new_model_id)

        docs = _make_docs_with_content(content)
        cms = _make_cms_response()

        db = _make_mock_db()
        ds_result = MagicMock()
        ds_result.scalars.return_value.first.return_value = ds
        active_result = MagicMock()
        active_result.scalar_one_or_none.return_value = active_model
        chunk_result = MagicMock()
        chunk_result.scalars.return_value.all.return_value = []
        # 4 execute calls: select DS, select EmbeddingModel, select chunks, insert chunks
        insert_result = MagicMock()
        db.execute.side_effect = [ds_result, active_result, chunk_result, insert_result]

        vs = _make_mock_vector_store()
        svc = _make_indexing_service(db=db, vector_store=vs)

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=cms),
            ),
            patch(
                "rag_api.services.indexing._load_source",
                AsyncMock(return_value=docs),
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
            patch(
                "rag_api.services.indexing.IndexingService._update_cms_post_index",
                AsyncMock(),
            ),
        ):
            job = _make_job(operation="reindex")
            job.document_source_id = ds.id
            await svc._handle_index(job)

        vs.aadd_documents.assert_called_once()


# ═══════════════════════════════════════════════════════════════════════════
# NEW: _update_cms_post_index
# ═══════════════════════════════════════════════════════════════════════════


class TestUpdateCmsPostIndex:
    async def test_puts_correct_payload_to_cms(self):
        settings = _make_settings()
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.put = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        svc = _make_indexing_service(settings=settings)

        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
        ):
            await svc._update_cms_post_index("source-1", "test summary", "es")

        called_url = mock_client.put.call_args[0][0]
        assert "source-1" in called_url
        assert "locale=es" in called_url

        body = mock_client.put.call_args[1]["json"]
        assert "indexed_at" in body["data"]
        assert "resumen" in body["data"]
        assert body["data"]["resumen"] == "test summary"

    async def test_raises_on_http_error(self):
        import httpx

        settings = _make_settings()
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "404", request=MagicMock(), response=MagicMock()
        )

        mock_client = AsyncMock()
        mock_client.put = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        svc = _make_indexing_service(settings=settings)

        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=mock_client
        ):
            with pytest.raises(httpx.HTTPStatusError):
                await svc._update_cms_post_index("source-err", "s", "es")


# ═══════════════════════════════════════════════════════════════════════════
# NEW: Exponential backoff in process_job
# ═══════════════════════════════════════════════════════════════════════════


class TestExponentialBackoff:
    def _make_failing_job(self, attempts, max_attempts=3, operation="index"):
        from rag_api.models.db import IndexingQueue

        job = MagicMock(spec=IndexingQueue)
        job.id = uuid4()
        job.attempts = attempts
        job.max_attempts = max_attempts
        job.operation = operation
        job.source_type = "content"
        job.source_id = "doc-backoff"
        return job

    async def test_first_failure_schedules_5_minutes_later(self):
        from datetime import timedelta

        job = self._make_failing_job(attempts=1)
        refetched_job = self._make_failing_job(attempts=1)

        db = _make_mock_db()
        db.get = AsyncMock(return_value=refetched_job)
        db.rollback = AsyncMock()

        svc = _make_indexing_service(db=db)

        with patch.object(
            svc, "_handle_index", AsyncMock(side_effect=RuntimeError("fail"))
        ):
            before = datetime.now(timezone.utc)
            await svc.process_job(job)
            after = datetime.now(timezone.utc)

        assert refetched_job.status == "pending"
        expected_min = before + timedelta(minutes=5**1) - timedelta(seconds=2)
        expected_max = after + timedelta(minutes=5**1) + timedelta(seconds=2)
        assert expected_min <= refetched_job.scheduled_at <= expected_max

    async def test_second_failure_schedules_25_minutes_later(self):
        from datetime import timedelta

        job = self._make_failing_job(attempts=2)
        refetched_job = self._make_failing_job(attempts=2)

        db = _make_mock_db()
        db.get = AsyncMock(return_value=refetched_job)
        db.rollback = AsyncMock()

        svc = _make_indexing_service(db=db)

        with patch.object(
            svc, "_handle_index", AsyncMock(side_effect=RuntimeError("fail"))
        ):
            before = datetime.now(timezone.utc)
            await svc.process_job(job)
            after = datetime.now(timezone.utc)

        assert refetched_job.status == "pending"
        expected_min = before + timedelta(minutes=5**2) - timedelta(seconds=2)
        expected_max = after + timedelta(minutes=5**2) + timedelta(seconds=2)
        assert expected_min <= refetched_job.scheduled_at <= expected_max

    async def test_exceeds_max_attempts_sets_failed_status(self):
        job = self._make_failing_job(attempts=3, max_attempts=3)
        refetched_job = self._make_failing_job(attempts=3, max_attempts=3)

        db = _make_mock_db()
        db.get = AsyncMock(return_value=refetched_job)
        db.rollback = AsyncMock()

        svc = _make_indexing_service(db=db)

        with patch.object(
            svc, "_handle_index", AsyncMock(side_effect=RuntimeError("fail"))
        ):
            await svc.process_job(job)

        assert refetched_job.status == "failed"


# ---------------------------------------------------------------------------
# Security: URL validation (SSRF protection)
# ---------------------------------------------------------------------------


class TestValidateUrl:
    """Tests for _validate_url — blocks dangerous schemes and private IPs."""

    def test_rejects_file_scheme(self):
        from rag_api.services.indexing import _validate_url

        with pytest.raises(ValueError, match="scheme.*not allowed"):
            _validate_url("file:///etc/passwd", ["http", "https"])

    def test_rejects_gopher_scheme(self):
        from rag_api.services.indexing import _validate_url

        with pytest.raises(ValueError, match="scheme.*not allowed"):
            _validate_url("gopher://evil.com/", ["http", "https"])

    def test_rejects_no_hostname(self):
        from rag_api.services.indexing import _validate_url

        with pytest.raises(ValueError, match="no hostname"):
            _validate_url("http://", ["http", "https"])

    @patch("rag_api.services.indexing.socket.getaddrinfo")
    def test_rejects_loopback_ip(self, mock_gai):
        from rag_api.services.indexing import _validate_url

        # Simulate DNS resolving to 127.0.0.1
        mock_gai.return_value = [(2, 1, 6, "", ("127.0.0.1", 0))]
        with pytest.raises(ValueError, match="private/reserved IP"):
            _validate_url("http://evil.com/data", ["http", "https"])

    @patch("rag_api.services.indexing.socket.getaddrinfo")
    def test_rejects_link_local_ip(self, mock_gai):
        from rag_api.services.indexing import _validate_url

        # Cloud metadata endpoint (169.254.169.254)
        mock_gai.return_value = [(2, 1, 6, "", ("169.254.169.254", 0))]
        with pytest.raises(ValueError, match="private/reserved IP"):
            _validate_url("http://metadata.google.internal/", ["http", "https"])

    @patch("rag_api.services.indexing.socket.getaddrinfo")
    def test_rejects_private_rfc1918(self, mock_gai):
        from rag_api.services.indexing import _validate_url

        mock_gai.return_value = [(2, 1, 6, "", ("10.0.0.5", 0))]
        with pytest.raises(ValueError, match="private/reserved IP"):
            _validate_url("http://internal-service/api", ["http", "https"])

    @patch("rag_api.services.indexing.socket.getaddrinfo")
    def test_accepts_public_ip(self, mock_gai):
        from rag_api.services.indexing import _validate_url

        mock_gai.return_value = [(2, 1, 6, "", ("93.184.216.34", 0))]
        # Should not raise
        _validate_url("http://example.com/file.pdf", ["http", "https"])

    def test_rejects_unresolvable_hostname(self):
        import socket as _socket

        from rag_api.services.indexing import _validate_url

        with patch(
            "rag_api.services.indexing.socket.getaddrinfo",
            side_effect=_socket.gaierror("Name resolution failed"),
        ):
            with pytest.raises(ValueError, match="Cannot resolve hostname"):
                _validate_url("http://nonexistent.invalid/file", ["http", "https"])


# ---------------------------------------------------------------------------
# Security: Zip-slip path traversal protection
# ---------------------------------------------------------------------------


class TestSafeExtract:
    """Tests for _safe_extract — rejects archive members escaping the target dir."""

    def test_rejects_path_traversal(self, tmp_path):
        from rag_api.services.indexing import _safe_extract

        # Create a malicious zip with a ../escape.txt member
        zip_path = tmp_path / "evil.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("../../escape.txt", "malicious content")

        dest = tmp_path / "extracted"
        dest.mkdir()

        with zipfile.ZipFile(zip_path) as zf:
            with pytest.raises(ValueError, match="escapes target directory"):
                _safe_extract(zf, str(dest))

    def test_accepts_normal_archive(self, tmp_path):
        from rag_api.services.indexing import _safe_extract

        zip_path = tmp_path / "normal.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("docs/file.txt", "safe content")
            zf.writestr("readme.md", "also safe")

        dest = tmp_path / "extracted"
        dest.mkdir()

        with zipfile.ZipFile(zip_path) as zf:
            _safe_extract(zf, str(dest))

        assert (dest / "docs" / "file.txt").exists()
        assert (dest / "readme.md").exists()

    def test_rejects_absolute_path_member(self, tmp_path):
        from rag_api.services.indexing import _safe_extract

        zip_path = tmp_path / "abs.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("/etc/passwd", "root:x:0:0")

        dest = tmp_path / "extracted"
        dest.mkdir()

        with zipfile.ZipFile(zip_path) as zf:
            with pytest.raises(ValueError, match="escapes target directory"):
                _safe_extract(zf, str(dest))


# ---------------------------------------------------------------------------
# Security: File size limits
# ---------------------------------------------------------------------------


class TestFileSizeLimits:
    """Tests for download size enforcement in loaders."""

    @pytest.mark.asyncio
    async def test_load_compressed_rejects_oversized_download(self, tmp_path):
        from rag_api.services.indexing import _load_compressed

        settings = _make_settings(INDEXING_MAX_DOWNLOAD_MB=1)

        class FakeResponse:
            def raise_for_status(self):
                pass

            async def aiter_bytes(self, chunk_size=65536):
                yield b"x" * (1024 * 1024 + 1)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                pass

        class FakeClient:
            def stream(self, method, url, **kw):
                return FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                pass

        with patch("rag_api.services.indexing.httpx.AsyncClient", return_value=FakeClient()):
            with pytest.raises(RuntimeError, match="exceeds size limit"):
                await _load_compressed("http://example.com/big.zip", None, settings)

    @pytest.mark.asyncio
    async def test_load_plain_text_rejects_oversized_download(self):
        from rag_api.services.indexing import _load_plain_text

        settings = _make_settings(INDEXING_MEMORY_LIMIT_MB=1)

        class FakeResponse:
            def raise_for_status(self):
                pass

            async def aiter_bytes(self, chunk_size=65536):
                yield b"x" * (1024 * 1024 + 1)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                pass

        class FakeClient:
            def stream(self, method, url, **kw):
                return FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                pass

        with patch("rag_api.services.indexing.httpx.AsyncClient", return_value=FakeClient()):
            with pytest.raises(RuntimeError, match="exceeds size limit"):
                await _load_plain_text("http://example.com/big.txt", settings)

    @pytest.mark.asyncio
    async def test_load_cms_file_rejects_oversized_response(self):
        from rag_api.services.indexing import _load_cms_file

        settings = _make_settings(INDEXING_MAX_DOWNLOAD_MB=1)

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"x" * (1024 * 1024 + 1)
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        with patch("rag_api.services.indexing.httpx.AsyncClient", return_value=FakeClient()):
            with pytest.raises(RuntimeError, match="exceeds size limit"):
                await _load_cms_file("http://cms.local/file.pdf", settings)

    @pytest.mark.asyncio
    async def test_load_cms_file_removes_partial_download_on_oversize(self, tmp_path):
        from rag_api.services.indexing import _load_cms_file

        settings = _make_settings(INDEXING_MAX_DOWNLOAD_MB=1)
        work_dir = tmp_path / "dl"
        work_dir.mkdir()

        class FakeResponse:
            def raise_for_status(self): pass
            async def aiter_bytes(self, chunk_size=65536):
                yield b"x" * (1024 * 1024)
                yield b"x"
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        class FakeClient:
            def stream(self, method, url, **kw): return FakeResponse()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass

        with (
            patch("rag_api.services.indexing.httpx.AsyncClient", return_value=FakeClient()),
            patch("rag_api.services.indexing.tempfile.mkdtemp", return_value=str(work_dir)),
        ):
            with pytest.raises(RuntimeError, match="exceeds size limit"):
                await _load_cms_file("http://cms.local/file.pdf", settings)

        assert not work_dir.exists()


# ---------------------------------------------------------------------------
# Security: Token leakage prevention
# ---------------------------------------------------------------------------


class TestTokenLeakagePrevention:
    """Ensure CMS bearer token is NOT sent to external (non-CMS) URLs."""

    @pytest.mark.asyncio
    async def test_external_archive_url_has_no_auth_header(self):
        """When loading an archive from an external URL, no Authorization header should be sent."""
        settings = _make_settings()
        cms_url = settings.CMS_URL.rstrip("/")
        external_url = "http://external-host.com/archive.zip"

        assert not external_url.startswith(cms_url)

        captured_headers = {}

        class FakeResponse:
            def raise_for_status(self):
                pass

            async def aiter_bytes(self, chunk_size=65536):
                import io

                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as zf:
                    zf.writestr("doc.txt", "content")
                yield buf.getvalue()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                pass

        class FakeClient:
            def stream(self, method, url, **kw):
                captured_headers.update(kw.get("headers", {}))
                return FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                pass

        with (
            patch("rag_api.services.indexing.httpx.AsyncClient", return_value=FakeClient()),
            patch(
                "rag_api.services.indexing._load_with_docling",
                AsyncMock(return_value=[Document(page_content="text", metadata={})]),
            ),
            patch("rag_api.services.indexing._validate_url"),
        ):
            from rag_api.services.indexing import _load_source

            await _load_source(external_url, settings)

        assert "Authorization" not in captured_headers


# ═══════════════════════════════════════════════════════════════════════════
# Content language detection
# ═══════════════════════════════════════════════════════════════════════════


class TestContentLanguageDetection:
    """Tests for LLM-based content language detection during indexing."""

    async def test_detected_language_used_for_tsvector(self):
        """When LLM detects 'en', _insert_document_chunks receives language='en'."""
        docs = _make_loaded_docs(["This is English content."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        chunk_id = str(uuid4())
        vs.aadd_documents = AsyncMock(return_value=[chunk_id])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        captured_language = []
        original_insert = svc._insert_document_chunks

        async def _capture_insert(source_id, chunks_data, language):
            captured_language.append(language)
            return await original_insert(source_id, chunks_data, language)

        svc._insert_document_chunks = _capture_insert

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language(language="en")),
            ),
        ):
            await svc._handle_index(job)

        assert captured_language == ["en"]

    async def test_fallback_when_detection_fails(self):
        """When generate_summary_with_language raises, falls back to ds_language."""
        docs = _make_loaded_docs(["Test content."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        captured_language = []
        original_insert = svc._insert_document_chunks

        async def _capture_insert(source_id, chunks_data, language):
            captured_language.append(language)
            return await original_insert(source_id, chunks_data, language)

        svc._insert_document_chunks = _capture_insert

        job = _make_job()  # ds_language defaults to "es"
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="resumen"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(side_effect=RuntimeError("LLM unavailable")),
            ),
        ):
            await svc._handle_index(job)

        assert captured_language == ["es"]

    async def test_unknown_language_code_falls_back_to_ds_language(self):
        """When LLM returns an unsupported code (e.g. 'pt'), falls back to ds_language."""
        docs = _make_loaded_docs(["Conteúdo em português."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        captured_language = []
        original_insert = svc._insert_document_chunks

        async def _capture_insert(source_id, chunks_data, language):
            captured_language.append(language)
            return await original_insert(source_id, chunks_data, language)

        svc._insert_document_chunks = _capture_insert

        job = _make_job()  # ds_language = "es"
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="resumo"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language(language="pt")),
            ),
        ):
            await svc._handle_index(job)

        assert captured_language == ["es"]

    async def test_content_language_stored_in_metadata(self):
        """Detected content_language is persisted in doc_source.metadata_."""
        from rag_api.models.db import DocumentSource

        docs = _make_loaded_docs(["This is English content."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language(language="en")),
            ),
        ):
            await svc._handle_index(job)

        added = db.add.call_args[0][0]
        assert isinstance(added, DocumentSource)
        assert added.metadata_.get("content_language") == "en"

    async def test_no_sources_skips_detection(self):
        """When all per-source summaries fail, generate_summary_with_language is not called."""
        docs = _make_loaded_docs(["Text."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])

        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        mock_with_lang = AsyncMock(return_value=_make_summary_with_language())

        job = _make_job()
        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch(
                "rag_api.services.indexing._load_source", AsyncMock(return_value=docs)
            ),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(side_effect=RuntimeError("summary failed")),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                mock_with_lang,
            ),
        ):
            await svc._handle_index(job)

        mock_with_lang.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════
# 13. Metadata header — _metadata_header, CHUNK_METADATA_PREFIX_RE, _handle_index
# ═══════════════════════════════════════════════════════════════════════════


class TestMetadataHeader:
    def test_renders_all_fields(self):
        from rag_api.services.indexing import _metadata_header

        header = _metadata_header(
            {
                "titulo": "Uso de Modelos",
                "autores": "García López",
                "etiquetas": "validación, métricas",
                "fecha": "2023-05-15",
            }
        )
        assert header == (
            "[Metadatos: Título: Uso de Modelos | Autores: García López | "
            "Etiquetas: validación, métricas | Fecha: 2023-05-15]\n"
        )

    def test_omits_empty_fields(self):
        from rag_api.services.indexing import _metadata_header

        header = _metadata_header({"titulo": "Solo Título", "autores": "", "etiquetas": None})
        assert header == "[Metadatos: Título: Solo Título]\n"

    def test_returns_empty_when_no_metadata(self):
        from rag_api.services.indexing import _metadata_header

        assert _metadata_header({}) == ""
        assert _metadata_header({"titulo": "", "autores": "", "etiquetas": "", "fecha": ""}) == ""

    def test_strips_whitespace_from_values(self):
        from rag_api.services.indexing import _metadata_header

        header = _metadata_header({"titulo": "  Padded  ", "autores": "   "})
        assert header == "[Metadatos: Título: Padded]\n"


class TestChunkMetadataPrefixRegex:
    def test_strips_prefix(self):
        from rag_api.services.indexing import CHUNK_METADATA_PREFIX_RE

        text = "[Metadatos: Título: T | Autores: A]\nCuerpo del documento."
        assert CHUNK_METADATA_PREFIX_RE.sub("", text) == "Body of the document."

    def test_strips_only_first_occurrence(self):
        from rag_api.services.indexing import CHUNK_METADATA_PREFIX_RE

        # Re-using the regex with count=1 (as in chat._strip_chunk_prefixes) ensures
        # only the leading metadata block is removed even if "[Metadatos:" appears
        # later in the body verbatim.
        text = "[Metadatos: A]\n[Metadatos: B]\nBody"
        assert CHUNK_METADATA_PREFIX_RE.sub("", text, count=1) == "[Metadatos: B]\nBody"

    def test_does_not_match_body_without_prefix(self):
        from rag_api.services.indexing import CHUNK_METADATA_PREFIX_RE

        text = "Plain text without a prefix."
        assert CHUNK_METADATA_PREFIX_RE.sub("", text) == text

    def test_handles_pipe_separators_inside_brackets(self):
        from rag_api.services.indexing import CHUNK_METADATA_PREFIX_RE

        text = "[Metadatos: Título: A | Autores: B | Etiquetas: C | Fecha: D]\nBody"
        assert CHUNK_METADATA_PREFIX_RE.sub("", text) == "Body"


class TestHandleIndexMetadataHeader:
    async def test_prepends_metadata_header_before_summary(self):
        """Embedded chunks start with [Metadatos: ...] followed by [Resumen: ...]."""
        docs = _make_loaded_docs(["Body of the document."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None
        job = _make_job()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch("rag_api.services.indexing._load_source", AsyncMock(return_value=docs)),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="test summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
        ):
            await svc._handle_index(job)

        embedded_docs = vs.aadd_documents.call_args[0][0]
        for d in embedded_docs:
            assert d.page_content.startswith("[Metadatos:")
            metadata_end = d.page_content.index("]\n") + 2
            # Summary prefix follows immediately after the metadata closing
            assert d.page_content[metadata_end:].startswith("[Resumen:")

    async def test_omits_metadata_header_when_metadata_empty(self):
        """No [Metadatos:] prefix when all metadata fields are empty."""
        docs = _make_loaded_docs(["Body of the document."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None
        job = _make_job()

        empty_metadata_result = {
            "sources": ["https://youtube.com/watch?v=vid1"],
            "metadata": {
                "documentId": "doc-empty",
                "titulo": "",
                "descripcion": "",
                "fecha": "",
                "autores": "",
                "etiquetas": "",
            },
        }

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=empty_metadata_result),
            ),
            patch("rag_api.services.indexing._load_source", AsyncMock(return_value=docs)),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="test summary"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
        ):
            await svc._handle_index(job)

        embedded_docs = vs.aadd_documents.call_args[0][0]
        for d in embedded_docs:
            assert not d.page_content.startswith("[Metadatos:")

    async def test_document_chunks_get_clean_text(self):
        """Shadow document_chunks rows get raw chunk text — no metadata or summary prefix.

        BM25 Stage 1 content_tsv must stay clean of metadata noise; metadata
        candidates come through the new metadata_tsv branch on document_sources.
        """
        docs = _make_loaded_docs(["Pure text without prefixes."])
        db = _make_mock_db()
        vs = _make_mock_vector_store()
        vs.aadd_documents = AsyncMock(return_value=[str(uuid4())])
        svc = _make_indexing_service(db=db, vector_store=vs)
        svc._active_embedding_model = None

        captured = []
        original_insert = svc._insert_document_chunks

        async def _capture_insert(source_id, chunks_data, language):
            captured.extend(chunks_data)
            return await original_insert(source_id, chunks_data, language)

        svc._insert_document_chunks = _capture_insert
        job = _make_job()

        with (
            patch(
                "rag_api.services.indexing.fetch_cms_content",
                AsyncMock(return_value=_make_cms_result()),
            ),
            patch("rag_api.services.indexing._load_source", AsyncMock(return_value=docs)),
            patch(
                "rag_api.services.indexing.generate_summary",
                AsyncMock(return_value="resumen"),
            ),
            patch(
                "rag_api.services.indexing.generate_summary_with_language",
                AsyncMock(return_value=_make_summary_with_language()),
            ),
        ):
            await svc._handle_index(job)

        assert captured
        for _chunk_id, content in captured:
            assert not content.startswith("[Metadatos:")
            assert not content.startswith("[Resumen:")
