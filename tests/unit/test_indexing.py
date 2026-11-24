"""
Unit tests for the indexing pipeline.

Tests cover the module-level helpers: YouTube, Docling, URL validation, size
limits, archive extraction, metadata headers and language choice. The service
itself is tested against a real database in tests/integration/test_documents_api.py.
"""

import zipfile
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from langchain_core.documents import Document

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_settings(**overrides):
    """Return a Settings instance with explicit test values for self-contained tests."""
    from rag_api.config import Settings

    return Settings(**overrides)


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
    )
    job.id = uuid4()
    job.document_source_id = None
    job.error_message = None
    job.scheduled_at = datetime.now(UTC)
    return job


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
# Security: File size limits
# ---------------------------------------------------------------------------


class TestFileSizeLimits:
    """Tests for download size enforcement in loaders."""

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

        with patch(
            "rag_api.services.indexing.httpx.AsyncClient", return_value=FakeClient()
        ):
            with pytest.raises(RuntimeError, match="exceeds size limit"):
                await _load_plain_text("http://example.com/big.txt", settings)

    @pytest.mark.asyncio
    async def test_oversized_download_is_rejected_and_removed(self, tmp_path):
        from rag_api.services.indexing import _download_to_temp

        settings = _make_settings(INDEXING_MAX_DOWNLOAD_MB=1)
        work_dir = tmp_path / "dl"
        work_dir.mkdir()

        class FakeResponse:
            def raise_for_status(self):
                pass

            async def aiter_bytes(self, chunk_size=65536):
                yield b"x" * (1024 * 1024)
                yield b"x"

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

        with (
            patch(
                "rag_api.services.indexing.httpx.AsyncClient", return_value=FakeClient()
            ),
            patch(
                "rag_api.services.indexing.tempfile.mkdtemp", return_value=str(work_dir)
            ),
        ):
            with pytest.raises(RuntimeError, match="exceeds size limit"):
                await _download_to_temp(
                    "http://files.example/file.pdf", None, None, settings
                )

        assert not work_dir.exists()


# ═══════════════════════════════════════════════════════════════════════════
# 13. Metadata header — _metadata_header, CHUNK_METADATA_PREFIX_RE, _handle_index
# ═══════════════════════════════════════════════════════════════════════════


class TestSafeExtract:
    LIMITS = {"max_members": 10, "max_bytes": 1000}

    def _archive(self, tmp_path, members):
        path = tmp_path / "a.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, data in members.items():
                zf.writestr(name, data)
        return zipfile.ZipFile(path)

    def test_extracts_regular_members(self, tmp_path):
        from rag_api.services.indexing import _safe_extract

        out = tmp_path / "out"
        with self._archive(tmp_path, {"dir/a.txt": "hello"}) as zf:
            _safe_extract(zf, str(out), **self.LIMITS)
        assert (out / "dir/a.txt").read_text() == "hello"

    @pytest.mark.parametrize(
        ("members", "message"),
        [
            ({"../evil.txt": "x"}, "."),
            ({"bomb.txt": "0" * 5000}, "expands beyond"),
            ({f"{i}.txt": "x" for i in range(11)}, "11 members"),
        ],
        ids=["path-traversal", "too-large", "too-many"],
    )
    def test_rejects_before_writing_anything(self, tmp_path, members, message):
        from rag_api.services.indexing import _safe_extract

        out = tmp_path / "out"
        out.mkdir()
        with self._archive(tmp_path, members) as zf:
            with pytest.raises(ValueError, match=message):
                _safe_extract(zf, str(out), **self.LIMITS)
        assert not list(out.iterdir())
        assert not (tmp_path / "evil.txt").exists()


class TestMetadataHeader:
    def test_all_fields(self):
        from rag_api.services.indexing import _metadata_header

        header = _metadata_header(
            "T", {"authors": ["A", "B"], "tags": ["x"], "published_at": "2024-01-02"}
        )
        assert header.strip() == (
            "[Metadata: Title: T | Authors: A, B | Tags: x | Date: 2024-01-02]"
        )

    @pytest.mark.parametrize("metadata", [{}, {"authors": None, "tags": []}])
    def test_nothing_to_say(self, metadata):
        from rag_api.services.indexing import _metadata_header

        assert _metadata_header("", metadata) == ""


class TestContentLanguage:
    @pytest.mark.parametrize(
        ("declared", "detected", "expected"),
        [
            ("es", "en", "es"),
            ("es-MX", None, "es"),
            (None, "es", "es"),
            ("fr", "es", "es"),
            ("fr", None, "en"),
            (None, None, "en"),
        ],
    )
    def test_declared_then_detected_then_default(self, declared, detected, expected):
        from rag_api.services.indexing import IndexingService

        svc = IndexingService(db=None, vector_store=None, settings=_make_settings())
        assert svc._content_language(declared, detected) == expected


class TestLoadSourceRouting:
    @pytest.mark.parametrize(
        ("url", "loader"),
        [
            ("https://youtube.com/watch?v=dQw4w9WgXcQ", "_fetch_youtube_transcript"),
            ("https://example.org/a.txt", "_load_plain_text"),
        ],
    )
    async def test_dispatch(self, url, loader):
        from rag_api.services import indexing

        is_transcript = loader == "_fetch_youtube_transcript"
        result = "x" if is_transcript else [Document(page_content="x")]
        with (
            patch.object(indexing, "_validate_url", return_value="1.2.3.4"),
            patch.object(indexing, loader, new=AsyncMock(return_value=result)) as load,
        ):
            await indexing._load_source(url, _make_settings())
        load.assert_awaited_once()
