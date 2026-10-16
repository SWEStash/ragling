"""
Indexing pipeline for the content & embedding domain.

Responsibilities:
- Enqueue jobs and claim them atomically via SELECT … FOR UPDATE SKIP LOCKED
- Process jobs: load inputs → chunk → embed → store in PGVector + document_chunks shadow table
- Keep the active EmbeddingModel catalog row in step with the configuration
"""

import asyncio
import hashlib
import ipaddress
import logging
import os
import re
import shutil
import socket
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlparse
from uuid import UUID

import httpx
import tiktoken
from langchain_core.documents import Document
from langchain_postgres import PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import and_, delete, exists, func, insert, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased
from youtube_transcript_api import NoTranscriptFound, YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter

from rag_api.config import Settings
from rag_api.models.db import (
    DocumentChunk,
    DocumentSource,
    DocumentSourceStatus,
    EmbeddingModel,
    IndexingJobStatus,
    IndexingOperation,
    IndexingQueue,
)
from rag_api.services.ai import generate_summary, generate_summary_with_language
from rag_api.services.storage import UploadStore

logger = logging.getLogger(__name__)

# Shared tiktoken encoder — cl100k_base covers GPT-4 and text-embedding-3-*
_tokenizer = tiktoken.get_encoding("cl100k_base")


# ---------------------------------------------------------------------------
# Startup seeding
# ---------------------------------------------------------------------------


async def seed_active_embedding_model(
    db: AsyncSession, settings: Settings
) -> EmbeddingModel:
    """Make the configured embedding model the active catalog row.

    Idempotent, and called on every start. When the configuration names another
    model, that one becomes active and the documents embedded with the previous
    one need a re-index: vectors from different models are not comparable.
    """
    provider = settings.AI_SERVICE_EMBEDDING_PROVIDER
    name = settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME
    result = await db.execute(
        select(EmbeddingModel).where(EmbeddingModel.is_active == True)  # noqa: E712
    )
    active = result.scalar_one_or_none()
    if active and (active.provider, active.model_name) == (provider, name):
        return active

    if active:
        logger.warning(
            "Embedding model changed from %s/%s to %s/%s. Existing documents stay "
            "searchable only after a re-index: run `make reindex-all`.",
            active.provider,
            active.model_name,
            provider,
            name,
        )
        active.is_active = False
        active.deprecated_at = datetime.now(timezone.utc)
        await db.flush()  # the partial unique index allows one active row

    result = await db.execute(
        select(EmbeddingModel).where(
            EmbeddingModel.provider == provider, EmbeddingModel.model_name == name
        )
    )
    model = result.scalar_one_or_none()
    if model is None:
        model = EmbeddingModel(provider=provider, model_name=name, deployment_name=name)
        db.add(model)
    model.dimensions = settings.AI_SERVICE_EMBEDDING_DIMENSIONS
    model.is_active = True
    model.deprecated_at = None
    await db.commit()
    await db.refresh(model)
    logger.info("Active embedding model: %s (%d dims)", name, model.dimensions)
    return model


# ---------------------------------------------------------------------------
# Source loading helpers
# ---------------------------------------------------------------------------

_YOUTUBE_RE = re.compile(r"(youtu\.be/|youtube\.com/watch\?.*v=)([\w-]+)")

# PostgreSQL FTS configuration per content language. Must stay in sync with
# _LANG_TO_PG_FTS in chat.py.
_CONTENT_FTS_CONFIG = {"es": "spanish", "en": "english"}

# Summaries read at most this much of a source.
_MAX_SUMMARY_TOKENS = 16000

# Summary prefix injected into each chunk's page_content during indexing.
# Exported so consumers (e.g. the generate node) can strip it without
# duplicating the format string.
_CHUNK_SUMMARY_OPEN = "[Summary: "
_CHUNK_SUMMARY_CLOSE = "]\n\n"
CHUNK_SUMMARY_PREFIX_RE = re.compile(
    r"^" + re.escape(_CHUNK_SUMMARY_OPEN) + r".*?" + re.escape(_CHUNK_SUMMARY_CLOSE),
    re.DOTALL,
)

# Metadata header prepended to each chunk before embedding. Makes dense
# retrieval metadata-aware: queries mentioning authors, titles, tags, or
# year literals embed close to chunks from the matching documents because
# BPE tokenizers encode named entities coherently. Stripped from non-first
# chunks per source at prompt-formatting time (see chat._format_active_context).
_CHUNK_METADATA_OPEN = "[Metadata: "
_CHUNK_METADATA_CLOSE = "]\n"
CHUNK_METADATA_PREFIX_RE = re.compile(
    r"^" + re.escape(_CHUNK_METADATA_OPEN) + r".*?" + re.escape(_CHUNK_METADATA_CLOSE),
    re.DOTALL,
)


def _metadata_header(title: str, metadata: dict) -> str:
    """Build a compact metadata header to prepend to each chunk before embedding.

    Fields are joined with ' | ' separators in label-value form so the embedding
    model receives them as natural text tokens. Empty fields are omitted. Returns
    "" when no metadata is available so callers can concatenate unconditionally.
    """
    fields = (
        ("Title", title),
        ("Authors", ", ".join(metadata.get("authors") or [])),
        ("Tags", ", ".join(metadata.get("tags") or [])),
        ("Date", metadata.get("published_at")),
    )
    parts = [
        f"{label}: {value.strip()}" for label, value in fields if (value or "").strip()
    ]
    if not parts:
        return ""
    return f"{_CHUNK_METADATA_OPEN}{' | '.join(parts)}{_CHUNK_METADATA_CLOSE}"


def _truncate_tokens(text: str, limit: int = _MAX_SUMMARY_TOKENS) -> str:
    tokens = _tokenizer.encode(text)
    return _tokenizer.decode(tokens[:limit]) if len(tokens) > limit else text


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".gif", ".webp"}
_SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".html",
    ".htm",
    ".txt",
    ".md",
    *_IMAGE_EXTENSIONS,
}
_COMPRESSED_EXTENSIONS = {".zip", ".rar"}
UPLOAD_EXTENSIONS = _SUPPORTED_EXTENSIONS | _COMPRESSED_EXTENSIONS
# Extensions for which BS fallbacks are meaningless
_BINARY_DOCUMENT_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".txt",
    ".md",
    *_IMAGE_EXTENSIONS,
}

# Browser-like request headers for fetching *external* web pages. Many sites
# (Cloudflare/WAF-fronted) return 403 to requests with no User-Agent or an obvious
# bot UA, so we present a current desktop-browser UA plus the Accept headers a real
# browser sends. Used by _download_to_temp (Docling tier) and _fetch_web_page (BS4
# tier).
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en,es;q=0.9",
}


def _is_thin(docs: list[Document], min_chars: int) -> bool:
    """Return True if docs is empty or total chars < min_chars."""
    return sum(len(d.page_content) for d in docs) < min_chars


def _validate_url(
    url: str, allowed_schemes: list[str], *, allow_loopback: bool = False
) -> str:
    """Reject URLs with dangerous schemes or that resolve to private/reserved IPs.

    Resolves DNS once, validates every returned address, then returns the first
    resolved IP as a string.  Callers must use that IP for the actual connection
    (via _PinnedIPTransport) to prevent DNS-rebinding TOCTOU attacks.

    When allow_loopback=True (development only) loopback/private addresses are
    permitted so localhost services can be indexed.

    Raises ValueError if the URL is not safe to fetch.
    """
    parsed = urlparse(url)

    if parsed.scheme not in allowed_schemes:
        raise ValueError(
            f"URL scheme '{parsed.scheme}' not allowed (permitted: {allowed_schemes})"
        )

    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"URL has no hostname: {url}")

    try:
        addrinfos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        raise ValueError(f"Cannot resolve hostname: {hostname}")

    first_ip: str | None = None
    for _family, _, _, _, sockaddr in addrinfos:
        ip = ipaddress.ip_address(sockaddr[0])
        if not allow_loopback and (
            ip.is_private or ip.is_reserved or ip.is_loopback or ip.is_link_local
        ):
            raise ValueError(f"URL resolves to private/reserved IP ({ip}): {url}")
        if first_ip is None:
            first_ip = str(ip)

    if first_ip is None:
        raise ValueError(f"No addresses returned for hostname: {hostname}")

    return first_ip


class _PinnedIPTransport(httpx.AsyncHTTPTransport):
    """Connect to a pre-resolved IP to prevent DNS-rebinding TOCTOU attacks.

    Rewrites the request URL host to the pinned IP while preserving the
    original hostname in the Host header and the sni_hostname extension so
    that TLS certificate verification still checks against the right name.
    """

    def __init__(self, hostname: str, resolved_ip: str, **kwargs):
        super().__init__(**kwargs)
        self._hostname = hostname
        self._resolved_ip = resolved_ip

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        pinned_url = request.url.copy_with(host=self._resolved_ip)
        headers = httpx.Headers({**dict(request.headers), "host": self._hostname})
        # sni_hostname tells httpcore 1.0+ to use this name for TLS SNI and
        # certificate verification even though the URL host is now an IP.
        extensions = {**request.extensions, "sni_hostname": self._hostname.encode()}
        new_request = httpx.Request(
            method=request.method,
            url=pinned_url,
            headers=headers,
            stream=request.stream,
            extensions=extensions,
        )
        return await super().handle_async_request(new_request)


def _safe_extract(archive, dest: str, *, max_members: int, max_bytes: int) -> None:
    """Extract archive members, rejecting zip bombs and paths that escape *dest*.

    Works with both zipfile.ZipFile and rarfile.RarFile (both expose
    .infolist() and .extractall()).
    Raises ValueError before anything is written.
    """
    dest_path = Path(dest).resolve()
    members = archive.infolist()
    if len(members) > max_members:
        raise ValueError(f"Archive has {len(members)} members, limit is {max_members}")
    # Declared sizes; the caller re-checks what was actually written.
    if sum(m.file_size for m in members) > max_bytes:
        raise ValueError(f"Archive expands beyond the limit of {max_bytes} bytes")
    for member in members:
        name = member.filename if hasattr(member, "filename") else str(member)
        target = (dest_path / name).resolve()
        if (
            not (str(target) + os.sep).startswith(str(dest_path) + os.sep)
            and target != dest_path
        ):
            raise ValueError(f"Archive member escapes target directory: {name!r}")
    archive.extractall(dest)


def _extract_youtube_id(url: str) -> str | None:
    m = _YOUTUBE_RE.search(url)
    return m.group(2) if m else None


async def _fetch_youtube_transcript(url: str) -> str:
    """Fetch transcript in priority order: manual ES → auto ES → manual EN → auto EN.

    Raises RuntimeError if no transcript is available in any supported language.
    """
    vid_id = _extract_youtube_id(url)
    loop = asyncio.get_running_loop()

    def _get() -> str:
        transcript_list = YouTubeTranscriptApi().list(vid_id)
        candidates = [
            (transcript_list.find_manually_created_transcript, ["es"]),
            (transcript_list.find_generated_transcript, ["es"]),
            (transcript_list.find_manually_created_transcript, ["en"]),
            (transcript_list.find_generated_transcript, ["en"]),
        ]
        for finder, langs in candidates:
            try:
                return TextFormatter().format_transcript(finder(langs).fetch())
            except NoTranscriptFound:
                continue
        raise RuntimeError(f"No transcript available for video {vid_id}")

    return await loop.run_in_executor(None, _get)


async def _load_with_docling(
    path_or_url: str, enable_ocr: bool = False
) -> list[Document]:
    """Run Docling DocumentConverter (sync) in a thread-pool executor.

    Uses DocumentConverter directly instead of DoclingLoader to avoid the
    langchain_docling plugin registration requirement (allow_external_plugins).

    Args:
        path_or_url: Local filesystem path or public URL to load.
        enable_ocr: When True, activates OCR via the Tesseract CLI engine so
                    that scanned pages inside PDFs are converted to text before
                    chunking. Requires the `tesseract` binary to be installed.
    """
    loop = asyncio.get_running_loop()

    def _load():
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            TesseractCliOcrOptions,
        )
        from docling.document_converter import (
            DocumentConverter,
            ImageFormatOption,
            PdfFormatOption,
        )

        pdf_options = PdfPipelineOptions(do_ocr=enable_ocr)
        if enable_ocr:
            pdf_options.ocr_options = TesseractCliOcrOptions(lang=["spa", "eng"])
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=pdf_options),
            }
        )

        logger.info("Docling processing: %s (ocr=%s)", path_or_url, enable_ocr)
        result = converter.convert(path_or_url)
        text = result.document.export_to_markdown()
        if not text.strip():
            return []
        return [Document(page_content=text, metadata={"source_url": str(path_or_url)})]

    return await loop.run_in_executor(None, _load)


async def _load_archive(
    archive_path: Path, source_url: str, settings: Settings
) -> list[Document]:
    """Extract a local ZIP or RAR and load every supported file in it."""
    ext = archive_path.suffix.lower()
    tmp = tempfile.mkdtemp()
    try:
        logger.info("Loading archive %s", source_url)
        loop = asyncio.get_running_loop()

        limits = {
            "max_members": settings.INDEXING_MAX_ARCHIVE_MEMBERS,
            "max_bytes": settings.INDEXING_MAX_DECOMPRESSED_BYTES,
        }

        def _extract():
            if ext == ".zip":
                with zipfile.ZipFile(archive_path) as zf:
                    _safe_extract(zf, tmp, **limits)
            elif ext == ".rar":
                import rarfile

                with rarfile.RarFile(archive_path) as rf:
                    _safe_extract(rf, tmp, **limits)

        await loop.run_in_executor(None, _extract)

        extracted_files = [
            p for p in Path(tmp).rglob("*") if p.is_file() and not p.is_symlink()
        ]

        # Zip-bomb / resource exhaustion guards
        if len(extracted_files) > settings.INDEXING_MAX_ARCHIVE_MEMBERS:
            raise RuntimeError(
                f"Archive has {len(extracted_files)} members, "
                f"exceeds limit of {settings.INDEXING_MAX_ARCHIVE_MEMBERS}"
            )
        total_size = sum(p.stat().st_size for p in extracted_files)
        if total_size > settings.INDEXING_MAX_DECOMPRESSED_BYTES:
            raise RuntimeError(
                f"Decompressed size ({total_size} bytes) exceeds limit "
                f"of {settings.INDEXING_MAX_DECOMPRESSED_BYTES} bytes"
            )

        supported_files = [
            p for p in extracted_files if p.suffix.lower() in _SUPPORTED_EXTENSIONS
        ]
        logger.debug(
            "Archive contains %d supported file(s): %s",
            len(supported_files),
            [p.name for p in supported_files],
        )

        docs: list[Document] = []
        files_attempted = 0
        for p in supported_files:
            files_attempted += 1
            try:
                docs.extend(await _load_local_file(p, source_url))
            except Exception as e:
                logger.warning("Could not load %s from archive: %s", p.name, e)
        logger.info(
            "Archive %s: loaded %d doc(s) from %d file(s)",
            source_url,
            len(docs),
            files_attempted,
        )
        return docs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def _download_to_temp(
    url: str,
    hostname: str,
    resolved_ip: str,
    settings: Settings,
) -> tuple[Path, Path]:
    """Download *url* to a temporary file using the pinned-IP transport.

    Returns (tmp_dir, file_path).  The caller must remove tmp_dir in a
    finally block.  File suffix is preserved from the URL so Docling can
    infer the format.  Raises RuntimeError if the download exceeds
    INDEXING_MAX_DOWNLOAD_BYTES.
    """
    suffix = Path(url.split("?")[0]).suffix.lower() or ".bin"
    max_bytes = settings.INDEXING_MAX_DOWNLOAD_BYTES
    transport = _PinnedIPTransport(hostname, resolved_ip)
    tmp_dir = Path(tempfile.mkdtemp())
    file_path = tmp_dir / f"content{suffix}"
    try:
        async with httpx.AsyncClient(
            transport=transport, timeout=60, follow_redirects=False
        ) as client:
            async with client.stream("GET", url, headers=_BROWSER_HEADERS) as r:
                r.raise_for_status()
                total = 0
                with file_path.open("wb") as fh:
                    async for chunk in r.aiter_bytes(chunk_size=65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise RuntimeError(
                                f"Download exceeds size limit ({max_bytes} bytes): {url}"
                            )
                        fh.write(chunk)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return tmp_dir, file_path


async def _fetch_web_page(
    url: str,
    settings: Settings,
    *,
    hostname: str | None = None,
    resolved_ip: str | None = None,
) -> list[Document]:
    """
    Fetch an external web page with httpx and extract visible text via BeautifulSoup.

    Used as a fallback when Docling cannot process a plain HTML page (no structured
    document format). Strips script/style/nav/header/footer elements before extraction.

    When hostname and resolved_ip are provided the connection is made to the
    pre-resolved IP to prevent DNS-rebinding TOCTOU attacks.

    Raises RuntimeError if the page returns no extractable text.
    """
    from bs4 import BeautifulSoup

    max_bytes = settings.INDEXING_MEMORY_LIMIT_BYTES
    req_headers = _BROWSER_HEADERS

    transport: httpx.AsyncHTTPTransport | None = None
    follow_redirects = True
    if hostname is not None and resolved_ip is not None:
        transport = _PinnedIPTransport(hostname, resolved_ip)
        follow_redirects = False  # redirects escape IP pinning; caller re-validates

    async with httpx.AsyncClient(
        transport=transport, timeout=30, follow_redirects=follow_redirects
    ) as client:
        async with client.stream("GET", url, headers=req_headers) as r:
            r.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            async for chunk in r.aiter_bytes(chunk_size=65536):
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError(
                        f"Web page download exceeds size limit ({max_bytes} bytes)"
                    )
                chunks.append(chunk)
    content = b"".join(chunks)

    soup = BeautifulSoup(content, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    if not text.strip():
        raise RuntimeError(f"No text content extractable from {url}")

    return [Document(page_content=text, metadata={"source_url": url})]


_PLAIN_TEXT_EXTENSIONS = {".txt", ".md"}


async def _load_plain_text(
    url: str,
    settings: Settings,
    *,
    hostname: str | None = None,
    resolved_ip: str | None = None,
) -> list[Document]:
    """Download a plain-text file (TXT/MD) and return it as a Document.

    Docling's DocumentConverter does not support .txt files, so we handle
    them directly via httpx download.

    When hostname and resolved_ip are provided the connection is made to the
    pre-resolved IP to prevent DNS-rebinding TOCTOU attacks.
    """
    max_bytes = settings.INDEXING_MEMORY_LIMIT_BYTES

    transport: httpx.AsyncHTTPTransport | None = None
    if hostname is not None and resolved_ip is not None:
        transport = _PinnedIPTransport(hostname, resolved_ip)

    async with httpx.AsyncClient(
        transport=transport, timeout=60, follow_redirects=False
    ) as client:
        async with client.stream("GET", url, headers=_BROWSER_HEADERS) as r:
            r.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            async for chunk in r.aiter_bytes(chunk_size=65536):
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError(
                        f"Plain-text download exceeds size limit ({max_bytes} bytes)"
                    )
                chunks.append(chunk)
    text = b"".join(chunks).decode("utf-8", errors="replace")

    if not text.strip():
        raise RuntimeError(f"Plain-text file is empty: {url}")

    return [Document(page_content=text, metadata={"source_url": url})]


async def _load_local_file(path: Path, source_url: str) -> list[Document]:
    """Load a document already on disk, whatever its format."""
    suffix = path.suffix.lower()
    if suffix in _PLAIN_TEXT_EXTENSIONS:
        text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            raise RuntimeError(f"Empty file: {source_url}")
        return [Document(page_content=text, metadata={"source_url": source_url})]
    docs = await _load_with_docling(str(path), enable_ocr=suffix in _IMAGE_EXTENSIONS)
    for doc in docs:
        doc.metadata["source_url"] = source_url
    return docs


async def _load_input(
    item: dict, external_id: str, settings: Settings
) -> list[Document]:
    """Load one stored input of a document: an uploaded file, a text or a URL."""
    if item["kind"] == "url":
        return await _load_source(item["url"], settings)
    path = UploadStore(settings.UPLOAD_DIR).resolve(item["path"])
    source_url = f"document:///{quote(external_id, safe='')}/{quote(item['name'])}"
    if path.suffix.lower() in _COMPRESSED_EXTENSIONS:
        return await _load_archive(path, source_url, settings)
    return await _load_local_file(path, source_url)


async def _load_source(url: str, settings: Settings) -> list[Document]:
    """Route a single source URL to the appropriate loader."""
    # SSRF protection: validate external URLs before any fetch.
    # _validate_url resolves DNS once and returns the first resolved IP.  All
    # subsequent HTTP calls use _PinnedIPTransport to connect to that exact IP,
    # preventing DNS-rebinding TOCTOU attacks.
    resolved_ip: str | None = None
    hostname: str | None = None
    if not _extract_youtube_id(url):
        resolved_ip = _validate_url(
            url,
            settings.INDEXING_ALLOWED_URL_SCHEMES,
            allow_loopback=(settings.ENV == "development"),
        )
        hostname = urlparse(url).hostname

    if _extract_youtube_id(url):
        logger.debug("Loading source [youtube]: %s", url)
        try:
            text = await _fetch_youtube_transcript(url)
            return [Document(page_content=text, metadata={"source_url": url})]
        except Exception as exc:
            raise RuntimeError(f"YouTube transcript failed for {url}: {exc}") from exc

    ext = Path(url.split("?")[0]).suffix.lower()
    if ext in _COMPRESSED_EXTENSIONS:
        logger.debug("Loading source [archive]: %s", url)
        tmp_dir, archive_path = await _download_to_temp(
            url, hostname, resolved_ip, settings
        )
        try:
            return await _load_archive(archive_path, url, settings)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Plain-text files — Docling doesn't support .txt, load directly
    if ext in _PLAIN_TEXT_EXTENSIONS:
        logger.debug("Loading source [plain-text]: %s", url)
        try:
            return await _load_plain_text(
                url, settings, hostname=hostname, resolved_ip=resolved_ip
            )
        except Exception as exc:
            raise RuntimeError(f"Plain-text load failed for {url}: {exc}") from exc

    logger.debug("Loading source [url]: %s", url)
    is_web_eligible = ext not in _BINARY_DOCUMENT_EXTENSIONS
    min_chars = settings.INDEXING_MIN_CONTENT_CHARS

    # Tier 1: Docling — pre-download with pinned transport so Docling's own
    # HTTP client never gets to re-resolve DNS.
    docling_exc: Exception | None = None
    docs: list[Document] = []
    tmp_dir: Path | None = None
    try:
        if hostname is not None and resolved_ip is not None:
            tmp_dir, tmp_file = await _download_to_temp(
                url, hostname, resolved_ip, settings
            )
            docling_src = str(tmp_file)
        else:
            docling_src = url
        docs = await _load_with_docling(
            docling_src, enable_ocr=ext in _IMAGE_EXTENSIONS
        )
        for d in docs:
            d.metadata["source_url"] = url
    except Exception as exc:
        docling_exc = exc
        if not is_web_eligible:
            raise RuntimeError(f"DoclingLoader failed for {url}: {exc}") from exc
        logger.info("Docling failed for %s (%s) — trying BeautifulSoup", url, exc)
    else:
        if docs and not _is_thin(docs, min_chars):
            return docs
        if not is_web_eligible:
            raise RuntimeError(
                f"Docling returned insufficient content for {url} "
                f"({sum(len(d.page_content) for d in docs)} chars)"
            )
        char_count = sum(len(d.page_content) for d in docs)
        logger.info(
            "Docling returned %s for %s (%d chars) — trying BeautifulSoup",
            "thin content" if docs else "no content",
            url,
            char_count,
        )
        docling_exc = RuntimeError(f"Docling returned thin/no content for {url}")
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Tier 2: BeautifulSoup (web-eligible only)
    try:
        bs_docs = await _fetch_web_page(
            url, settings, hostname=hostname, resolved_ip=resolved_ip
        )
    except Exception as bs_exc:
        raise RuntimeError(
            f"Failed to load {url}: Docling=({docling_exc}), BeautifulSoup=({bs_exc})"
        ) from docling_exc
    return bs_docs


# ---------------------------------------------------------------------------
# Core indexing service
# ---------------------------------------------------------------------------


class IndexingService:
    def __init__(
        self,
        db: Optional[AsyncSession],
        vector_store: PGVectorStore,
        settings: Settings,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.settings = settings
        self._active_embedding_model: Optional[EmbeddingModel] = None
        self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=settings.INDEXING_CHUNK_SIZE,
            chunk_overlap=settings.INDEXING_CHUNK_OVERLAP,
        )

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------

    async def enqueue_document(
        self,
        doc_source: DocumentSource,
        operation: str = IndexingOperation.INDEX,
    ) -> IndexingQueue:
        """Queue *operation* for a document, replacing any job not started yet.

        The newest request always wins. A job already running has read its input,
        so a second one is queued behind it.
        """
        result = await self.db.execute(
            select(IndexingQueue)
            .where(
                IndexingQueue.source_type == doc_source.source_type,
                IndexingQueue.source_id == doc_source.source_id,
                IndexingQueue.status == IndexingJobStatus.PENDING,
            )
            .with_for_update()
        )
        job = result.scalars().first()
        if job is None:
            job = IndexingQueue(
                document_source_id=doc_source.id,
                source_type=doc_source.source_type,
                source_id=doc_source.source_id,
            )
            self.db.add(job)
        job.operation = operation
        job.attempts = 0
        job.error_message = None
        job.scheduled_at = datetime.now(timezone.utc)
        await self.db.commit()
        await self.db.refresh(job)
        logger.info("Queued %s for %s/%s", operation, job.source_type, job.source_id)
        return job

    async def claim_next_job(self) -> Optional[IndexingQueue]:
        """Atomically claim the next job, or return None when there is none.

        Besides due pending jobs this picks up jobs whose worker died: still
        "processing" past INDEXING_JOB_LEASE_MINUTES. A document that already has
        a running job is skipped until that one ends.
        """
        now = datetime.now(timezone.utc)
        lease_start = now - timedelta(minutes=self.settings.INDEXING_JOB_LEASE_MINUTES)
        running = aliased(IndexingQueue)
        document_is_busy = exists().where(
            running.source_type == IndexingQueue.source_type,
            running.source_id == IndexingQueue.source_id,
            running.status == IndexingJobStatus.PROCESSING,
        )
        result = await self.db.execute(
            select(IndexingQueue)
            .where(
                or_(
                    and_(
                        IndexingQueue.status == IndexingJobStatus.PENDING,
                        IndexingQueue.scheduled_at <= func.now(),
                        ~document_is_busy,
                    ),
                    and_(
                        IndexingQueue.status == IndexingJobStatus.PROCESSING,
                        IndexingQueue.started_at < lease_start,
                    ),
                )
            )
            .order_by(IndexingQueue.scheduled_at.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        job = result.scalar_one_or_none()
        if job is None:
            return None

        if job.status == IndexingJobStatus.PROCESSING:
            logger.warning("Reclaiming job %s, its worker stopped", job.id)
            if job.attempts >= job.max_attempts:
                # Likely the document itself kills the worker; stop retrying it.
                job.status = IndexingJobStatus.FAILED
                job.error_message = "The worker stopped while processing this document"
                await self._mark_document_error(job)
                await self.db.commit()
                return None

        job.status = IndexingJobStatus.PROCESSING
        job.started_at = now
        job.attempts += 1
        try:
            await self.db.commit()
        except IntegrityError:
            # Another worker started this document between our read and commit.
            await self.db.rollback()
            return None
        return job

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    async def process_job(self, job: IndexingQueue) -> None:
        """Dispatch to the appropriate handler and update job status."""
        try:
            if job.operation == IndexingOperation.DELETE:
                await self._handle_delete(job)
            elif job.operation == IndexingOperation.INDEX:
                await self._handle_index(job)
            else:
                raise ValueError(f"Unknown indexing operation {job.operation!r}")

            job.status = IndexingJobStatus.COMPLETED
            job.completed_at = datetime.now(timezone.utc)
            job.error_message = None
            logger.info(
                "Job %s completed (%s %s/%s)",
                job.id,
                job.operation,
                job.source_type,
                job.source_id,
            )
        except Exception as exc:
            logger.error(
                "Job %s failed (attempt %d): %s",
                job.id,
                job.attempts,
                exc,
                exc_info=True,
            )
            err_msg = str(exc)
            job_id = job.id
            # Roll back the aborted transaction before writing the failure status.
            await self.db.rollback()
            job = await self.db.get(IndexingQueue, job_id)
            job.error_message = err_msg
            if job.attempts >= job.max_attempts:
                job.status = IndexingJobStatus.FAILED
                await self._mark_document_error(job)
            else:
                # Exponential backoff: 5, 25, 125 minutes
                job.status = IndexingJobStatus.PENDING
                job.scheduled_at = datetime.now(timezone.utc) + timedelta(
                    minutes=5**job.attempts
                )
        finally:
            await self.db.commit()

    async def _mark_document_error(self, job: IndexingQueue) -> None:
        """Flag a document that never got indexed. An indexed one stays searchable."""
        await self.db.execute(
            update(DocumentSource)
            .where(
                DocumentSource.id == job.document_source_id,
                DocumentSource.status == DocumentSourceStatus.PENDING,
            )
            .values(status=DocumentSourceStatus.ERROR)
        )

    async def _load_inputs(
        self, doc_source: DocumentSource
    ) -> tuple[list[Document], list[str]]:
        """Load every input in parallel. Returns the documents and what failed."""
        inputs = doc_source.inputs or []
        if not inputs:
            raise ValueError(f"Document {doc_source.source_id} has no content")
        results = await asyncio.gather(
            *[_load_input(i, doc_source.source_id, self.settings) for i in inputs],
            return_exceptions=True,
        )
        docs: list[Document] = []
        failed: list[str] = []
        for item, result in zip(inputs, results):
            label = item.get("url") or item.get("name", "")
            if isinstance(result, BaseException) or not any(
                d.page_content.strip() for d in result
            ):
                logger.warning(
                    "Could not load %s of %s: %s",
                    label,
                    doc_source.source_id,
                    result if isinstance(result, BaseException) else "no text",
                )
                failed.append(label)
                continue
            docs.extend(result)
        if not docs:
            raise ValueError(
                f"No content could be loaded for {doc_source.source_id}: "
                + ", ".join(failed)
            )
        return docs, failed

    async def _summarize(
        self, docs: list[Document], title: str
    ) -> tuple[dict[str, str], str, Optional[str]]:
        """Summarize each source, then the whole document.

        Returns (summary by source_url, overall summary, detected language).
        Failures are not fatal: the document is indexed without that summary.
        """
        if not self.settings.INDEXING_SUMMARIES_ENABLED:
            return {}, "", None

        texts: dict[str, list[str]] = {}
        for doc in docs:
            texts.setdefault(doc.metadata["source_url"], []).append(doc.page_content)
        joined = {src: "\n\n".join(parts) for src, parts in texts.items()}

        by_source: dict[str, str] = {}
        if len(joined) > 1:
            results = await asyncio.gather(
                *[
                    generate_summary(text=_truncate_tokens(t), title=title)
                    for t in joined.values()
                ],
                return_exceptions=True,
            )
            for src, result in zip(joined, results):
                if isinstance(result, BaseException):
                    logger.warning("Summary failed for %s: %s", src, result)
                else:
                    by_source[src] = result
            if not by_source:
                return {}, "", None
            overall_input = "\n\n".join(by_source.values())
        else:
            # One source: a single call yields its summary, the document's and
            # the language.
            overall_input = _truncate_tokens(next(iter(joined.values())))

        try:
            overall = await generate_summary_with_language(
                text=overall_input, title=title
            )
        except Exception as exc:
            logger.warning("Overall summary failed for %r: %s", title, exc)
            return by_source, "", None
        if len(joined) == 1:
            by_source = {next(iter(joined)): overall.summary}
        return by_source, overall.summary, overall.language

    def _content_language(
        self, declared: Optional[str], detected: Optional[str]
    ) -> str:
        """What the client declared wins, then detection, then the default."""
        for candidate in (declared, detected):
            code = (candidate or "").lower()[:2]
            if code in _CONTENT_FTS_CONFIG:
                return code
        return self.settings.DEFAULT_LANGUAGE

    async def _handle_index(self, job: IndexingQueue) -> None:
        """
        Index or re-index a document:
        1. Load all its inputs (uploads, texts, URLs)
        2. Skip when neither content, metadata nor embedding model changed
        3. Summarize and detect the language (non-fatal)
        4. Split, contextualize with metadata header + summary, and embed
        5. Swap the old chunks for the new ones in one transaction

        New vectors are stored before old ones are removed, so a failure at any
        point leaves the previous version searchable.
        """
        doc_source = await self.db.get(DocumentSource, job.document_source_id)
        if doc_source is None:
            raise ValueError(f"Unknown document {job.source_id}")
        title = doc_source.title or job.source_id
        metadata = dict(doc_source.metadata_ or {})

        # 1. Load
        docs, failed_inputs = await self._load_inputs(doc_source)
        public_url = metadata.get("public_url")
        if not public_url and self.settings.PUBLIC_CONTENT_BASE_URL:
            base = self.settings.PUBLIC_CONTENT_BASE_URL.rstrip("/")
            public_url = f"{base}/{quote(job.source_id, safe='')}"
        for doc in docs:
            doc.metadata.update(
                {
                    "document_id": job.source_id,
                    "source_type": job.source_type,
                    "public_url": public_url,
                    "title": title,
                    "authors": metadata.get("authors") or [],
                    "tags": metadata.get("tags") or [],
                    "published_at": metadata.get("published_at"),
                }
            )

        # 2. Change detection. Metadata counts because it is part of what is
        # embedded and of what each chunk carries.
        combined_text = "\n\n".join(sorted(d.page_content for d in docs))
        header = _metadata_header(title, metadata)
        fingerprint = "\0".join(
            [combined_text, header, public_url or "", doc_source.language or ""]
        )
        content_hash = hashlib.sha256(fingerprint.encode()).hexdigest()
        active_model = await self._get_active_embedding_model()
        if (
            doc_source.status == DocumentSourceStatus.INDEXED
            and doc_source.content_hash == content_hash
            and (
                active_model is None or doc_source.embedding_model_id == active_model.id
            )
        ):
            logger.info("Document %s is unchanged, nothing to index", job.source_id)
            doc_source.last_indexed_at = datetime.now(timezone.utc)
            return

        # 3. Summaries and language
        summaries, overall_summary, detected = await self._summarize(docs, title)
        content_language = self._content_language(doc_source.language, detected)

        # 4. Split and embed. Chunks inherit their parent's metadata, so
        # source_url maps each chunk to the summary of the input it came from.
        chunks = self._splitter.split_documents(docs)
        if not chunks:
            raise ValueError(f"Text splitting produced no chunks for {job.source_id}")

        def contextualize(chunk: Document) -> Document:
            summary = summaries.get(chunk.metadata["source_url"])
            prefix = (
                f"{_CHUNK_SUMMARY_OPEN}{summary}{_CHUNK_SUMMARY_CLOSE}"
                if summary
                else ""
            )
            return Document(
                page_content=f"{header}{prefix}{chunk.page_content}",
                metadata=chunk.metadata,
            )

        new_ids = await self.vector_store.aadd_documents(
            [contextualize(chunk) for chunk in chunks]
        )

        # 5. Swap. The vector store commits on its own connection, so on failure
        # the vectors just written have to be removed by hand.
        try:
            old_ids = await self._detach_chunks(doc_source)
            await self._insert_document_chunks(
                source_id=doc_source.id,
                chunks_data=list(zip(new_ids, (c.page_content for c in chunks))),
                language=content_language,
            )
            doc_source.content_hash = content_hash
            doc_source.char_count = len(combined_text)
            doc_source.chunk_count = len(chunks)
            doc_source.status = DocumentSourceStatus.INDEXED
            doc_source.last_indexed_at = datetime.now(timezone.utc)
            doc_source.pgvector_table_name = self.vector_store.get_table_name()
            doc_source.embedding_model_id = active_model.id if active_model else None
            # The client may have edited the metadata meanwhile; only add to it.
            # Its own job, queued behind this one, will index the edit.
            await self.db.refresh(
                doc_source, attribute_names=["metadata_"], with_for_update=True
            )
            doc_source.metadata_ = {
                **(doc_source.metadata_ or {}),
                "content_language": content_language,
                "summary": overall_summary,
                "failed_inputs": failed_inputs,
            }
            # Uses the same FTS config as content_tsv so query-side stemming is
            # symmetric, and unaccent() so names match across diacritics.
            metadata_text = " ".join(
                [
                    title,
                    *(metadata.get("authors") or []),
                    *(metadata.get("tags") or []),
                    metadata.get("published_at") or "",
                ]
            )
            doc_source.metadata_tsv = func.to_tsvector(
                _CONTENT_FTS_CONFIG[content_language], func.unaccent(metadata_text)
            )
            await self.db.commit()
        except BaseException:
            await self.vector_store.adelete(ids=[str(i) for i in new_ids])
            raise

        await self._delete_vectors(old_ids, job.source_id)
        logger.info("Indexed %s in %d chunk(s)", job.source_id, len(chunks))

    async def _handle_delete(self, job: IndexingQueue) -> None:
        """Remove a document's chunks, vectors and stored files.

        The row stays, archived, so past conversations can tell a removed source
        from an unknown one.
        """
        doc_source = await self.db.get(
            DocumentSource, job.document_source_id, with_for_update=True
        )
        if doc_source is None:
            logger.info("Delete requested for unknown document %s", job.source_id)
            return
        # Submitted again after this delete was requested: the newest intent wins.
        # Submissions lock the same row, so this cannot change until the commit.
        resubmitted = await self.db.scalar(
            select(
                exists().where(
                    IndexingQueue.document_source_id == doc_source.id,
                    IndexingQueue.status == IndexingJobStatus.PENDING,
                )
            )
        )
        if resubmitted:
            logger.info("Skipping delete of %s, submitted again", job.source_id)
            return
        old_ids = await self._detach_chunks(doc_source)
        doc_source.status = DocumentSourceStatus.ARCHIVED
        doc_source.available = False
        doc_source.chunk_count = 0
        doc_source.content_hash = None
        doc_source.inputs = []
        # Before the commit releases the row, or it could remove newer uploads.
        UploadStore(self.settings.UPLOAD_DIR).prune(doc_source.id, keep=[])
        await self.db.commit()
        await self._delete_vectors(old_ids, job.source_id)
        logger.info("Deleted %s (%d chunk(s))", job.source_id, len(old_ids))

    async def _detach_chunks(self, doc_source: DocumentSource) -> list[str]:
        """Delete the document_chunks rows and return their ids. Does not commit."""
        result = await self.db.execute(
            delete(DocumentChunk)
            .where(DocumentChunk.document_source_id == doc_source.id)
            .returning(DocumentChunk.id)
        )
        return [str(chunk_id) for chunk_id in result.scalars().all()]

    async def _delete_vectors(self, ids: list[str], source_id: str) -> None:
        """Remove superseded vectors. A failure leaves orphans, not wrong data loss."""
        if not ids:
            return
        try:
            await self.vector_store.adelete(ids=ids)
        except Exception:
            logger.exception(
                "Old vectors of %s were not removed. "
                "Run scripts/cleanup_orphan_chunks.py",
                source_id,
            )

    async def _insert_document_chunks(
        self,
        source_id: Optional[UUID],
        chunks_data: list[tuple[str, str]],
        language: str,
    ) -> None:
        """
        Bulk-insert DocumentChunk rows with content_tsv computed via to_tsvector().
        Uses SQLAlchemy Core INSERT with func.to_tsvector() so the expression is
        rendered as SQL rather than a bound literal.
        """
        if not chunks_data:
            return

        fts_config = _CONTENT_FTS_CONFIG[language]

        rows = []
        for idx, (chunk_id, content) in enumerate(chunks_data):
            token_count = min(
                len(_tokenizer.encode(content)), 32767
            )  # SmallInteger max
            rows.append(
                {
                    "id": chunk_id,
                    "document_source_id": source_id,
                    "chunk_index": idx,
                    "token_count": token_count,
                    "content_tsv": func.to_tsvector(fts_config, func.unaccent(content)),
                }
            )

        await self.db.execute(insert(DocumentChunk).values(rows))

    async def _get_active_embedding_model(self) -> Optional[EmbeddingModel]:
        if self._active_embedding_model is not None:
            return self._active_embedding_model
        result = await self.db.execute(
            select(EmbeddingModel).where(EmbeddingModel.is_active == True)  # noqa: E712
        )
        self._active_embedding_model = result.scalar_one_or_none()
        return self._active_embedding_model

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------

    async def run_worker(self, poll_interval: float = 5.0) -> None:
        """
        Continuous worker loop. Polls the queue, processes one job at a time.
        Each job runs inside its own database session to avoid long-lived
        transactions. Designed to run as a background asyncio task.

        After a batch of jobs drains the queue, areindex() is called to
        retrain the IVFFlat centroids so that new embeddings are well-clustered.
        """
        from rag_api.database import AsyncSessionDB

        logger.info("Indexing worker started (poll_interval=%.1fs)", poll_interval)
        reindex_needed = False
        while True:
            try:
                job_found = False
                async with AsyncSessionDB() as session:
                    svc = IndexingService(
                        db=session,
                        vector_store=self.vector_store,
                        settings=self.settings,
                    )
                    job = await svc.claim_next_job()
                    if job is not None:
                        job_found = True
                        logger.info(
                            "Processing job %s (%s %s/%s attempt %d)",
                            job.id,
                            job.operation,
                            job.source_type,
                            job.source_id,
                            job.attempts,
                        )
                        await svc.process_job(job)
                        reindex_needed = True

                if not job_found:
                    if reindex_needed:
                        logger.info("Queue drained — rebuilding vector index")
                        try:
                            await self.vector_store.areindex()
                        except Exception:
                            logger.error(
                                "areindex() failed — continuing", exc_info=True
                            )
                        reindex_needed = False
                    await asyncio.sleep(poll_interval)

            except asyncio.CancelledError:
                logger.info("Indexing worker stopping")
                break
            except Exception:
                logger.error(
                    "Unexpected error in worker loop — continuing", exc_info=True
                )
                await asyncio.sleep(poll_interval)
