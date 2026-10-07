"""
Indexing pipeline for the content & embedding domain.

Responsibilities:
- Enqueue documents from CMS webhooks or manual triggers
- Claim jobs atomically via SELECT … FOR UPDATE SKIP LOCKED
- Process jobs: load sources → chunk → embed → store in PGVector + document_chunks shadow table
- Seed the active EmbeddingModel catalog row on startup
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
from urllib.parse import urlparse
from uuid import UUID

import httpx
import tiktoken
from langchain_core.documents import Document
from langchain_postgres import PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete, func, insert, select
from sqlalchemy.ext.asyncio import AsyncSession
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

logger = logging.getLogger(__name__)

# Shared tiktoken encoder — cl100k_base covers GPT-4 and text-embedding-3-*
_tokenizer = tiktoken.get_encoding("cl100k_base")


# ---------------------------------------------------------------------------
# Startup seeding
# ---------------------------------------------------------------------------


async def seed_active_embedding_model(
    db: AsyncSession, settings: Settings
) -> EmbeddingModel:
    """
    Ensure the active EmbeddingModel row exists for the configured LLM
    deployment. Idempotent — safe to call on every app restart.
    """
    result = await db.execute(
        select(EmbeddingModel).where(EmbeddingModel.is_active == True)  # noqa: E712
    )
    active = result.scalar_one_or_none()
    if active:
        return active

    model = EmbeddingModel(
        provider=settings.AI_SERVICE_CHAT_MODEL_PROVIDER,
        model_name=settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
        deployment_name=settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
        dimensions=settings.AI_SERVICE_EMBEDDING_DIMENSIONS,
        is_active=True,
    )
    db.add(model)
    await db.commit()
    await db.refresh(model)
    logger.info(
        "Seeded active embedding model: %s (%d dims)",
        model.model_name,
        model.dimensions,
    )
    return model


# ---------------------------------------------------------------------------
# Source loading helpers
# ---------------------------------------------------------------------------

_YOUTUBE_RE = re.compile(r"(youtu\.be/|youtube\.com/watch\?.*v=)([\w-]+)")

# Language codes supported for PostgreSQL FTS configs — must stay in sync with
# _LANG_TO_PG_FTS in chat.py. Unknown codes fall back to the CMS locale.
_SUPPORTED_CONTENT_LANGS = {"es", "en"}

# Ranks queued operations so a newer, stronger intent can supersede a weaker one
# that has not started yet (see enqueue_document). Removal outranks hiding, and
# hiding outranks (re)indexing: acting on stale intent would leave content the
# CMS has withdrawn either retrievable or orphaned.
_OPERATION_PRECEDENCE = {
    IndexingOperation.INDEX: 1,
    IndexingOperation.REINDEX: 1,
    IndexingOperation.DISABLE: 2,
    IndexingOperation.DELETE: 3,
}

# Summary prefix injected into each chunk's page_content during indexing.
# Exported so consumers (e.g. the generate node) can strip it without
# duplicating the format string.
_CHUNK_SUMMARY_OPEN = "[Resumen: "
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
_CHUNK_METADATA_OPEN = "[Metadatos: "
_CHUNK_METADATA_CLOSE = "]\n"
CHUNK_METADATA_PREFIX_RE = re.compile(
    r"^" + re.escape(_CHUNK_METADATA_OPEN) + r".*?" + re.escape(_CHUNK_METADATA_CLOSE),
    re.DOTALL,
)


def _metadata_header(cms_metadata: dict) -> str:
    """Build a compact metadata header to prepend to each chunk before embedding.

    Fields are joined with ' | ' separators in label-value form so the embedding
    model receives them as natural text tokens. Empty fields are omitted. Returns
    "" when no metadata is available so callers can concatenate unconditionally.
    """
    parts = []
    for label, key in (
        ("Título", "titulo"),
        ("Autores", "autores"),
        ("Etiquetas", "etiquetas"),
        ("Fecha", "fecha"),
    ):
        val = (cms_metadata.get(key) or "").strip()
        if val:
            parts.append(f"{label}: {val}")
    if not parts:
        return ""
    return f"{_CHUNK_METADATA_OPEN}{' | '.join(parts)}{_CHUNK_METADATA_CLOSE}"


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
# tier). CMS-hosted files use their own token-authenticated request instead.
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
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


def _safe_extract(archive, dest: str) -> None:
    """Extract archive members, rejecting any path that escapes *dest*.

    Works with both zipfile.ZipFile and rarfile.RarFile (both expose
    .infolist() and .extractall()).
    Raises ValueError on path traversal attempts.
    """
    dest_path = Path(dest).resolve()
    for member in archive.infolist():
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


async def _load_compressed(
    url: str,
    token: Optional[str],
    settings: Settings,
    *,
    hostname: str | None = None,
    resolved_ip: str | None = None,
) -> list[Document]:
    """Download a ZIP or RAR, extract all supported files, load each with DocumentConverter.

    When hostname and resolved_ip are provided the connection is made to the
    pre-resolved IP to prevent DNS-rebinding TOCTOU attacks (external archives only;
    CMS-hosted archives pass token instead).
    """
    ext = Path(url.split("?")[0]).suffix.lower()
    max_download = settings.INDEXING_MAX_DOWNLOAD_BYTES
    tmp = tempfile.mkdtemp()
    try:
        archive_path = Path(tmp) / f"archive{ext}"
        # Browser headers for external hosts (WAF 403 protection); add the CMS
        # bearer token when present (harmless to send alongside).
        req_headers = dict(_BROWSER_HEADERS)
        if token:
            req_headers["Authorization"] = f"Bearer {token}"
        transport: httpx.AsyncHTTPTransport | None = None
        if hostname is not None and resolved_ip is not None:
            transport = _PinnedIPTransport(hostname, resolved_ip)
        async with httpx.AsyncClient(
            transport=transport, timeout=60, follow_redirects=False
        ) as client:
            async with client.stream("GET", url, headers=req_headers) as r:
                r.raise_for_status()
                downloaded = 0
                with archive_path.open("wb") as f:
                    async for chunk in r.aiter_bytes(chunk_size=65536):
                        downloaded += len(chunk)
                        if downloaded > max_download:
                            raise RuntimeError(
                                f"Archive download exceeds size limit "
                                f"({max_download} bytes)"
                            )
                        f.write(chunk)

        logger.info("Loading archive %s (%s)", url, ext)
        loop = asyncio.get_running_loop()

        def _extract():
            if ext == ".zip":
                with zipfile.ZipFile(archive_path) as zf:
                    _safe_extract(zf, tmp)
            elif ext == ".rar":
                import rarfile

                with rarfile.RarFile(archive_path) as rf:
                    _safe_extract(rf, tmp)

        await loop.run_in_executor(None, _extract)

        extracted_files = [
            p for p in Path(tmp).rglob("*") if p.is_file() and p != archive_path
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
                loaded = await _load_with_docling(
                    str(p), enable_ocr=p.suffix.lower() in _IMAGE_EXTENSIONS
                )
                for d in loaded:
                    d.metadata["source_url"] = url  # attribute to archive URL
                docs.extend(loaded)
            except Exception as e:
                logger.warning("Could not load %s from archive: %s", p.name, e)
        logger.info(
            "Archive %s: loaded %d doc(s) from %d file(s)",
            url,
            len(docs),
            files_attempted,
        )
        return docs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# CMS content fetching
# ---------------------------------------------------------------------------


async def fetch_cms_content(
    entry_id: str, settings: Settings, locale: Optional[str] = None
) -> dict:
    """
    Fetch a CMS contents entry with all sources populated.

    Returns:
        {
          "sources": ["https://...", ...],
          "metadata": {
              "documentId": "...", "titulo": "...", "descripcion": "...",
              "fecha": "...", "autores": "...", "etiquetas": "..."
          }
        }
    Raises RuntimeError if the HTTP request fails.
    """
    qs = (
        "include[sources][include]=*"
        "&include[autores][include][fields][0]=nombre"
        "&include[autores][include][fields][1]=apellido"
        "&include[etiquetas][include]=*"
    )
    if locale:
        qs += f"&locale={locale}"
    base_url = f"{settings.CMS_URL.rstrip('/')}/api/contents/{entry_id}?{qs}"
    headers = {"Authorization": f"Bearer {settings.CMS_API_TOKEN}"}

    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(base_url, headers=headers)
        r.raise_for_status()
        data = r.json()
    entry = data.get("data", data)
    # CMS v4 wraps fields in attributes
    if "attributes" in entry:
        entry = {"id": entry.get("id"), **entry["attributes"]}

    sources: list[str] = []
    # CMS emits absent relations as ``null`` (key present, value null), so
    # ``.get(key, [])`` returns None rather than the default — guard with ``or []``.
    for source in entry.get("sources") or []:
        comp = source.get("__component", "")
        if comp == "content-sources.archivos":
            for upload in source.get("uploads") or []:
                sources.append(settings.CMS_URL.rstrip("/") + upload["url"])
        elif comp == "content-sources.externo":
            if url_ := source.get("url"):
                sources.append(url_)

    metadata = {
        "documentId": entry.get("documentId") or str(entry.get("id", entry_id)),
        "titulo": entry.get("titulo") or entry.get("title") or f"Documento {entry_id}",
        "descripcion": entry.get("descripcion") or "",
        "fecha": entry.get("fecha") or "",
        "autores": ", ".join(
            " ".join(filter(None, [a.get("nombre", ""), a.get("apellido", "")])).strip()
            for a in (entry.get("autores") or [])
        ),
        "etiquetas": ", ".join(
            e.get("nombre", "") for e in (entry.get("etiquetas") or [])
        ),
    }
    # Availability is returned alongside `metadata` rather than inside it: the
    # metadata dict is spread into DocumentSource.metadata_ at index time, where
    # it would become a snapshot that a later disable never refreshes.
    available = entry.get("available", True) is not False

    return {"sources": sources, "metadata": metadata, "available": available}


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


async def _load_cms_file(url: str, settings: Settings) -> list[Document]:
    """Stream a CMS-hosted file to disk with auth token, then load it.

    Streams to a temp file so peak memory stays bounded by the chunk size, not
    the file size (uploads go up to INDEXING_MAX_DOWNLOAD_BYTES).
    """
    max_bytes = settings.INDEXING_MAX_DOWNLOAD_BYTES
    headers = {"Authorization": f"Bearer {settings.CMS_API_TOKEN}"}
    suffix = Path(url.split("?")[0]).suffix.lower() or ".bin"
    tmp = tempfile.mkdtemp()
    try:
        tmp_path = Path(tmp) / f"file{suffix}"
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream("GET", url, headers=headers) as r:
                r.raise_for_status()
                total = 0
                with tmp_path.open("wb") as fh:
                    async for chunk in r.aiter_bytes(chunk_size=65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise RuntimeError(
                                f"CMS file exceeds size limit ({max_bytes} bytes)"
                            )
                        fh.write(chunk)

        # Plain-text files don't need Docling
        if suffix in _PLAIN_TEXT_EXTENSIONS:
            text = tmp_path.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                raise RuntimeError(f"Plain-text CMS file is empty: {url}")
            return [Document(page_content=text, metadata={"source_url": url})]

        docs = await _load_with_docling(
            str(tmp_path), enable_ocr=suffix in _IMAGE_EXTENSIONS
        )
        for d in docs:
            d.metadata["source_url"] = url
        return docs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def _load_source(url: str, settings: Settings) -> list[Document]:
    """Route a single source URL to the appropriate loader."""
    is_cms_url = url.startswith(settings.CMS_URL.rstrip("/"))

    # SSRF protection: validate external URLs before any fetch.
    # _validate_url resolves DNS once and returns the first resolved IP.  All
    # subsequent HTTP calls use _PinnedIPTransport to connect to that exact IP,
    # preventing DNS-rebinding TOCTOU attacks.
    resolved_ip: str | None = None
    hostname: str | None = None
    if not is_cms_url and not _extract_youtube_id(url):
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
        token = settings.CMS_API_TOKEN if is_cms_url else None
        return await _load_compressed(
            url, token, settings, hostname=hostname, resolved_ip=resolved_ip
        )

    # Plain-text files — Docling doesn't support .txt, load directly
    if ext in _PLAIN_TEXT_EXTENSIONS:
        logger.debug("Loading source [plain-text]: %s", url)
        try:
            return await _load_plain_text(
                url, settings, hostname=hostname, resolved_ip=resolved_ip
            )
        except Exception as exc:
            raise RuntimeError(f"Plain-text load failed for {url}: {exc}") from exc

    # File hosted on CMS — must be downloaded with auth before passing to Docling
    if url.startswith(settings.CMS_URL.rstrip("/")):
        logger.debug("Loading source [cms-file]: %s", url)
        try:
            return await _load_cms_file(url, settings)
        except Exception as exc:
            raise RuntimeError(
                f"DoclingLoader failed for CMS file {url}: {exc}"
            ) from exc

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
        source_type: str,
        source_id: str,
        language: Optional[str] = None,
        operation: str = IndexingOperation.INDEX,
        priority: int = 0,
        skip_cooldown: bool = False,
    ) -> Optional[IndexingQueue]:
        """
        Create a new IndexingQueue job. Returns None (without creating a job) when:
        - a pending|processing job for the same (source_type, source_id, language) already exists, or
        - the source was indexed within the cooldown window (unless skip_cooldown=True).

        skip_cooldown should be True for deliberate manual enqueues so the cooldown
        does not block them; leave False (default) for webhook-triggered enqueues to
        prevent the post-index CMS write-back from looping.
        """
        # Avoid duplicate pending|processing jobs for the same source + locale.
        #
        # Deduplication is operation-aware: collapsing an incoming operation into
        # an unrelated queued one loses writes that nothing will re-fire, because
        # CMS emits a webhook per edit and never replays.
        existing = await self.db.execute(
            select(IndexingQueue).where(
                IndexingQueue.source_type == source_type,
                IndexingQueue.source_id == source_id,
                IndexingQueue.language == language,
                IndexingQueue.status.in_(
                    [IndexingJobStatus.PENDING, IndexingJobStatus.PROCESSING]
                ),
            )
        )
        existing_job = existing.scalars().first()
        if existing_job:
            incoming_rank = _OPERATION_PRECEDENCE.get(operation, 0)
            existing_rank = _OPERATION_PRECEDENCE.get(existing_job.operation, 0)

            if (
                existing_job.status == IndexingJobStatus.PROCESSING
                and incoming_rank > existing_rank
            ):
                # The running job already read its input (e.g. _handle_index has
                # refetched the entry from CMS), so upgrading its row would
                # change nothing. Let a second job follow it instead.
                logger.info(
                    "Enqueueing %s for %s/%s alongside in-flight %s job",
                    operation,
                    source_type,
                    source_id,
                    existing_job.operation,
                )
            elif incoming_rank > existing_rank:
                # CMS's row is the source of truth and the queued job has not
                # started, so the newest intent wins outright.
                logger.info(
                    "Upgrading pending %s job to %s for %s/%s [job_id=%s]",
                    existing_job.operation,
                    operation,
                    source_type,
                    source_id,
                    existing_job.id,
                )
                existing_job.operation = operation
                existing_job.scheduled_at = datetime.now(timezone.utc)
                await self.db.commit()
                await self.db.refresh(existing_job)
                return existing_job
            else:
                # Same or weaker intent — the queued job already covers it.
                logger.debug(
                    "Skipping duplicate enqueue for %s/%s/%s",
                    source_type,
                    source_id,
                    language,
                )
                return existing_job

        # Fetch the existing DocumentSource (needed for cooldown check and job linkage)
        # DocumentSource stores language-only (e.g. "es"), not the full locale ("es-MX")
        ds_result = await self.db.execute(
            select(DocumentSource)
            .where(
                DocumentSource.source_type == source_type,
                DocumentSource.source_id == source_id,
                DocumentSource.language
                == (language.split("-")[0] if language else None),
            )
            .order_by(DocumentSource.last_indexed_at.desc().nulls_last())
        )
        # All matching rows, newest first. The unique constraint
        # uq_document_sources_type_id_lang does NOT cover NULL-language rows
        # (Postgres treats NULL != NULL) and there is intentionally no partial
        # unique index, so two concurrent index jobs for the same NULL-language
        # doc can each INSERT a row. See docs/indexing.md for the trade-off
        # and manual de-duplication.
        doc_sources = list(ds_result.scalars().all())
        # The newest row is the one a new job links to.
        doc_source = doc_sources[0] if doc_sources else None

        # Nothing to hide: no row means the document was never indexed, and an
        # already-unavailable one would only be rewritten to the same value. The
        # second case is also a brake, a disable that created a job every time
        # could be re-triggered indefinitely, and disable bypasses the cooldown.
        if operation == IndexingOperation.DISABLE and not any(
            ds.available for ds in doc_sources
        ):
            logger.debug(
                "Skipping disable enqueue for %s/%s — nothing indexed and available",
                source_type,
                source_id,
            )
            return None

        # Drop webhook-triggered re-index requests that arrive during the cooldown
        # window after a successful index. This prevents the post-index CMS update
        # (writing indexed_at/resumen) from firing a webhook that loops back into indexing.
        #
        # `delete` and `disable` are exempt: both are user intent to withdraw
        # content, and dropping them would leave it retrievable with no webhook
        # to retry. The `available` check matters for the same reason, a hidden
        # row keeps status == "indexed" and a recent last_indexed_at, so without
        # it a re-enable inside the window would be swallowed and the document
        # would stay hidden until someone edited it again.
        if (
            not skip_cooldown
            and operation not in (IndexingOperation.DELETE, IndexingOperation.DISABLE)
            and doc_sources
            and all(
                ds.status == DocumentSourceStatus.INDEXED
                and ds.available
                and ds.last_indexed_at is not None
                for ds in doc_sources
            )
        ):
            age = min(
                (datetime.now(timezone.utc) - ds.last_indexed_at).total_seconds()
                for ds in doc_sources
            )
            cooldown = self.settings.INDEXING_POST_INDEX_COOLDOWN_SECONDS
            if age < cooldown:
                logger.debug(
                    "Skipping enqueue for %s/%s/%s — indexed %.0fs ago (cooldown=%ds)",
                    source_type,
                    source_id,
                    language,
                    age,
                    cooldown,
                )
                return None

        job = IndexingQueue(
            document_source_id=doc_source.id if doc_source else None,
            source_type=source_type,
            source_id=source_id,
            language=language,
            operation=operation,
            priority=priority,
        )
        self.db.add(job)
        await self.db.commit()
        await self.db.refresh(job)
        logger.info("Enqueued %s job for %s/%s", operation, source_type, source_id)
        return job

    async def claim_next_job(self) -> Optional[IndexingQueue]:
        """
        Atomically claim the next pending job using SELECT … FOR UPDATE SKIP LOCKED.
        Returns None when the queue is empty or all pending jobs are locked.
        """
        result = await self.db.execute(
            select(IndexingQueue)
            .where(
                IndexingQueue.status == IndexingJobStatus.PENDING,
                IndexingQueue.scheduled_at <= func.now(),
            )
            .order_by(IndexingQueue.priority.desc(), IndexingQueue.scheduled_at.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        job = result.scalar_one_or_none()
        if job is None:
            return None

        job.status = IndexingJobStatus.PROCESSING
        job.started_at = datetime.now(timezone.utc)
        job.attempts += 1
        await self.db.commit()
        return job

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    async def process_job(self, job: IndexingQueue) -> None:
        """Dispatch to the appropriate handler and update job status."""
        try:
            if job.operation == IndexingOperation.DELETE:
                await self._handle_delete(job)
            elif job.operation == IndexingOperation.DISABLE:
                await self._handle_disable(job)
            elif job.operation in (IndexingOperation.INDEX, IndexingOperation.REINDEX):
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
            else:
                # Exponential backoff: 5, 25, 125 minutes
                job.status = IndexingJobStatus.PENDING
                job.scheduled_at = datetime.now(timezone.utc) + timedelta(
                    minutes=5**job.attempts
                )
        finally:
            await self.db.commit()

    async def _handle_index(self, job: IndexingQueue) -> None:
        """
        Index or re-index a content:
        1. Fetch full entry from CMS (always — payload content is ignored)
        2. Load all sources (YouTube transcripts, files via Docling, compressed archives)
        3. Aggregate text for change detection — sort pages so hash is stable regardless of the order CMS returns sources
        4. Fetch or create DocumentSource
        5. Skip re-indexing if unchanged, but still run post-index CMS update
        6. Delete old chunks if re-indexing
        7. Split — preserves per-doc metadata (including source URL) per chunk
        8. Generate per-source summaries in parallel (non-fatal)
        9. Generate overall summary (non-fatal)
        10. Build contextualized documents with summary prefix for embedding
        11. Embed contextualized chunks
        12. Upsert document source
        13. Write document_chunks shadow rows using original (non-prefixed) text
        14. Post-index: update CMS and propagate overall summary to metadata
        """
        # 1. Fetch full entry from CMS (always — ignore payload content)
        try:
            cms = await fetch_cms_content(
                job.source_id, self.settings, locale=job.language
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not fetch CMS entry {job.source_id}: {exc}"
            ) from exc

        # CMS is authoritative on availability, so this guard also covers the
        # paths that never see a webhook payload: manual /enqueue calls and
        # scripts/reindex_all.py. It runs before any source is loaded, so an
        # unavailable entry costs no downloads, summaries or embeddings.
        if not cms.get("available", True):
            logger.info(
                "Content %s is not available in the CMS, disabling instead of indexing",
                job.source_id,
            )
            await self._handle_disable(job)
            return

        # --- content path ---
        sources: list[str] = cms["sources"]
        cms_metadata: dict = cms["metadata"]
        title: str = cms_metadata["titulo"]

        logger.info(
            "Indexing content %s [%s] — %d source(s)",
            job.source_id,
            title,
            len(sources),
        )

        if not sources:
            raise ValueError(f"No sources found for content {job.source_id}")

        cms_public_url = (
            f"{self.settings.PUBLIC_CONTENT_BASE_URL.rstrip('/')}/{job.source_id}"
            if self.settings.PUBLIC_CONTENT_BASE_URL
            else None
        )

        # 2. Load all sources in parallel
        load_results = await asyncio.gather(
            *[_load_source(url, self.settings) for url in sources],
            return_exceptions=True,
        )
        all_docs: list[Document] = []
        for src_url, result in zip(sources, load_results):
            if isinstance(result, Exception):
                logger.warning("Failed to load source %s", src_url, exc_info=result)
                continue
            elif not result:
                logger.warning("Source %s returned no content", src_url)
                continue
            for d in result:
                d.metadata.update(
                    {
                        "source_url": d.metadata.get("source_url", src_url),
                        "cms_public_url": cms_public_url,
                        "documentId": cms_metadata["documentId"],
                        "source_type": job.source_type,
                        "title": title,
                        "autores": cms_metadata["autores"],
                        "etiquetas": cms_metadata["etiquetas"],
                        "fecha": cms_metadata["fecha"],
                    }
                )
            all_docs.extend(result)

        if not all_docs:
            raise ValueError(
                f"All sources failed to load for content {job.source_id}"
            )

        ok_sources = sum(1 for r in load_results if not isinstance(r, Exception) and r)
        logger.debug(
            "Loaded %d/%d source(s) for content %s (%d docs)",
            ok_sources,
            len(sources),
            job.source_id,
            len(all_docs),
        )

        # 3. Aggregate text for change detection — sort pages so hash is stable
        #    regardless of the order CMS returns sources
        sorted_pages = sorted(
            d.page_content for d in all_docs if d.page_content.strip()
        )
        combined_text = "\n\n".join(sorted_pages)
        content_hash = hashlib.sha256(combined_text.encode()).hexdigest()

        # 4. Fetch or create DocumentSource
        # DocumentSource stores language-only (e.g. "es"), not the full locale ("es-MX")
        ds_language = job.language.split("-")[0] if job.language else None
        ds_result = await self.db.execute(
            select(DocumentSource)
            .where(
                DocumentSource.source_type == job.source_type,
                DocumentSource.source_id == job.source_id,
                DocumentSource.language == ds_language,
            )
            .order_by(DocumentSource.last_indexed_at.desc().nulls_last())
        )
        # Tolerate duplicate NULL-language rows (see enqueue_document): pick newest.
        doc_source = ds_result.scalars().first()
        active_model = await self._get_active_embedding_model()

        # 5. Skip re-indexing if unchanged, but still run post-index CMS update
        #
        # `available` is part of the condition because a disabled row keeps
        # status == "indexed".
        if (
            doc_source is not None
            and doc_source.content_hash == content_hash
            and doc_source.status == DocumentSourceStatus.INDEXED
            and doc_source.available
            and (
                active_model is None or doc_source.embedding_model_id == active_model.id
            )
        ):
            logger.info(
                "Skipping unchanged content %s — running post-index update",
                job.source_id,
            )
            job.document_source_id = doc_source.id
            doc_source.last_indexed_at = datetime.now(timezone.utc)
            await self.db.commit()

            # Retry summary generation when a previous attempt produced nothing.
            existing_summary = (doc_source.metadata_ or {}).get("summary", "")
            if not existing_summary:
                try:
                    _MAX_SUMMARY_TOKENS = 16000
                    tokens = _tokenizer.encode(combined_text)
                    text_input = (
                        _tokenizer.decode(tokens[:_MAX_SUMMARY_TOKENS])
                        if len(tokens) > _MAX_SUMMARY_TOKENS
                        else combined_text
                    )
                    existing_summary = await generate_summary(
                        text=text_input, title=title
                    )
                    doc_source.metadata_ = {
                        **(doc_source.metadata_ or {}),
                        "summary": existing_summary,
                    }
                    await self.db.commit()
                    logger.info(
                        "Regenerated missing summary for unchanged %s", job.source_id
                    )
                except Exception as exc:
                    logger.warning(
                        "Summary retry on skip failed for %s: %s", job.source_id, exc
                    )

            try:
                await self._update_cms_post_index(
                    job.source_id, existing_summary, locale=job.language
                )
            except Exception as exc:
                logger.warning(
                    "Post-index update failed for unchanged %s: %s", job.source_id, exc
                )
            return

        # 6. Delete old chunks if re-indexing
        if doc_source is not None:
            await self._delete_chunks(doc_source)

        # 7. Split — preserves per-doc metadata (including source URL) per chunk.
        # `cms_source_url` here is the CMS content URL, stored only in DocumentSource
        # (DB record). It is NOT injected into chunk metadata; each chunk's metadata
        # carries its own "source_url" inherited from the loader (see step 8 / step 10).
        cms_source_url = f"{self.settings.CMS_URL.rstrip('/')}/api/{job.source_type}/{job.source_id}"
        texts = self._splitter.split_documents(all_docs)
        if not texts:
            raise ValueError(f"Text splitting produced no chunks for {job.source_id}")
        logger.debug("Split content %s into %d chunk(s)", job.source_id, len(texts))

        # 8. Generate per-source summaries in parallel (non-fatal).
        # "source_url" in chunk/doc metadata is the *individual source URL*, set by each
        # loader — not the content URL stored in `source_url` above:
        #   - CMS files  → _load_cms_file sets it to the CMS upload URL
        #   - External URLs → Docling / BeautifulSoup set it to the external URL
        #   - ZIP archives  → all files extracted from the archive share source_url = zip_url
        # Grouping all_docs by this key gives one summary per source, not per content.
        _MAX_SUMMARY_TOKENS = 16000
        unique_sources = list(
            dict.fromkeys(d.metadata.get("source_url", "") for d in all_docs)
        )
        source_texts: dict[str, str] = {}
        for d in all_docs:
            src = d.metadata.get("source_url", "")
            source_texts[src] = source_texts.get(src, "") + "\n\n" + d.page_content

        async def _summarize_source(src: str) -> tuple[str, str]:
            raw = source_texts[src]
            tokens = _tokenizer.encode(raw)
            text_input = (
                _tokenizer.decode(tokens[:_MAX_SUMMARY_TOKENS])
                if len(tokens) > _MAX_SUMMARY_TOKENS
                else raw
            )
            summary = await generate_summary(text=text_input, title=title)
            return src, summary

        summary_results = await asyncio.gather(
            *[_summarize_source(src) for src in unique_sources],
            return_exceptions=True,
        )
        source_summaries: dict[str, str] = {}
        for src, result in zip(unique_sources, summary_results):
            if isinstance(result, Exception):
                logger.warning(
                    "Summary generation failed for source %s: %s", src, result
                )
            else:
                source_summaries[src] = result[1]

        # 9. Generate overall summary and detect content language from concatenated summaries.
        # Using the aggregated summary (not raw source text) is cheaper and sufficient for
        # language detection — summaries preserve the dominant language of the document.
        # Falls back to ds_language (CMS locale) if the call fails or returns an
        # unsupported language code.
        overall_summary = ""
        content_language = ds_language or "es"
        try:
            if source_summaries:
                combined_summaries = "\n\n".join(source_summaries.values())
                result = await generate_summary_with_language(
                    text=combined_summaries, title=title
                )
                overall_summary = result.summary
                if result.language and result.language in _SUPPORTED_CONTENT_LANGS:
                    content_language = result.language
                    if content_language != ds_language:
                        logger.info(
                            "Detected content language '%s' (CMS locale: '%s') for %s",
                            content_language,
                            ds_language,
                            job.source_id,
                        )
        except Exception as exc:
            logger.warning(
                "Overall summary/language detection failed for %s: %s",
                job.source_id,
                exc,
            )

        # 10. Build contextualized documents with metadata header + per-source
        # summary prefix for embedding. split_documents propagates each parent
        # doc's metadata (including "source_url") to its chunks, so
        # `doc.metadata["source_url"]` here is the same source URL used as the
        # key in source_summaries — the lookup correctly maps chunk → source summary.
        # The metadata header makes dense retrieval metadata-aware without
        # touching the retrieval pipeline; sparse retrieval gets metadata
        # awareness via the metadata_tsv column populated in step 12.
        metadata_header = _metadata_header(cms_metadata)
        contextualized_texts = [
            Document(
                page_content=(
                    metadata_header
                    + (
                        f"{_CHUNK_SUMMARY_OPEN}{source_summaries[src]}{_CHUNK_SUMMARY_CLOSE}"
                        if (src := doc.metadata.get("source_url", ""))
                        in source_summaries
                        else ""
                    )
                    + doc.page_content
                ),
                metadata=doc.metadata,
            )
            for doc in texts
        ]

        # 11. Embed and store contextualized documents — returns list of assigned IDs (strings)
        embedding_ids = await self.vector_store.aadd_documents(contextualized_texts)
        logger.info(
            "Embedded and stored %d chunk(s) for content %s",
            len(texts),
            job.source_id,
        )

        # 12. Upsert DocumentSource first so doc_source.id is available for chunks
        if doc_source is None:
            doc_source = DocumentSource(
                source_type=job.source_type,
                source_id=job.source_id,
                source_url=cms_source_url,
                title=title,
                language=ds_language,
                embedding_model_id=active_model.id if active_model else None,
                pgvector_table_name=self.vector_store.get_table_name(),
                metadata_={
                    **cms_metadata,
                    "language": ds_language,
                    "content_language": content_language,
                },
            )
            self.db.add(doc_source)
            await self.db.flush()  # populate doc_source.id

        doc_source.title = title
        doc_source.content_hash = content_hash
        doc_source.char_count = len(combined_text)
        doc_source.chunk_count = len(texts)
        doc_source.status = DocumentSourceStatus.INDEXED
        # Reaching step 12 means CMS reported the entry as available (the
        # guard at step 1 diverts it otherwise), so this also completes a
        # re-enable.
        doc_source.available = True
        doc_source.last_indexed_at = datetime.now(timezone.utc)
        doc_source.metadata_ = {
            **cms_metadata,
            "language": ds_language,
            "content_language": content_language,
        }
        doc_source.pgvector_table_name = self.vector_store.get_table_name()
        if active_model:
            doc_source.embedding_model_id = active_model.id

        # Populate metadata_tsv for BM25 Stage 1 metadata-aware candidate retrieval.
        # Uses the same FTS config as content_tsv (content_language) so query-side
        # stemming is symmetric. Wrapped in unaccent() so author names match across
        # diacritic variants ("García" ↔ "Garcia").
        pg_fts_config = "spanish" if content_language == "es" else "english"
        metadata_text_parts = [
            title or "",
            cms_metadata.get("autores") or "",
            cms_metadata.get("etiquetas") or "",
            cms_metadata.get("fecha") or "",
        ]
        metadata_text = " ".join(p for p in metadata_text_parts if p.strip())
        if metadata_text.strip():
            doc_source.metadata_tsv = func.to_tsvector(
                pg_fts_config, func.unaccent(metadata_text)
            )
        else:
            doc_source.metadata_tsv = None

        job.document_source_id = doc_source.id

        # 13. Write document_chunks shadow rows using original (non-prefixed) text
        #     so BM25 full-text search operates on clean keyword content
        chunk_text_list = [d.page_content for d in texts]
        await self._insert_document_chunks(
            source_id=doc_source.id,
            chunks_data=list(zip(embedding_ids, chunk_text_list)),
            language=content_language,
        )

        await self.db.flush()

        # Commit indexing data before CMS PUT so the cooldown check works
        await self.db.commit()

        # 14. Post-index: update CMS and propagate overall summary to metadata
        try:
            await self._update_cms_post_index(
                job.source_id, overall_summary, locale=job.language
            )

            # Propagate summary to DocumentSource metadata
            doc_source.metadata_ = {
                **(doc_source.metadata_ or {}),
                "summary": overall_summary,
            }

            await self.db.flush()
            logger.info("Post-index tasks completed for %s", job.source_id)
        except Exception as exc:
            logger.warning(
                "Post-index tasks failed for %s (indexing still succeeded): %s",
                job.source_id,
                exc,
            )

    async def _handle_disable(self, job: IndexingQueue) -> None:
        """Hide a document from retrieval without removing anything.

        Sets ``available = False`` on every DocumentSource row for this document
        and leaves chunks, vectors and content_hash untouched, so re-enabling is
        an ordinary re-index (see _handle_index).

        Two invariants this method must keep:

        * **No network I/O.** Writing back to CMS here would fire another
          ``entry.update`` webhook, which maps straight back to ``disable``, and
          the post-index cooldown deliberately does not apply to disable, so the
          loop would have no brake.
        * **Every matching row**, not just the newest. ``content`` is not
          localized, so ``language`` is NULL for all real content and the unique
          constraint does not apply (see docs/indexing.md).
        """
        ds_result = await self.db.execute(
            select(DocumentSource).where(
                DocumentSource.source_type == job.source_type,
                DocumentSource.source_id == job.source_id,
                DocumentSource.language
                == (job.language.split("-")[0] if job.language else None),
            )
        )
        doc_sources = list(ds_result.scalars().all())
        if not doc_sources:
            logger.info(
                "Disable requested for unknown source %s/%s, nothing to do",
                job.source_type,
                job.source_id,
            )
            return

        disabled = 0
        for doc_source in doc_sources:
            # An archived source has already had its chunks deleted; marking it
            # unavailable would claim chunks are being retained when none exist.
            if doc_source.status == DocumentSourceStatus.ARCHIVED:
                continue
            doc_source.available = False
            disabled += 1

        if disabled:
            await self.db.flush()
        logger.info(
            "Disabled %s/%s (%d row(s) marked unavailable, chunks retained)",
            job.source_type,
            job.source_id,
            disabled,
        )

    async def _handle_delete(self, job: IndexingQueue) -> None:
        """Remove all embeddings and source metadata for a document."""
        ds_result = await self.db.execute(
            select(DocumentSource)
            .where(
                DocumentSource.source_type == job.source_type,
                DocumentSource.source_id == job.source_id,
                DocumentSource.language
                == (job.language.split("-")[0] if job.language else None),
            )
            .order_by(DocumentSource.last_indexed_at.desc().nulls_last())
        )
        # Tolerate duplicate NULL-language rows (see enqueue_document): pick newest.
        doc_source = ds_result.scalars().first()
        if doc_source is None:
            logger.info(
                "Delete requested for unknown source %s/%s — nothing to do",
                job.source_type,
                job.source_id,
            )
            return

        deleted_count = await self._delete_chunks(doc_source)
        logger.info(
            "Deleted chunks for %s/%s (%d chunk(s) removed)",
            job.source_type,
            job.source_id,
            deleted_count,
        )
        doc_source.status = DocumentSourceStatus.ARCHIVED
        doc_source.chunk_count = 0
        # Clear the hash so the skip-unchanged branch in _handle_index can never
        # short-circuit a re-index of a source whose chunks are already gone.
        doc_source.content_hash = None
        await self.db.flush()

    async def _delete_chunks(self, doc_source: DocumentSource) -> int:
        """Remove existing embeddings from PGVector + DocumentChunk shadow rows.

        Returns the number of chunks deleted.
        """
        chunk_result = await self.db.execute(
            select(DocumentChunk.id).where(
                DocumentChunk.document_source_id == doc_source.id
            )
        )
        chunk_ids = list(chunk_result.scalars().all())
        if chunk_ids:
            await self.vector_store.adelete(ids=[str(cid) for cid in chunk_ids])
            await self.db.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_source_id == doc_source.id
                )
            )
            await self.db.flush()
        return len(chunk_ids)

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

        language = "spanish" if language.startswith("es") else "english"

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
                    "content_tsv": func.to_tsvector(language, content),
                }
            )

        await self.db.execute(insert(DocumentChunk).values(rows))

    async def _update_cms_post_index(
        self,
        source_id: str,
        summary: str,
        locale: str,
    ) -> None:
        """
        Mark a CMS content as indexed and store the generated summary.

        The locale is appended as a query parameter so CMS updates the correct
        localised version of the entry.
        """
        base = self.settings.CMS_URL.rstrip("/")
        headers = {
            "Authorization": f"Bearer {self.settings.CMS_API_TOKEN}",
            "Content-Type": "application/json",
        }
        payload = {
            "data": {
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "resumen": summary,
            }
        }
        async with httpx.AsyncClient(timeout=30) as client:
            url = f"{base}/api/contents/{source_id}{'?locale=' + locale if locale else ''}"
            r = await client.put(url, headers=headers, json=payload)
            r.raise_for_status()
            logger.info(
                "CMS content %s [%s] marked as indexed with summary",
                source_id,
                locale,
            )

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
