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
import logging
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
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
    EmbeddingModel,
    IndexingQueue,
)
from rag_api.services.ai import generate_summary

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
        # get provider from service endpoint domain name, e.g. "azure.com" from "https://my-azure-endpoint.openai.azure.com/"
        provider=settings.AI_SERVICE_ENDPOINT.split("/")[2].split(".")[-2],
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
        return [Document(page_content=text, metadata={"source": str(path_or_url)})]

    return await loop.run_in_executor(None, _load)


async def _load_compressed(url: str, token: str) -> list[Document]:
    """Download a ZIP or RAR, extract all supported files, load each with DocumentConverter."""
    ext = Path(url.split("?")[0]).suffix.lower()
    tmp = tempfile.mkdtemp()
    try:
        archive_path = Path(tmp) / f"archive{ext}"
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream("GET", url, headers=headers) as r:
                r.raise_for_status()
                with archive_path.open("wb") as f:
                    async for chunk in r.aiter_bytes(chunk_size=65536):
                        f.write(chunk)

        logger.info("Loading archive %s (%s)", url, ext)
        loop = asyncio.get_running_loop()

        def _extract():
            if ext == ".zip":
                with zipfile.ZipFile(archive_path) as zf:
                    zf.extractall(tmp)
            elif ext == ".rar":
                import rarfile

                with rarfile.RarFile(archive_path) as rf:
                    rf.extractall(tmp)

        await loop.run_in_executor(None, _extract)

        supported_files = [
            p
            for p in Path(tmp).rglob("*")
            if p.is_file()
            and p != archive_path
            and p.suffix.lower() in _SUPPORTED_EXTENSIONS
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
                    d.metadata["source"] = url  # attribute to archive URL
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
    for source in entry.get("sources", []):
        comp = source.get("__component", "")
        if comp == "content-sources.archivos":
            for upload in source.get("uploads", []):
                sources.append(settings.CMS_URL.rstrip("/") + upload["url"])
        elif comp == "content-sources.externo":
            if url_ := source.get("url"):
                sources.append(url_)

    metadata = {
        "documentId": entry.get("documentId") or str(entry.get("id", entry_id)),
        "titulo": entry.get("titulo") or entry.get("title") or f"Documento {entry_id}",
        "descripcion": entry.get("descripcion") or "",
        "fecha": entry.get("fecha") or "",
        "autores": ", ".join(a.get("nombre", "") for a in (entry.get("autores") or [])),
        "etiquetas": ", ".join(
            e.get("nombre", "") for e in (entry.get("etiquetas") or [])
        ),
    }
    return {"sources": sources, "metadata": metadata}


async def fetch_cms_publicacion(
    entry_id: str, settings: Settings, locale: Optional[str] = None
) -> dict:
    """
    Fetch a CMS publicaciones entry with all contents (and their sources) populated.
    Returns per-content entries so each content can be indexed separately.

    Returns:
        {
          "contents": [
              {
                "content_id": "abc123",
                "sources": ["url1", "url2"],
                "metadata": {
                    "documentId": "abc123", "titulo": "...", "descripcion": "...",
                    "fecha": "...", "autores": "...", "etiquetas": "..."
                }
              },
              ...
          ],
          "metadata": {   # publicacion-level metadata
              "documentId": "pub001", "titulo": "...", ...
          }
        }
    """
    qs = "include[contents][include]=*"
    if locale:
        qs += f"&locale={locale}"
    base_url = (
        f"{settings.CMS_URL.rstrip('/')}/api/publicaciones/{entry_id}?{qs}"
    )
    headers = {"Authorization": f"Bearer {settings.CMS_API_TOKEN}"}

    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(base_url, headers=headers)
        r.raise_for_status()
        data = r.json()
    entry = data.get("data", data)
    # CMS v4 wraps fields in attributes
    if "attributes" in entry:
        entry = {"id": entry.get("id"), **entry["attributes"]}

    contents: list[dict] = []
    for content in entry.get("contents", []):
        if "attributes" in content:
            content = {"id": content.get("id"), **content["attributes"]}
        cid = content.get("documentId") or str(content.get("id", ""))
        if not cid:
            continue

        c_sources: list[str] = []
        for source in content.get("sources", []):
            comp = source.get("__component", "")
            if comp == "content-sources.archivos":
                for upload in source.get("uploads", []):
                    c_sources.append(
                        settings.CMS_URL.rstrip("/") + upload["url"]
                    )
            elif comp == "content-sources.externo":
                if url_ := source.get("url"):
                    c_sources.append(url_)

        c_metadata = {
            "documentId": cid,
            "titulo": content.get("titulo")
            or content.get("title")
            or f"Content {cid}",
            "descripcion": content.get("descripcion") or "",
            "fecha": content.get("fecha") or "",
            "autores": ", ".join(
                a.get("nombre", "") for a in (content.get("autores") or [])
            ),
            "etiquetas": ", ".join(
                e.get("nombre", "") for e in (content.get("etiquetas") or [])
            ),
        }
        contents.append(
            {"content_id": cid, "sources": c_sources, "metadata": c_metadata}
        )

    metadata = {
        "documentId": entry.get("documentId") or str(entry.get("id", entry_id)),
        "titulo": entry.get("titulo")
        or entry.get("title")
        or f"Publicación {entry_id}",
        "descripcion": entry.get("descripcion") or "",
        "fecha": entry.get("fecha") or "",
        "autores": ", ".join(a.get("nombre", "") for a in (entry.get("autores") or [])),
        "etiquetas": ", ".join(
            e.get("nombre", "") for e in (entry.get("etiquetas") or [])
        ),
    }
    return {"contents": contents, "metadata": metadata}


async def _fetch_web_page(url: str) -> list[Document]:
    """
    Fetch an external web page with httpx and extract visible text via BeautifulSoup.

    Used as a fallback when Docling cannot process a plain HTML page (no structured
    document format). Strips script/style/nav/header/footer elements before extraction.

    Raises RuntimeError if the page returns no extractable text.
    """
    from bs4 import BeautifulSoup

    headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"}
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        r = await client.get(url, headers=headers)
        r.raise_for_status()

    soup = BeautifulSoup(r.content, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    if not text.strip():
        raise RuntimeError(f"No text content extractable from {url}")

    return [Document(page_content=text, metadata={"source": url})]


async def _load_cms_file(url: str, settings: Settings) -> list[Document]:
    """Download a CMS-hosted file with auth token, then load it with Docling."""
    headers = {"Authorization": f"Bearer {settings.CMS_API_TOKEN}"}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.get(url, headers=headers)
        r.raise_for_status()
        raw = r.content

    suffix = Path(url.split("?")[0]).suffix.lower() or ".bin"
    tmp = tempfile.mkdtemp()
    try:
        tmp_path = Path(tmp) / f"file{suffix}"
        tmp_path.write_bytes(raw)
        docs = await _load_with_docling(
            str(tmp_path), enable_ocr=suffix in _IMAGE_EXTENSIONS
        )
        for d in docs:
            d.metadata["source"] = url
        return docs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def _load_source(url: str, settings: Settings) -> list[Document]:
    """Route a single source URL to the appropriate loader."""
    if _extract_youtube_id(url):
        logger.debug("Loading source [youtube]: %s", url)
        try:
            text = await _fetch_youtube_transcript(url)
            return [Document(page_content=text, metadata={"source": url})]
        except Exception as exc:
            raise RuntimeError(f"YouTube transcript failed for {url}: {exc}") from exc

    ext = Path(url.split("?")[0]).suffix.lower()
    if ext in _COMPRESSED_EXTENSIONS:
        logger.debug("Loading source [archive]: %s", url)
        return await _load_compressed(url, settings.CMS_API_TOKEN)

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
    # External URL — try Docling first; fall back to plain HTTP extraction for web pages
    # (Docling works well for PDFs/DOCX but may return empty content or fail on HTML pages)
    docling_exc: Exception | None = None
    try:
        docs = await _load_with_docling(url, enable_ocr=ext in _IMAGE_EXTENSIONS)
        if docs:
            return docs
        # Docling loaded the URL but extracted nothing — treat as soft failure
        docling_exc = RuntimeError(f"Docling returned no content for {url}")
        logger.info(
            "Docling returned no content for %s — falling back to web extraction", url
        )
    except Exception as exc:
        docling_exc = exc

    # Only fall back to web-page extraction when the URL has no recognised document
    # extension (e.g. plain HTML page, unknown extension, no extension at all).
    if ext not in _SUPPORTED_EXTENSIONS:
        try:
            return await _fetch_web_page(url)
        except Exception as web_exc:
            raise RuntimeError(
                f"Failed to load {url}: Docling=({docling_exc}), HTTP=({web_exc})"
            ) from docling_exc

    raise RuntimeError(
        f"DoclingLoader failed for {url}: {docling_exc}"
    ) from docling_exc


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
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.INDEXING_CHUNK_SIZE,
            chunk_overlap=settings.INDEXING_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------

    async def enqueue_document(
        self,
        source_type: str,
        source_id: str,
        language: str = "es",
        operation: str = "index",
        priority: int = 0,
        skip_cooldown: bool = False,
    ) -> Optional[IndexingQueue]:
        """
        Create a new IndexingQueue job. Returns None (without creating a job) when:
        - a pending job for the same (source_type, source_id, language) already exists, or
        - the source was indexed within the cooldown window (unless skip_cooldown=True).

        skip_cooldown should be True for deliberate manual enqueues so the cooldown
        does not block them; leave False (default) for webhook-triggered enqueues to
        prevent the post-index CMS write-back from looping.
        """
        # Avoid duplicate pending jobs for the same source + locale
        existing = await self.db.execute(
            select(IndexingQueue).where(
                IndexingQueue.source_type == source_type,
                IndexingQueue.source_id == source_id,
                IndexingQueue.language == language,
                IndexingQueue.status == "pending",
            )
        )
        existing_job = existing.scalar_one_or_none()
        if existing_job:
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
            select(DocumentSource).where(
                DocumentSource.source_type == source_type,
                DocumentSource.source_id == source_id,
                DocumentSource.language == language.split("-")[0],
            )
        )
        doc_source = ds_result.scalar_one_or_none()

        # Drop webhook-triggered re-index requests that arrive during the cooldown
        # window after a successful index. This prevents the post-index CMS update
        # (writing indexed_at/resumen) from firing a webhook that loops back into indexing.
        if (
            not skip_cooldown
            and operation != "delete"
            and doc_source is not None
            and doc_source.status == "indexed"
            and doc_source.last_indexed_at is not None
        ):
            age = (
                datetime.now(timezone.utc) - doc_source.last_indexed_at
            ).total_seconds()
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
                IndexingQueue.status == "pending",
                IndexingQueue.scheduled_at <= func.now(),
            )
            .order_by(IndexingQueue.priority.desc(), IndexingQueue.scheduled_at.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        job = result.scalar_one_or_none()
        if job is None:
            return None

        job.status = "processing"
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
            if job.operation == "delete":
                await self._handle_delete(job)
            else:
                await self._handle_index(job)

            job.status = "completed"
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
            logger.exception(
                "Job %s failed (attempt %d): %s", job.id, job.attempts, exc
            )
            err_msg = str(exc)
            job_id = job.id
            # Roll back the aborted transaction before writing the failure status.
            await self.db.rollback()
            job = await self.db.get(IndexingQueue, job_id)
            job.error_message = err_msg
            if job.attempts >= job.max_attempts:
                job.status = "failed"
            else:
                # Exponential backoff: 5, 25, 125 minutes
                job.status = "pending"
                job.scheduled_at = datetime.now(timezone.utc) + timedelta(
                    minutes=5**job.attempts
                )
        finally:
            await self.db.commit()

    async def _handle_index(self, job: IndexingQueue) -> None:
        """
        Index or re-index a content or publicacion:
        1. Fetch full entry from CMS (always — payload content is ignored)
        2. Load all sources (YouTube transcripts, files via Docling, compressed archives)
        3. Skip if content unchanged (hash match)
        4. Delete old chunks from PGVector + document_chunks
        5. Split → embed → store in PGVector
        6. Write document_chunks shadow rows with to_tsvector()
        7. Upsert document_sources row
        """
        # 1. Fetch full entry from CMS (always — ignore payload content)
        try:
            if job.source_type == "publicacion":
                cms = await fetch_cms_publicacion(
                    job.source_id, self.settings, locale=job.language
                )
            else:
                cms = await fetch_cms_content(
                    job.source_id, self.settings, locale=job.language
                )
        except Exception as exc:
            raise RuntimeError(
                f"Could not fetch CMS entry {job.source_id}: {exc}"
            ) from exc

        # Publicacion: delegate to per-content loop and return
        if job.source_type == "publicacion":
            await self._index_publicacion(job, cms, language=job.language)
            return

        # --- content path (unchanged) ---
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
                        "source": d.metadata.get("source", src_url),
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
        ds_language = (job.language or "es").split("-")[0]
        ds_result = await self.db.execute(
            select(DocumentSource).where(
                DocumentSource.source_type == job.source_type,
                DocumentSource.source_id == job.source_id,
                DocumentSource.language == ds_language,
            )
        )
        doc_source = ds_result.scalar_one_or_none()
        active_model = await self._get_active_embedding_model()

        # 5. Skip if unchanged
        if (
            doc_source is not None
            and doc_source.content_hash == content_hash
            and doc_source.status == "indexed"
            and (
                active_model is None or doc_source.embedding_model_id == active_model.id
            )
        ):
            logger.info("Skipping unchanged content %s", job.source_id)
            job.document_source_id = doc_source.id
            return

        # 6. Delete old chunks if re-indexing
        if doc_source is not None:
            await self._delete_chunks(doc_source)

        # 7. Split — preserves per-doc metadata (including source URL) per chunk
        source_url = f"{self.settings.CMS_URL.rstrip('/')}/api/{job.source_type}/{job.source_id}"
        texts = self._splitter.split_documents(all_docs)
        if not texts:
            raise ValueError(f"Text splitting produced no chunks for {job.source_id}")
        logger.debug("Split content %s into %d chunk(s)", job.source_id, len(texts))

        # 8. Embed and store — returns list of assigned IDs (strings)
        embedding_ids = await self.vector_store.aadd_documents(texts)
        logger.info(
            "Embedded and stored %d chunk(s) for content %s",
            len(texts),
            job.source_id,
        )

        # 9. Upsert DocumentSource first so doc_source.id is available for chunks
        if doc_source is None:
            doc_source = DocumentSource(
                source_type=job.source_type,
                source_id=job.source_id,
                source_url=source_url,
                title=title,
                language=ds_language,
                embedding_model_id=active_model.id if active_model else None,
                metadata_={**cms_metadata, "language": ds_language},
            )
            self.db.add(doc_source)
            await self.db.flush()  # populate doc_source.id

        doc_source.title = title
        doc_source.content_hash = content_hash
        doc_source.char_count = len(combined_text)
        doc_source.chunk_count = len(texts)
        doc_source.status = "indexed"
        doc_source.last_indexed_at = datetime.now(timezone.utc)
        doc_source.metadata_ = {**cms_metadata, "language": ds_language}
        if active_model:
            doc_source.embedding_model_id = active_model.id

        job.document_source_id = doc_source.id

        # 10. Write document_chunks shadow rows with the correct document_source_id
        chunk_text_list = [d.page_content for d in texts]
        await self._insert_document_chunks(
            source_id=doc_source.id,
            chunks_data=list(zip(embedding_ids, chunk_text_list)),
            language=ds_language,
        )

        await self.db.flush()

        # Commit indexing data before CMS PUT so the cooldown check works
        await self.db.commit()

        # 11. Post-index: generate summary, update CMS, propagate to metadata
        try:
            summary = await generate_summary(text=combined_text, title=title)

            await self._update_cms_post_index(
                job.source_id, summary, locale=job.language
            )

            # Propagate summary to DocumentSource metadata
            doc_source.metadata_ = {**(doc_source.metadata_ or {}), "summary": summary}

            await self.db.flush()
            logger.info("Post-index tasks completed for %s", job.source_id)
        except Exception as exc:
            logger.warning(
                "Post-index tasks failed for %s (indexing still succeeded): %s",
                job.source_id,
                exc,
            )

    async def _index_publicacion(
        self, job: IndexingQueue, cms: dict, language: str = "es"
    ) -> None:
        """
        Per-content indexing loop for a publicacion job.

        Each related content gets its own DocumentSource row with its own
        content hash, chunks, and char/chunk counts. The publicacion itself
        gets an aggregated DocumentSource row (no chunks linked to it).
        """
        pub_metadata = cms["metadata"]
        active_model = await self._get_active_embedding_model()
        # DocumentSource stores language-only (e.g. "es"), not the full locale ("es-MX")
        ds_language = (language or "es").split("-")[0]

        logger.info(
            "Indexing publicacion %s [%s] — %d content(s)",
            job.source_id,
            pub_metadata["titulo"],
            len(cms["contents"]),
        )

        total_chunk_count = 0
        total_char_count = 0
        all_combined_texts: list[str] = []

        for content_entry in cms["contents"]:
            cid: str = content_entry["content_id"]
            c_sources: list[str] = content_entry["sources"]
            c_metadata: dict = content_entry["metadata"]
            c_title: str = c_metadata["titulo"]

            if not c_sources:
                logger.warning("No sources for content %s, skipping", cid)
                continue

            # Load all sources for this content in parallel
            load_results = await asyncio.gather(
                *[_load_source(url, self.settings) for url in c_sources],
                return_exceptions=True,
            )
            all_docs: list[Document] = []
            for src_url, result in zip(c_sources, load_results):
                if isinstance(result, Exception):
                    logger.warning("Failed to load source %s", src_url, exc_info=result)
                    continue
                elif not result:
                    logger.warning("Source %s returned no content", src_url)
                    continue
                for d in result:
                    d.metadata.update(
                        {
                            "source": d.metadata.get("source", src_url),
                            "documentId": c_metadata["documentId"],
                            "source_type": "content",
                            "title": c_title,
                            "autores": c_metadata["autores"],
                            "etiquetas": c_metadata["etiquetas"],
                            "fecha": c_metadata["fecha"],
                        }
                    )
                all_docs.extend(result)

            if not all_docs:
                logger.warning("All sources failed for content %s, skipping", cid)
                continue

            # Hash check — sort pages so hash is stable regardless of sources order
            combined_text = "\n\n".join(
                sorted(d.page_content for d in all_docs if d.page_content.strip())
            )
            content_hash = hashlib.sha256(combined_text.encode()).hexdigest()

            # Fetch or create DocumentSource for this content
            ds_result = await self.db.execute(
                select(DocumentSource).where(
                    DocumentSource.source_type == "content",
                    DocumentSource.source_id == cid,
                    DocumentSource.language == ds_language,
                )
            )
            doc_source = ds_result.scalar_one_or_none()

            # Skip if unchanged
            if (
                doc_source is not None
                and doc_source.content_hash == content_hash
                and doc_source.status == "indexed"
                and (
                    active_model is None
                    or doc_source.embedding_model_id == active_model.id
                )
            ):
                logger.info("Skipping unchanged content %s", cid)
                total_chunk_count += doc_source.chunk_count or 0
                total_char_count += doc_source.char_count or 0
                all_combined_texts.append(combined_text)
                continue

            # Delete old chunks for this content before re-indexing
            if doc_source is not None:
                await self._delete_chunks(doc_source)

            # Split
            texts = self._splitter.split_documents(all_docs)
            if not texts:
                logger.warning(
                    "Text splitting produced no chunks for content %s", cid
                )
                continue

            # Embed and store
            embedding_ids = await self.vector_store.aadd_documents(texts)

            # Upsert content DocumentSource
            chunk_count = len(texts)
            char_count = sum(len(t.page_content) for t in texts)
            c_source_url = (
                f"{self.settings.CMS_URL.rstrip('/')}/api/contents/{cid}"
            )

            if doc_source is None:
                doc_source = DocumentSource(
                    source_type="content",
                    source_id=cid,
                    source_url=c_source_url,
                    title=c_title,
                    language=ds_language,
                    embedding_model_id=active_model.id if active_model else None,
                    metadata_={**c_metadata, "language": ds_language},
                )
                self.db.add(doc_source)
                await self.db.flush()  # populate doc_source.id

            doc_source.title = c_title
            doc_source.content_hash = content_hash
            doc_source.char_count = char_count
            doc_source.chunk_count = chunk_count
            doc_source.status = "indexed"
            doc_source.last_indexed_at = datetime.now(timezone.utc)
            doc_source.metadata_ = {**c_metadata, "language": ds_language}
            if active_model:
                doc_source.embedding_model_id = active_model.id

            await self.db.flush()

            # Insert DocumentChunks linked to this content's DocumentSource
            chunk_text_list = [t.page_content for t in texts]
            await self._insert_document_chunks(
                source_id=doc_source.id,
                chunks_data=list(zip(embedding_ids, chunk_text_list)),
                language=ds_language,
            )

            total_chunk_count += chunk_count
            total_char_count += char_count
            all_combined_texts.append(combined_text)
            logger.info("Indexed content %s: %d chunks", cid, chunk_count)

        # Upsert publicacion DocumentSource (aggregated view — no chunks linked)
        pub_ds_result = await self.db.execute(
            select(DocumentSource).where(
                DocumentSource.source_type == "publicacion",
                DocumentSource.source_id == job.source_id,
                DocumentSource.language == ds_language,
            )
        )
        pub_ds = pub_ds_result.scalar_one_or_none()
        pub_source_url = f"{self.settings.CMS_URL.rstrip('/')}/api/publicaciones/{job.source_id}"

        if pub_ds is None:
            pub_ds = DocumentSource(
                source_type="publicacion",
                source_id=job.source_id,
                source_url=pub_source_url,
                title=pub_metadata["titulo"],
                language=ds_language,
                embedding_model_id=active_model.id if active_model else None,
                metadata_={**pub_metadata, "language": ds_language},
            )
            self.db.add(pub_ds)
            await self.db.flush()

        pub_ds.title = pub_metadata["titulo"]
        pub_ds.chunk_count = total_chunk_count
        pub_ds.char_count = total_char_count
        pub_ds.content_hash = None  # not used for publicacion
        pub_ds.status = "indexed"
        pub_ds.last_indexed_at = datetime.now(timezone.utc)
        pub_ds.metadata_ = {**pub_metadata, "language": ds_language}
        if active_model:
            pub_ds.embedding_model_id = active_model.id

        job.document_source_id = pub_ds.id
        await self.db.flush()

        # Commit indexing data before CMS PUT so the cooldown check works
        await self.db.commit()

        # Post-index: generate summary, update CMS contents
        try:
            all_text = "\n\n".join(all_combined_texts)
            summary = await generate_summary(
                text=all_text, title=pub_metadata["titulo"]
            )

            await self._update_cms_post_index(
                job.source_id,
                summary,
                locale=language,
                content_ids=[c["content_id"] for c in cms["contents"]],
            )

            pub_ds.metadata_ = {**(pub_ds.metadata_ or {}), "summary": summary}
            await self.db.flush()
            logger.info("Post-index tasks completed for publicacion %s", job.source_id)
        except Exception as exc:
            logger.warning(
                "Post-index tasks failed for publicacion %s (indexing still succeeded): %s",
                job.source_id,
                exc,
            )

    async def _handle_delete(self, job: IndexingQueue) -> None:
        """Remove all embeddings and source metadata for a document."""
        ds_result = await self.db.execute(
            select(DocumentSource).where(
                DocumentSource.source_type == job.source_type,
                DocumentSource.source_id == job.source_id,
                DocumentSource.language == (job.language or "es").split("-")[0],
            )
        )
        doc_source = ds_result.scalar_one_or_none()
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
        doc_source.status = "archived"
        doc_source.chunk_count = 0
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
        content_ids: Optional[list[str]] = None,
    ) -> None:
        """
        Mark CMS content(s) as indexed and store the generated summary.

        For a content source, updates the entry itself.
        For a publicacion source, updates each related content via content_ids.
        The locale is appended as a query parameter so CMS updates the correct
        localised version of the entry.
        """
        ids_to_update = content_ids if content_ids else [source_id]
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
            for cid in ids_to_update:
                url = f"{base}/api/contents/{cid}?locale={locale}"
                r = await client.put(url, headers=headers, json=payload)
                r.raise_for_status()
                logger.info(
                    "CMS content %s [%s] marked as indexed with summary",
                    cid,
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

        After a batch of index jobs drains the queue, areindex() is called to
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
                            logger.exception("areindex() failed — continuing")
                        reindex_needed = False
                    await asyncio.sleep(poll_interval)

            except asyncio.CancelledError:
                logger.info("Indexing worker stopping")
                break
            except Exception:
                logger.exception("Unexpected error in worker loop — continuing")
                await asyncio.sleep(poll_interval)
