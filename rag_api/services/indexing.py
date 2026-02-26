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
        enable_ocr: When True, activates the Tesseract OCR pipeline so that
                    image files and scanned pages inside PDFs/DOCX are
                    converted to text before chunking.
    """
    loop = asyncio.get_running_loop()

    def _load():
        from docling.document_converter import DocumentConverter

        if enable_ocr:
            from docling.datamodel.pipeline_options import (
                PipelineOptions,
                TesseractOcrOptions,
            )

            pipeline_options = PipelineOptions()
            pipeline_options.do_ocr = True
            pipeline_options.ocr_options = TesseractOcrOptions(lang=["spa", "eng"])
            converter = DocumentConverter(pipeline_options=pipeline_options)
        else:
            converter = DocumentConverter()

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

        docs: list[Document] = []
        for p in Path(tmp).rglob("*"):
            if (
                p.is_file()
                and p != archive_path
                and p.suffix.lower() in _SUPPORTED_EXTENSIONS
            ):
                try:
                    loaded = await _load_with_docling(
                        str(p), enable_ocr=p.suffix.lower() in _IMAGE_EXTENSIONS
                    )
                    for d in loaded:
                        d.metadata["source"] = url  # attribute to archive URL
                    docs.extend(loaded)
                except Exception as e:
                    logger.warning("Could not load %s from archive: %s", p.name, e)
        return docs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# CMS content fetching
# ---------------------------------------------------------------------------


async def fetch_cms_content(entry_id: str, settings: Settings) -> dict:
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
        try:
            text = await _fetch_youtube_transcript(url)
            return [Document(page_content=text, metadata={"source": url})]
        except Exception as exc:
            raise RuntimeError(f"YouTube transcript failed for {url}: {exc}") from exc

    ext = Path(url.split("?")[0]).suffix.lower()
    if ext in _COMPRESSED_EXTENSIONS:
        return await _load_compressed(url, settings.CMS_API_TOKEN)

    # File hosted on CMS — must be downloaded with auth before passing to Docling
    if url.startswith(settings.CMS_URL.rstrip("/")):
        try:
            return await _load_cms_file(url, settings)
        except Exception as exc:
            raise RuntimeError(
                f"DoclingLoader failed for CMS file {url}: {exc}"
            ) from exc

    # External URL (public website, public PDF, etc.) — pass directly to Docling
    try:
        return await _load_with_docling(url, enable_ocr=ext in _IMAGE_EXTENSIONS)
    except Exception as exc:
        raise RuntimeError(f"DoclingLoader failed for {url}: {exc}") from exc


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
        operation: str = "index",
        priority: int = 0,
        skip_cooldown: bool = False,
    ) -> Optional[IndexingQueue]:
        """
        Create a new IndexingQueue job. Returns None (without creating a job) when:
        - a pending job for the same source already exists, or
        - the source was indexed within the cooldown window (unless skip_cooldown=True).

        skip_cooldown should be True for deliberate manual enqueues so the cooldown
        does not block them; leave False (default) for webhook-triggered enqueues to
        prevent the post-index CMS write-back from looping.
        """
        # Avoid duplicate pending jobs for the same source
        existing = await self.db.execute(
            select(IndexingQueue).where(
                IndexingQueue.source_type == source_type,
                IndexingQueue.source_id == source_id,
                IndexingQueue.status == "pending",
            )
        )
        existing_job = existing.scalar_one_or_none()
        if existing_job:
            logger.debug("Skipping duplicate enqueue for %s/%s", source_type, source_id)
            return existing_job

        # Fetch the existing DocumentSource (needed for cooldown check and job linkage)
        ds_result = await self.db.execute(
            select(DocumentSource).where(
                DocumentSource.source_type == source_type,
                DocumentSource.source_id == source_id,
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
            age = (datetime.now(timezone.utc) - doc_source.last_indexed_at).total_seconds()
            cooldown = self.settings.INDEXING_POST_INDEX_COOLDOWN_SECONDS
            if age < cooldown:
                logger.debug(
                    "Skipping enqueue for %s/%s — indexed %.0fs ago (cooldown=%ds)",
                    source_type,
                    source_id,
                    age,
                    cooldown,
                )
                return None

        job = IndexingQueue(
            document_source_id=doc_source.id if doc_source else None,
            source_type=source_type,
            source_id=source_id,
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
        Index or re-index a content:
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
            cms = await fetch_cms_content(job.source_id, self.settings)
        except Exception as exc:
            raise RuntimeError(
                f"Could not fetch CMS entry {job.source_id}: {exc}"
            ) from exc

        sources: list[str] = cms["sources"]
        cms_metadata: dict = cms["metadata"]
        title: str = cms_metadata["titulo"]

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
                logger.warning("Failed to load source %s: %s", src_url, result)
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

        # 3. Aggregate text for change detection — sort pages so hash is stable
        #    regardless of the order CMS returns sources
        sorted_pages = sorted(
            d.page_content for d in all_docs if d.page_content.strip()
        )
        combined_text = "\n\n".join(sorted_pages)
        content_hash = hashlib.sha256(combined_text.encode()).hexdigest()

        # 4. Fetch or create DocumentSource
        ds_result = await self.db.execute(
            select(DocumentSource).where(
                DocumentSource.source_type == job.source_type,
                DocumentSource.source_id == job.source_id,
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

        # 8. Embed and store — returns list of assigned IDs (strings)
        embedding_ids = await self.vector_store.aadd_documents(texts)

        # 9. Upsert DocumentSource first so doc_source.id is available for chunks
        language = (doc_source.language if doc_source else "es") or "es"
        if doc_source is None:
            doc_source = DocumentSource(
                source_type=job.source_type,
                source_id=job.source_id,
                source_url=source_url,
                title=title,
                language=language,
                embedding_model_id=active_model.id if active_model else None,
                metadata_=cms_metadata,
            )
            self.db.add(doc_source)
            await self.db.flush()  # populate doc_source.id

        doc_source.title = title
        doc_source.content_hash = content_hash
        doc_source.char_count = len(combined_text)
        doc_source.chunk_count = len(texts)
        doc_source.status = "indexed"
        doc_source.last_indexed_at = datetime.now(timezone.utc)
        doc_source.metadata_ = cms_metadata
        if active_model:
            doc_source.embedding_model_id = active_model.id

        job.document_source_id = doc_source.id

        # 10. Write document_chunks shadow rows with the correct document_source_id
        chunk_text_list = [d.page_content for d in texts]
        await self._insert_document_chunks(
            source_id=doc_source.id,
            chunks_data=list(zip(embedding_ids, chunk_text_list)),
            language=language,
        )

        await self.db.flush()

        # 11. Post-index: generate summary, update CMS, propagate to metadata
        try:
            summary = await self._generate_summary(title, combined_text)

            await self._update_cms_post_index(job.source_id, summary)

            # Propagate summary to DocumentSource metadata
            doc_source.metadata_ = {**(doc_source.metadata_ or {}), "summary": summary}

            # TODO: Need to migrate to new langchain_postgres version that uses a single table for all collections
            # Propagate summary to documents.langchain_metadata for all chunks (DISABLED FOR NOW)
            # if embedding_ids:
            #     await self.db.execute(
            #         text(
            #             "UPDATE documents "
            #             "SET langchain_metadata = langchain_metadata || :patch::jsonb "
            #             "WHERE langchain_id::text = ANY(:ids)"
            #         ).bindparams(
            #             bindparam("ids", type_=ARRAY(String)),
            #             bindparam("patch"),
            #         ),
            #         {"patch": json.dumps({"summary": summary}), "ids": embedding_ids},
            #     )

            await self.db.flush()
            logger.info("Post-index tasks completed for %s", job.source_id)
        except Exception as exc:
            logger.warning(
                "Post-index tasks failed for %s (indexing still succeeded): %s",
                job.source_id,
                exc,
            )

    async def _handle_delete(self, job: IndexingQueue) -> None:
        """Remove all embeddings and source metadata for a document."""
        ds_result = await self.db.execute(
            select(DocumentSource).where(
                DocumentSource.source_type == job.source_type,
                DocumentSource.source_id == job.source_id,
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

        await self._delete_chunks(doc_source)
        doc_source.status = "archived"
        doc_source.chunk_count = 0
        await self.db.flush()

    async def _delete_chunks(self, doc_source: DocumentSource) -> None:
        """Remove existing embeddings from PGVector + DocumentChunk shadow rows."""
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

    async def _generate_summary(self, title: str, text_: str) -> str:
        """Generate a brief Spanish summary of the indexed content."""
        from langchain_core.messages import HumanMessage, SystemMessage

        from rag_api.services.ai import chat_model

        messages = [
            SystemMessage(
                content="You are an assistant that generates brief summaries in the content original language."
            ),
            HumanMessage(
                content=(
                    f"Generate a brief summary (max 500 words) from the following content "
                    f'titled "{title}":\n\n{text_}'
                )
            ),
        ]
        response = await chat_model.ainvoke(messages)
        return response.content.strip()

    async def _update_cms_post_index(self, source_id: str, summary: str) -> None:
        """Mark the CMS content as indexed and store the generated summary."""
        url = f"{self.settings.CMS_URL.rstrip('/')}/api/contents/{source_id}"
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
            r = await client.put(url, headers=headers, json=payload)
            r.raise_for_status()
        logger.info("CMS entry %s marked as indexed with summary", source_id)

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
