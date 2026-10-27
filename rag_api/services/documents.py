"""Documents submitted through the content API."""

import io
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from rag_api.config import Settings
from rag_api.models.db import (
    DocumentChunk,
    DocumentSource,
    DocumentSourceStatus,
    IndexingOperation,
    IndexingQueue,
)
from rag_api.models.documents import (
    DocumentInput,
    DocumentMetadata,
    DocumentOut,
    DocumentPatch,
)
from rag_api.services.indexing import UPLOAD_EXTENSIONS, IndexingService
from rag_api.services.storage import UploadStore

SOURCE_TYPE = "document"

# Kept in the metadata column; title and language have their own.
_METADATA_FIELDS = ("description", "authors", "tags", "published_at", "public_url")


class UnsupportedFile(ValueError):
    pass


class EmptyDocument(ValueError):
    pass


def to_out(doc: DocumentSource) -> DocumentOut:
    metadata = doc.metadata_ or {}
    return DocumentOut(
        id=doc.id,
        external_id=doc.source_id,
        status=doc.status,
        available=doc.available,
        title=doc.title,
        language=doc.language or metadata.get("content_language"),
        summary=metadata.get("summary") or None,
        failed_inputs=metadata.get("failed_inputs") or [],
        inputs=[DocumentInput(**item) for item in doc.inputs or []],
        chunk_count=doc.chunk_count,
        last_indexed_at=doc.last_indexed_at,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        **{f: metadata[f] for f in _METADATA_FIELDS if metadata.get(f)},
    )


def _default_title(inputs: list[dict]) -> str:
    first = inputs[0]
    if first["kind"] == "file":
        return Path(first["name"]).stem
    if first["kind"] == "url":
        return first["url"]
    return "Untitled"


class DocumentService:
    def __init__(
        self, db: AsyncSession, indexing: IndexingService, settings: Settings
    ) -> None:
        self.db = db
        self.indexing = indexing
        self.settings = settings
        self.store = UploadStore(settings.UPLOAD_DIR)

    async def upsert(
        self,
        *,
        metadata: DocumentMetadata,
        external_id: Optional[str] = None,
        files: list[UploadFile] = (),
        urls: list[str] = (),
        text: Optional[str] = None,
        available: bool = True,
    ) -> tuple[DocumentSource, IndexingQueue]:
        """Create a document, or replace the one with the same external_id."""
        for file in files:
            suffix = Path(file.filename or "").suffix.lower()
            if suffix not in UPLOAD_EXTENSIONS:
                raise UnsupportedFile(
                    f"{file.filename or 'File'}: unsupported type. "
                    f"Accepted: {', '.join(sorted(UPLOAD_EXTENSIONS))}"
                )
        has_text = bool(text and text.strip())
        if not (files or urls or has_text):
            raise EmptyDocument("Send at least one file, URL or text")

        doc = await self._find(external_id) if external_id else None
        if doc is None:
            new_id = uuid4()
            doc = DocumentSource(
                id=new_id,
                source_type=SOURCE_TYPE,
                source_id=external_id or str(new_id),
                pgvector_table_name=self.indexing.vector_store.get_table_name(),
            )
            self.db.add(doc)

        inputs = await run_in_threadpool(self._store_inputs, doc.id, files, urls, text)
        try:
            doc.inputs = inputs
            doc.title = metadata.title or _default_title(inputs)
            doc.language = metadata.language
            doc.available = available
            doc.metadata_ = metadata.model_dump(
                mode="json", include=set(_METADATA_FIELDS)
            )
            if doc.status != DocumentSourceStatus.INDEXED:
                doc.status = DocumentSourceStatus.PENDING
            await self.db.flush()
            job = await self.indexing.enqueue_document(doc)
        except BaseException:
            for item in inputs:
                if "path" in item:
                    self.store.resolve(item["path"]).unlink(missing_ok=True)
            raise
        self.store.prune(doc.id, keep=[i["path"] for i in inputs if "path" in i])
        await self.db.refresh(doc)
        return doc, job

    def _store_inputs(self, document_id: UUID, files, urls, text) -> list[dict]:
        remaining = self.settings.INDEXING_MAX_DOWNLOAD_BYTES
        inputs: list[dict] = []
        uploads = [
            (f.file, "file", f.filename, Path(f.filename).suffix.lower()) for f in files
        ]
        if text and text.strip():
            uploads.append((io.BytesIO(text.encode()), "text", "text.md", ".md"))
        try:
            for stream, kind, name, suffix in uploads:
                path, size = self.store.save(document_id, stream, suffix, remaining)
                remaining -= size
                inputs.append(
                    {"kind": kind, "name": name[-255:], "path": path, "size": size}
                )
        except BaseException:
            for item in inputs:
                self.store.resolve(item["path"]).unlink(missing_ok=True)
            raise
        inputs.extend({"kind": "url", "url": url} for url in urls)
        return inputs

    async def patch(
        self, doc: DocumentSource, changes: DocumentPatch
    ) -> tuple[DocumentSource, Optional[IndexingQueue]]:
        """Apply the fields present. Only metadata changes need a re-index."""
        fields = changes.model_dump(mode="json", exclude_unset=True)
        if fields.pop("available", None) is not None:
            doc.available = changes.available
        needs_index = bool(set(fields) - {"description"})
        if "title" in fields:
            doc.title = fields.pop("title") or _default_title(doc.inputs)
        if "language" in fields:
            doc.language = fields.pop("language")
        for name in ("authors", "tags"):
            if name in fields:
                fields[name] = fields[name] or []
        doc.metadata_ = {**(doc.metadata_ or {}), **fields}
        if needs_index:
            job = await self.indexing.enqueue_document(doc)
        else:
            job = None
            await self.db.commit()
        await self.db.refresh(doc)
        return doc, job

    async def delete(self, doc: DocumentSource) -> IndexingQueue:
        """Hide the document at once and queue the removal of its content."""
        doc.available = False
        return await self.indexing.enqueue_document(doc, IndexingOperation.DELETE)

    async def get(self, document_id: UUID) -> Optional[DocumentSource]:
        doc = await self.db.get(DocumentSource, document_id)
        if (
            doc is None
            or doc.source_type != SOURCE_TYPE
            or doc.status == DocumentSourceStatus.ARCHIVED
        ):
            return None
        return doc

    async def list_documents(
        self,
        *,
        external_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int,
        offset: int,
    ) -> list[DocumentSource]:
        query = (
            select(DocumentSource)
            .where(DocumentSource.source_type == SOURCE_TYPE)
            .order_by(DocumentSource.created_at.desc(), DocumentSource.id)
        )
        if external_id is not None:
            query = query.where(DocumentSource.source_id == external_id)
        if status is not None:
            query = query.where(DocumentSource.status == status)
        else:
            query = query.where(DocumentSource.status != DocumentSourceStatus.ARCHIVED)
        result = await self.db.execute(query.limit(limit).offset(offset))
        return list(result.scalars().all())

    async def chunk_ids(
        self, doc: DocumentSource, *, limit: int, offset: int
    ) -> list[str]:
        result = await self.db.execute(
            select(DocumentChunk.id)
            .where(DocumentChunk.document_source_id == doc.id)
            .order_by(DocumentChunk.chunk_index)
            .limit(limit)
            .offset(offset)
        )
        return [str(i) for i in result.scalars().all()]

    async def _find(self, external_id: str) -> Optional[DocumentSource]:
        result = await self.db.execute(
            select(DocumentSource)
            .where(
                DocumentSource.source_type == SOURCE_TYPE,
                DocumentSource.source_id == external_id,
            )
            .with_for_update()
        )
        return result.scalar_one_or_none()
