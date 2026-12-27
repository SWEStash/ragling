"""Content API: submit, describe, hide and remove what the assistant can answer from."""

from datetime import date
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from rag_api.dependencies import (
    KeyBeforeBodyRoute,
    check_m2m_rate_limit,
    get_document_service,
    get_vector_store,
    require_content_access,
)
from rag_api.models.db import DocumentSource, DocumentSourceStatus
from rag_api.models.documents import (
    ChunkOut,
    DocumentAccepted,
    DocumentMetadata,
    DocumentOut,
    DocumentPatch,
    HttpUrlStr,
)
from rag_api.services.documents import (
    DocumentService,
    EmptyDocument,
    UnsupportedFile,
    to_out,
)
from rag_api.services.storage import UploadTooLarge

router = APIRouter(
    route_class=KeyBeforeBodyRoute,
    dependencies=[Depends(require_content_access), Depends(check_m2m_rate_limit)],
)

MAX_FILES = 20
MAX_URLS = 20


async def get_document(
    document_id: UUID, svc: DocumentService = Depends(get_document_service)
) -> DocumentSource:
    doc = await svc.get(document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return doc


@router.post("", response_model=DocumentAccepted, status_code=status.HTTP_202_ACCEPTED)
async def submit_document(
    files: Annotated[list[UploadFile], File(max_length=MAX_FILES)] = [],
    urls: Annotated[list[HttpUrlStr], Form(max_length=MAX_URLS)] = [],
    text: Annotated[str | None, Form(description="Plain text or Markdown.")] = None,
    external_id: Annotated[
        str | None,
        Form(min_length=1, max_length=255, description="Your own id for the document."),
    ] = None,
    title: Annotated[str | None, Form()] = None,
    description: Annotated[str | None, Form()] = None,
    authors: Annotated[list[str], Form()] = [],
    tags: Annotated[list[str], Form()] = [],
    published_at: Annotated[date | None, Form(description="As YYYY-MM-DD.")] = None,
    language: Annotated[
        str | None, Form(description="ISO 639-1 code. Detected when omitted.")
    ] = None,
    public_url: Annotated[
        str | None, Form(description="Where readers can open it. Answers link to it.")
    ] = None,
    available: Annotated[
        bool, Form(description="False indexes it but keeps it out of answers.")
    ] = True,
    svc: DocumentService = Depends(get_document_service),
):
    """Submit content for indexing: files, URLs and text, in any combination.

    Everything else is optional. Submitting an `external_id` again replaces that
    document, metadata included. Indexing runs in the background.
    """
    try:
        metadata = DocumentMetadata(
            title=title,
            description=description,
            authors=authors,
            tags=tags,
            published_at=published_at,
            language=language,
            public_url=public_url,
        )
    except ValidationError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            exc.errors(include_url=False, include_context=False, include_input=False),
        )
    try:
        doc, job = await svc.upsert(
            metadata=metadata,
            external_id=external_id,
            files=files,
            urls=urls,
            text=text,
            available=available,
        )
    except EmptyDocument as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc))
    except UnsupportedFile as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc))
    except UploadTooLarge as exc:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(exc))
    except IntegrityError:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "This external_id was submitted twice at the same time. Try again.",
        )
    return DocumentAccepted(document=to_out(doc), job_id=job.id)


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    external_id: str | None = None,
    document_status: Annotated[
        DocumentSourceStatus | None, Query(alias="status")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    svc: DocumentService = Depends(get_document_service),
):
    """All documents, latest first, hidden ones included."""
    docs = await svc.list_documents(
        external_id=external_id, status=document_status, limit=limit, offset=offset
    )
    return [to_out(doc) for doc in docs]


@router.get("/{document_id}", response_model=DocumentOut)
async def read_document(doc: DocumentSource = Depends(get_document)):
    """The state, details and summary of a document."""
    return to_out(doc)


@router.patch("/{document_id}", response_model=DocumentAccepted)
async def update_document(
    changes: DocumentPatch,
    doc: DocumentSource = Depends(get_document),
    svc: DocumentService = Depends(get_document_service),
):
    """Change metadata or availability. Hiding and showing are free and immediate."""
    doc, job = await svc.patch(doc, changes)
    return DocumentAccepted(document=to_out(doc), job_id=job.id if job else None)


@router.delete("/{document_id}", status_code=status.HTTP_202_ACCEPTED)
async def delete_document(
    doc: DocumentSource = Depends(get_document),
    svc: DocumentService = Depends(get_document_service),
):
    """Remove a document. It leaves the answers now and storage shortly after."""
    job = await svc.delete(doc)
    return {"job_id": str(job.id)}


@router.get("/{document_id}/chunks", response_model=list[ChunkOut])
async def read_document_chunks(
    doc: DocumentSource = Depends(get_document),
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    svc: DocumentService = Depends(get_document_service),
    vector_store=Depends(get_vector_store),
):
    """Inspect exactly what was embedded for a document, in reading order."""
    ids = await svc.chunk_ids(doc, limit=limit, offset=offset)
    if not ids:
        return []
    by_id = {str(c.id): c for c in await vector_store.aget_by_ids(ids)}
    return [
        ChunkOut(id=i, content=by_id[i].page_content, metadata=by_id[i].metadata)
        for i in ids
        if i in by_id
    ]
