import logging
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_api.dependencies import (
    check_m2m_rate_limit,
    get_async_db,
    get_indexing_service,
    require_api_key,
    require_cms_signature,
)
from rag_api.models.db import IndexingJobStatus, IndexingOperation, IndexingQueue
from rag_api.models.indexing import (
    EnqueueRequest,
    IndexingQueueItem,
    CmsWebhookPayload,
)
from rag_api.services.indexing import IndexingService

router = APIRouter()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _operation_from_event(event: str, available: bool = True) -> Optional[str]:
    """Map a CMS event name and the entry's availability to an operation.

    ``entry.update`` carrying ``available: false`` deactivates ``content`` entry.
    Availability therefore has to be part of the mapping, not just the event name.

    ``entry.delete`` ignores availability: the entry is gone from the CMS, so the
    embeddings are deleted as well.
    """
    if event == "entry.delete":
        return IndexingOperation.DELETE
    if not available and event in ("entry.create", "entry.update", "entry.publish"):
        return IndexingOperation.DISABLE
    mapping = {
        "entry.create": IndexingOperation.INDEX,
        "entry.update": IndexingOperation.REINDEX,
        "entry.publish": IndexingOperation.REINDEX,
        "entry.unpublish": IndexingOperation.DELETE,
    }
    return mapping.get(event)


def _entry_is_available(entry: dict) -> bool:
    """Read the CMS availability flag from a webhook entry payload.

    Only an explicit ``False`` hides content.
    """
    return entry.get("available", True) is not False


# ---------------------------------------------------------------------------
# M2M authenticated endpoints (X-API-Key)
# ---------------------------------------------------------------------------


@router.post(
    "/webhook",
    status_code=status.HTTP_202_ACCEPTED,
    summary="CMS webhook — enqueues an indexing job",
    dependencies=[
        Depends(check_m2m_rate_limit),
        Depends(require_cms_signature),
    ],
)
async def cms_webhook(
    payload: CmsWebhookPayload,
    svc: IndexingService = Depends(get_indexing_service),
    _: None = Depends(require_api_key),
):
    """
    Receives CMS lifecycle webhook events and enqueues the appropriate
    indexing operation. Responds immediately with 202 — processing is async.

    Supported events:
    - entry.create / entry.update / entry.publish → index / reindex
    - entry.unpublish / entry.delete              → delete
    - any of the above carrying ``available: false`` (except entry.delete)
      → disable, which hides the document without dropping its embeddings
    """

    entry = payload.entry or {}

    operation = _operation_from_event(payload.event, _entry_is_available(entry))
    if operation is None:
        logger.debug("Webhook event '%s' not handled — skipping", payload.event)
        return {"queued": False, "reason": f"event '{payload.event}' not handled"}

    source_id = str(entry.get("documentId") or entry.get("id") or "")
    if not source_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Webhook payload missing entry.id",
        )

    # Derive source_type from model name or uid
    # uid = "api::content.content" → "conceptos"
    source_type = payload.model or ""
    if not source_type and payload.uid:
        source_type = payload.uid.split("::")[-1].split(".")[0]
    if not source_type:
        source_type = "document"

    # Only index supported content types ()
    _SUPPORTED_CMS_MODELS_INDEXABLE = {"content"}
    if source_type not in _SUPPORTED_CMS_MODELS_INDEXABLE:
        logger.debug("Webhook source_type '%s' not supported — skipping", source_type)
        return {
            "queued": False,
            "reason": f"content type '{source_type}' not supported",
        }

    locale = entry.get("locale")

    job = await svc.enqueue_document(
        source_type=source_type,
        source_id=source_id,
        language=locale,
        operation=operation,
    )
    if job is None:
        return {"queued": False, "reason": "recently indexed, cooldown active"}
    logger.info(
        "Webhook enqueued %s job for %s/%s [job_id=%s]",
        operation,
        source_type,
        source_id,
        job.id,
    )
    return {"queued": True, "job_id": str(job.id), "operation": operation}


@router.post(
    "/enqueue",
    response_model=IndexingQueueItem,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Manually enqueue a document for indexing",
    dependencies=[Depends(check_m2m_rate_limit)],
)
async def enqueue_document(
    body: EnqueueRequest,
    svc: IndexingService = Depends(get_indexing_service),
    _: None = Depends(require_api_key),
):
    """Manually trigger indexing for a document without a CMS webhook."""
    job = await svc.enqueue_document(
        source_type=body.source_type,
        source_id=body.source_id,
        language=body.language,
        operation=body.operation,
        priority=body.priority,
        skip_cooldown=True,
    )
    if job is None:
        # skip_cooldown rules out the cooldown path, so the only way to get here
        # is a `disable` for a document that is not indexed and available.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Nothing to {body.operation} for {body.source_type}/{body.source_id}"
            ),
        )
    logger.info(
        "Manual enqueue: %s job for %s/%s [job_id=%s]",
        body.operation,
        body.source_type,
        body.source_id,
        job.id,
    )
    return job


@router.get(
    "/queue",
    response_model=list[IndexingQueueItem],
    status_code=status.HTTP_200_OK,
    summary="List indexing queue items",
    dependencies=[Depends(check_m2m_rate_limit)],
)
async def list_queue(
    status_filter: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db: AsyncSession = Depends(get_async_db),
    _: None = Depends(require_api_key),
):
    """
    Returns queue items ordered by created_at descending.
    Optionally filter by status (pending|processing|completed|failed|cancelled).
    """
    q = select(IndexingQueue).order_by(IndexingQueue.created_at.desc())
    if status_filter:
        q = q.where(IndexingQueue.status == status_filter)
    q = q.limit(limit).offset(offset)
    result = await db.execute(q)
    return list(result.scalars().all())


@router.post(
    "/queue/{job_id}/retry",
    response_model=IndexingQueueItem,
    status_code=status.HTTP_200_OK,
    summary="Reset a failed job back to pending",
    dependencies=[Depends(check_m2m_rate_limit)],
)
async def retry_job(
    job_id: UUID,
    db: AsyncSession = Depends(get_async_db),
    _: None = Depends(require_api_key),
):
    """Reset a failed or cancelled job so it will be picked up by the worker."""
    job = await db.get(IndexingQueue, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job.status not in (IndexingJobStatus.FAILED, IndexingJobStatus.CANCELLED):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job is '{job.status}' — only failed or cancelled jobs can be retried",
        )

    old_status = job.status
    job.status = IndexingJobStatus.PENDING
    job.attempts = 0
    job.error_message = None
    job.scheduled_at = datetime.now(timezone.utc)
    logger.info("Job %s reset to pending for retry (was '%s')", job_id, old_status)
    await db.commit()
    await db.refresh(job)
    return job
