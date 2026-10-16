import logging
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_api.dependencies import check_m2m_rate_limit, get_async_db, require_api_key
from rag_api.models.db import IndexingJobStatus, IndexingQueue
from rag_api.models.indexing import IndexingQueueItem

router = APIRouter()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# M2M authenticated endpoints (X-API-Key)
# ---------------------------------------------------------------------------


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
