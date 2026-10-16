"""Unit tests for the indexing queue endpoints: listing and retrying jobs."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Webhook helper
# ---------------------------------------------------------------------------


def _make_svc(job=MagicMock()):
    svc = AsyncMock()
    svc.enqueue_document = AsyncMock(return_value=job)
    return svc


def _make_payload(
    event="entry.publish",
    model="content",
    entry=None,
    uid=None,
):
    from rag_api.models.indexing import CmsWebhookPayload

    if entry is None:
        entry = {"document_id": "doc-001", "locale": "es"}
    return CmsWebhookPayload(event=event, model=model, entry=entry, uid=uid)


# ---------------------------------------------------------------------------
# Helpers for enqueue / list_queue / retry_job tests
# ---------------------------------------------------------------------------


def _make_queue_item(**overrides):
    """Build a mock IndexingQueue ORM instance with sensible defaults."""
    from rag_api.models.db import IndexingQueue

    defaults = dict(
        id=uuid4(),
        document_source_id=None,
        source_type="content",
        source_id="doc-001",
        language="es",
        operation="index",
        status="pending",
        attempts=0,
        max_attempts=3,
        error_message=None,
        scheduled_at=datetime.now(timezone.utc),
        started_at=None,
        completed_at=None,
        created_at=datetime.now(timezone.utc),
    )
    defaults.update(overrides)
    job = MagicMock(spec=IndexingQueue)
    for k, v in defaults.items():
        setattr(job, k, v)
    return job


# ---------------------------------------------------------------------------
# TestListQueue
# ---------------------------------------------------------------------------


class TestListQueue:
    """Unit tests for the list_queue router function."""

    async def test_list_queue_returns_all_items(self):
        from rag_api.routers.indexing import list_queue

        jobs = [_make_queue_item() for _ in range(3)]
        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = jobs
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await list_queue(db=mock_db, _=None)
        assert len(result) == 3

    async def test_list_queue_with_status_filter(self):
        from rag_api.routers.indexing import list_queue

        jobs = [_make_queue_item(status="pending")]
        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = jobs
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await list_queue(status_filter="pending", db=mock_db, _=None)
        assert len(result) == 1
        # Verify execute was called (the WHERE clause is embedded in the query)
        mock_db.execute.assert_called_once()

    async def test_list_queue_with_pagination(self):
        from rag_api.routers.indexing import list_queue

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [_make_queue_item()]
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await list_queue(limit=2, offset=1, db=mock_db, _=None)
        assert len(result) == 1
        mock_db.execute.assert_called_once()

    async def test_list_queue_empty_returns_empty_list(self):
        from rag_api.routers.indexing import list_queue

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await list_queue(db=mock_db, _=None)
        assert result == []


# ---------------------------------------------------------------------------
# TestRetryJob
# ---------------------------------------------------------------------------


class TestRetryJob:
    """Unit tests for the retry_job router function."""

    async def test_retry_failed_job_resets_to_pending(self):
        from rag_api.routers.indexing import retry_job

        job = _make_queue_item(status="failed", attempts=3, error_message="boom")
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=job)

        result = await retry_job(job_id=job.id, db=mock_db, _=None)
        assert job.status == "pending"
        assert job.attempts == 0
        assert job.error_message is None
        mock_db.commit.assert_called_once()

    async def test_retry_cancelled_job_accepted(self):
        from rag_api.routers.indexing import retry_job

        job = _make_queue_item(status="cancelled")
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=job)

        await retry_job(job_id=job.id, db=mock_db, _=None)
        assert job.status == "pending"
        assert job.attempts == 0

    async def test_retry_nonexistent_returns_404(self):
        from rag_api.routers.indexing import retry_job

        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=None)

        with pytest.raises(HTTPException) as exc_info:
            await retry_job(job_id=uuid4(), db=mock_db, _=None)
        assert exc_info.value.status_code == 404

    async def test_retry_pending_returns_409(self):
        from rag_api.routers.indexing import retry_job

        job = _make_queue_item(status="pending")
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=job)

        with pytest.raises(HTTPException) as exc_info:
            await retry_job(job_id=job.id, db=mock_db, _=None)
        assert exc_info.value.status_code == 409

    async def test_retry_processing_returns_409(self):
        from rag_api.routers.indexing import retry_job

        job = _make_queue_item(status="processing")
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=job)

        with pytest.raises(HTTPException) as exc_info:
            await retry_job(job_id=job.id, db=mock_db, _=None)
        assert exc_info.value.status_code == 409
