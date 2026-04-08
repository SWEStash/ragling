"""
Integration tests: queue operations (claim, retry, list) against real PostgreSQL.

Tests IndexingService.claim_next_job(), the retry_job router function,
and list_queue behaviour with real IndexingQueue rows.

Prerequisites: PostgreSQL + pgvector running at POSTGRES_TEST_* env vars.

Shared fixtures from tests/integration/conftest.py:
  indexing_db_session, indexing_vector_store, cleanup_queue,
  embedding_model_row, indexing_service
"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from rag_api.models.db import IndexingQueue
from tests.integration.conftest import _IDX_PREFIX

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_queue_row(
    source_id: str,
    status: str = "pending",
    priority: int = 0,
    operation: str = "index",
    scheduled_at: datetime | None = None,
    created_at: datetime | None = None,
    **overrides,
) -> IndexingQueue:
    """Build an IndexingQueue instance (not yet persisted)."""
    now = datetime.now(timezone.utc)
    return IndexingQueue(
        source_type="content",
        source_id=source_id,
        language="es",
        operation=operation,
        status=status,
        priority=priority,
        scheduled_at=scheduled_at or now,
        created_at=created_at or now,
        **overrides,
    )


async def _insert_job(session, job: IndexingQueue) -> IndexingQueue:
    """Add and commit a job, returning the refreshed instance."""
    session.add(job)
    await session.commit()
    await session.refresh(job)
    return job


# ---------------------------------------------------------------------------
# TestClaimNextJob
# ---------------------------------------------------------------------------


class TestClaimNextJob:
    """IndexingService.claim_next_job() against real PostgreSQL."""

    async def test_claim_returns_highest_priority_pending(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        low = _make_queue_row(f"{_IDX_PREFIX}claim-low-001", priority=0)
        mid = _make_queue_row(f"{_IDX_PREFIX}claim-mid-001", priority=5)
        high = _make_queue_row(f"{_IDX_PREFIX}claim-high-001", priority=10)

        for job in [low, mid, high]:
            await _insert_job(indexing_db_session, job)
            cleanup_queue.append(job.id)

        claimed = await indexing_service.claim_next_job()
        assert claimed is not None
        assert claimed.id == high.id
        cleanup_queue.append(claimed.id)  # in case it's a different ref

    async def test_claim_sets_status_processing(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        job = _make_queue_row(f"{_IDX_PREFIX}claim-proc-002")
        await _insert_job(indexing_db_session, job)
        cleanup_queue.append(job.id)

        claimed = await indexing_service.claim_next_job()
        assert claimed is not None
        assert claimed.status == "processing"
        assert claimed.started_at is not None
        assert claimed.attempts == 1

    async def test_claim_empty_queue_returns_none(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        # No pending jobs inserted — claim should return None
        # (other tests may have left rows, but they should be non-pending
        # after claiming; if queue is fully empty, this is trivially true)
        # Insert a completed job to ensure non-pending rows are skipped
        completed = _make_queue_row(f"{_IDX_PREFIX}claim-done-003", status="completed")
        await _insert_job(indexing_db_session, completed)
        cleanup_queue.append(completed.id)

        claimed = await indexing_service.claim_next_job()
        # If another pending row exists from a different test, claim may succeed.
        # To be deterministic, we just verify the completed one is not returned.
        if claimed is not None:
            assert claimed.id != completed.id
            cleanup_queue.append(claimed.id)

    async def test_claim_skips_locked_jobs(
        self,
        indexing_db_session,
        indexing_vector_store,
        settings,
        pg_async_engine,
        cleanup_queue,
    ):
        """Two concurrent claims on the same pending jobs should each get a different job."""
        from rag_api.services.indexing import IndexingService

        job_a = _make_queue_row(f"{_IDX_PREFIX}claim-lock-a", priority=5)
        job_b = _make_queue_row(f"{_IDX_PREFIX}claim-lock-b", priority=5)
        for job in [job_a, job_b]:
            await _insert_job(indexing_db_session, job)
            cleanup_queue.append(job.id)

        # Create two independent services with separate sessions
        factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)

        async with factory() as session1, factory() as session2:
            svc1 = IndexingService(
                db=session1, vector_store=indexing_vector_store, settings=settings
            )
            svc2 = IndexingService(
                db=session2, vector_store=indexing_vector_store, settings=settings
            )

            claimed1 = await svc1.claim_next_job()
            claimed2 = await svc2.claim_next_job()

        assert claimed1 is not None
        assert claimed2 is not None
        assert claimed1.id != claimed2.id


# ---------------------------------------------------------------------------
# TestRetryJobIntegration
# ---------------------------------------------------------------------------


class TestRetryJobIntegration:
    """retry_job() router function against real PostgreSQL."""

    async def test_retry_failed_resets_to_pending(
        self, indexing_db_session, cleanup_queue
    ):
        from rag_api.routers.indexing import retry_job

        job = _make_queue_row(
            f"{_IDX_PREFIX}retry-fail-001",
            status="failed",
            attempts=3,
            error_message="connection timed out",
        )
        await _insert_job(indexing_db_session, job)
        cleanup_queue.append(job.id)

        await retry_job(job_id=job.id, db=indexing_db_session, _=None)

        # Re-fetch to verify DB state
        row = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.id == job.id)
        )
        refreshed = row.scalar_one()
        assert refreshed.status == "pending"
        assert refreshed.attempts == 0
        assert refreshed.error_message is None

    async def test_retry_cancelled_resets(self, indexing_db_session, cleanup_queue):
        from rag_api.routers.indexing import retry_job

        job = _make_queue_row(f"{_IDX_PREFIX}retry-cancel-002", status="cancelled")
        await _insert_job(indexing_db_session, job)
        cleanup_queue.append(job.id)

        await retry_job(job_id=job.id, db=indexing_db_session, _=None)

        row = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.id == job.id)
        )
        refreshed = row.scalar_one()
        assert refreshed.status == "pending"

    async def test_retry_completed_returns_409(
        self, indexing_db_session, cleanup_queue
    ):
        from rag_api.routers.indexing import retry_job

        job = _make_queue_row(f"{_IDX_PREFIX}retry-done-003", status="completed")
        await _insert_job(indexing_db_session, job)
        cleanup_queue.append(job.id)

        with pytest.raises(HTTPException) as exc_info:
            await retry_job(job_id=job.id, db=indexing_db_session, _=None)
        assert exc_info.value.status_code == 409

    async def test_retry_nonexistent_returns_404(self, indexing_db_session):
        from rag_api.routers.indexing import retry_job

        with pytest.raises(HTTPException) as exc_info:
            await retry_job(job_id=uuid4(), db=indexing_db_session, _=None)
        assert exc_info.value.status_code == 404


# ---------------------------------------------------------------------------
# TestListQueueIntegration
# ---------------------------------------------------------------------------


class TestListQueueIntegration:
    """list_queue() router function against real PostgreSQL."""

    async def test_list_returns_inserted_jobs(self, indexing_db_session, cleanup_queue):
        from rag_api.routers.indexing import list_queue

        ids = []
        for i in range(3):
            job = _make_queue_row(f"{_IDX_PREFIX}list-{i:03d}")
            await _insert_job(indexing_db_session, job)
            ids.append(job.id)
            cleanup_queue.append(job.id)

        result = await list_queue(db=indexing_db_session, _=None)
        result_ids = {r.id for r in result}
        for job_id in ids:
            assert job_id in result_ids

    async def test_list_status_filter(self, indexing_db_session, cleanup_queue):
        from rag_api.routers.indexing import list_queue

        pending = _make_queue_row(f"{_IDX_PREFIX}list-filt-pend", status="pending")
        failed = _make_queue_row(f"{_IDX_PREFIX}list-filt-fail", status="failed")
        for job in [pending, failed]:
            await _insert_job(indexing_db_session, job)
            cleanup_queue.append(job.id)

        result = await list_queue(
            status_filter="failed", db=indexing_db_session, _=None
        )
        result_ids = {r.id for r in result}
        assert failed.id in result_ids
        assert pending.id not in result_ids

    async def test_list_ordered_by_created_at_desc(
        self, indexing_db_session, cleanup_queue
    ):
        from rag_api.routers.indexing import list_queue

        now = datetime.now(timezone.utc)
        old = _make_queue_row(
            f"{_IDX_PREFIX}list-old", created_at=now - timedelta(hours=2)
        )
        mid = _make_queue_row(
            f"{_IDX_PREFIX}list-mid", created_at=now - timedelta(hours=1)
        )
        new = _make_queue_row(f"{_IDX_PREFIX}list-new", created_at=now)
        for job in [old, mid, new]:
            await _insert_job(indexing_db_session, job)
            cleanup_queue.append(job.id)

        result = await list_queue(db=indexing_db_session, _=None)

        # Find positions of our test jobs in the result
        result_ids = [r.id for r in result]
        test_ids = [new.id, mid.id, old.id]
        positions = []
        for tid in test_ids:
            if tid in result_ids:
                positions.append(result_ids.index(tid))

        # Verify our 3 test jobs appear in descending created_at order
        assert len(positions) == 3
        assert positions == sorted(positions), (
            f"Expected descending order by created_at, got positions {positions}"
        )
