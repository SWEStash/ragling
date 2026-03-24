"""
Integration tests: CMS webhook → IndexingService.enqueue_document → real PostgreSQL.

Tests the enqueue path against a real async session to verify that
IndexingQueue rows are created, deduplicated, and cooldown-gated correctly.

Also tests the full webhook router function with a real IndexingService
(wired to real DB) to verify the CMS payload → queue row flow.

Prerequisites: PostgreSQL + pgvector running at POSTGRES_TEST_* env vars.

Shared fixtures from tests/integration/conftest.py:
  indexing_db_session, indexing_vector_store, cleanup_queue,
  embedding_model_row, indexing_service
"""

from datetime import datetime, timezone

import pytest
from sqlalchemy import select

from rag_api.models.db import DocumentSource, IndexingQueue
from tests.integration.conftest import _IDX_PREFIX

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# TestEnqueueIntegration
# ---------------------------------------------------------------------------


class TestEnqueueIntegration:
    """enqueue_document() against real PostgreSQL."""

    async def test_enqueue_creates_pending_queue_row(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        source_id = f"{_IDX_PREFIX}enq-001"
        job = await indexing_service.enqueue_document(
            source_type="content",
            source_id=source_id,
            language="es",
            operation="index",
            skip_cooldown=True,
        )
        assert job is not None
        cleanup_queue.append(job.id)

        result = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.id == job.id)
        )
        row = result.scalar_one()
        assert row.status == "pending"
        assert row.source_type == "content"
        assert row.source_id == source_id
        assert row.operation == "index"

    async def test_enqueue_duplicate_returns_existing_job(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        source_id = f"{_IDX_PREFIX}enq-dup-002"
        job1 = await indexing_service.enqueue_document(
            source_type="content",
            source_id=source_id,
            language="es",
            skip_cooldown=True,
        )
        cleanup_queue.append(job1.id)

        job2 = await indexing_service.enqueue_document(
            source_type="content",
            source_id=source_id,
            language="es",
            skip_cooldown=True,
        )
        assert job2.id == job1.id

        # Verify only one row exists
        result = await indexing_db_session.execute(
            select(IndexingQueue).where(
                IndexingQueue.source_id == source_id,
                IndexingQueue.status.in_(["pending", "processing"]),
            )
        )
        rows = result.scalars().all()
        assert len(rows) == 1

    async def test_enqueue_delete_operation(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        source_id = f"{_IDX_PREFIX}enq-del-003"
        job = await indexing_service.enqueue_document(
            source_type="content",
            source_id=source_id,
            language="es",
            operation="delete",
            skip_cooldown=True,
        )
        assert job is not None
        cleanup_queue.append(job.id)

        result = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.id == job.id)
        )
        row = result.scalar_one()
        assert row.operation == "delete"

    async def test_enqueue_cooldown_blocks_requeue(
        self,
        indexing_service,
        indexing_db_session,
        cleanup_queue,
        cleanup_source,
    ):
        """When a DocumentSource was recently indexed, webhook enqueue (no skip_cooldown) returns None."""
        source_id = f"{_IDX_PREFIX}enq-cool-004"

        # Create a DocumentSource that was recently indexed
        ds = DocumentSource(
            source_type="content",
            source_id=source_id,
            language="es",
            status="indexed",
            last_indexed_at=datetime.now(timezone.utc),
        )
        indexing_db_session.add(ds)
        await indexing_db_session.commit()
        cleanup_source.append(("content", source_id))

        # enqueue WITHOUT skip_cooldown should return None
        job = await indexing_service.enqueue_document(
            source_type="content",
            source_id=source_id,
            language="es",
            operation="reindex",
            skip_cooldown=False,
        )
        assert job is None

    async def test_enqueue_skip_cooldown_bypasses(
        self,
        indexing_service,
        indexing_db_session,
        cleanup_queue,
        cleanup_source,
    ):
        """skip_cooldown=True bypasses the cooldown window."""
        source_id = f"{_IDX_PREFIX}enq-skip-005"

        ds = DocumentSource(
            source_type="content",
            source_id=source_id,
            language="es",
            status="indexed",
            last_indexed_at=datetime.now(timezone.utc),
        )
        indexing_db_session.add(ds)
        await indexing_db_session.commit()
        cleanup_source.append(("content", source_id))

        job = await indexing_service.enqueue_document(
            source_type="content",
            source_id=source_id,
            language="es",
            operation="reindex",
            skip_cooldown=True,
        )
        assert job is not None
        cleanup_queue.append(job.id)

    async def test_enqueue_locale_stored(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        source_id = f"{_IDX_PREFIX}enq-locale-006"
        job = await indexing_service.enqueue_document(
            source_type="content",
            source_id=source_id,
            language="pt",
            skip_cooldown=True,
        )
        assert job is not None
        cleanup_queue.append(job.id)

        result = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.id == job.id)
        )
        row = result.scalar_one()
        assert row.language == "pt"


# ---------------------------------------------------------------------------
# TestWebhookToEnqueueIntegration
# ---------------------------------------------------------------------------


class TestWebhookToEnqueueIntegration:
    """Call the cms_webhook() router function with a real IndexingService."""

    async def test_webhook_publish_creates_queue_row(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        from rag_api.models.indexing import CmsWebhookPayload
        from rag_api.routers.indexing import cms_webhook

        source_id = f"{_IDX_PREFIX}wh-pub-001"
        payload = CmsWebhookPayload(
            event="entry.publish",
            model="content",
            entry={"documentId": source_id, "locale": "es"},
        )

        result = await cms_webhook(payload, svc=indexing_service, _=None)
        assert result["queued"] is True

        job_id = result["job_id"]
        cleanup_queue.append(job_id)

        row = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.source_id == source_id)
        )
        job = row.scalar_one()
        assert job.operation == "reindex"
        assert job.status == "pending"

    async def test_webhook_delete_creates_delete_row(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        from rag_api.models.indexing import CmsWebhookPayload
        from rag_api.routers.indexing import cms_webhook

        source_id = f"{_IDX_PREFIX}wh-del-002"
        payload = CmsWebhookPayload(
            event="entry.delete",
            model="content",
            entry={"documentId": source_id, "locale": "es"},
        )

        result = await cms_webhook(payload, svc=indexing_service, _=None)
        assert result["queued"] is True
        cleanup_queue.append(result["job_id"])

        row = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.source_id == source_id)
        )
        job = row.scalar_one()
        assert job.operation == "delete"

    async def test_webhook_uid_fallback_for_source_type(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        from rag_api.models.indexing import CmsWebhookPayload
        from rag_api.routers.indexing import cms_webhook

        source_id = f"{_IDX_PREFIX}wh-uid-003"
        payload = CmsWebhookPayload(
            event="entry.publish",
            model=None,
            uid="api::content.content",
            entry={"documentId": source_id, "locale": "es"},
        )

        result = await cms_webhook(payload, svc=indexing_service, _=None)
        assert result["queued"] is True
        cleanup_queue.append(result["job_id"])

        row = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.source_id == source_id)
        )
        job = row.scalar_one()
        assert job.source_type == "content"

    async def test_webhook_locale_from_entry(
        self, indexing_service, indexing_db_session, cleanup_queue
    ):
        from rag_api.models.indexing import CmsWebhookPayload
        from rag_api.routers.indexing import cms_webhook

        source_id = f"{_IDX_PREFIX}wh-loc-004"
        payload = CmsWebhookPayload(
            event="entry.publish",
            model="content",
            entry={"documentId": source_id, "locale": "pt"},
        )

        result = await cms_webhook(payload, svc=indexing_service, _=None)
        assert result["queued"] is True
        cleanup_queue.append(result["job_id"])

        row = await indexing_db_session.execute(
            select(IndexingQueue).where(IndexingQueue.source_id == source_id)
        )
        job = row.scalar_one()
        assert job.language == "pt"
