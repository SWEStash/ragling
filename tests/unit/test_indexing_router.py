"""
Unit tests for rag_api/routers/indexing.py.

Covers:
- _operation_from_event: mapping of CMS event names to operations
- cms_webhook: event filtering, content-type filtering, locale defaults,
  documentId vs id preference, cooldown response
- enqueue_document: manual enqueue endpoint
- list_queue: queue listing with filters and pagination
- retry_job: job retry with status validation
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# TestOperationFromEvent
# ---------------------------------------------------------------------------


class TestOperationFromEvent:
    @pytest.mark.parametrize(
        "event,expected",
        [
            ("entry.create", "index"),
            ("entry.update", "reindex"),
            ("entry.publish", "reindex"),
            ("entry.unpublish", "delete"),
            ("entry.delete", "delete"),
            ("entry.draft", None),
            ("", None),
            ("entry.CREATE", None),  # case-sensitive
            ("unknown.event", None),
        ],
    )
    def test_operation_from_event_mapping(self, event, expected):
        from rag_api.routers.indexing import _operation_from_event

        assert _operation_from_event(event) == expected

    @pytest.mark.parametrize(
        "event,expected",
        [
            # Deactivation arrives as an ordinary update/create because
            # content has drafts disabled.
            ("entry.create", "disable"),
            ("entry.update", "disable"),
            ("entry.publish", "disable"),
            # The entry is gone from the CMS — hiding it is not enough.
            ("entry.delete", "delete"),
            ("entry.unpublish", "delete"),
            # Unhandled events stay unhandled regardless of availability.
            ("entry.draft", None),
            ("", None),
            ("entry.CREATE", None),
            ("unknown.event", None),
        ],
    )
    def test_operation_from_event_when_unavailable(self, event, expected):
        from rag_api.routers.indexing import _operation_from_event

        assert _operation_from_event(event, available=False) == expected

    def test_operation_from_event_defaults_to_available(self):
        """The legacy one-argument call must keep its original mapping."""
        from rag_api.routers.indexing import _operation_from_event

        assert _operation_from_event("entry.update") == "reindex"
        assert _operation_from_event("entry.create") == "index"


class TestEntryIsAvailable:
    """Only an explicit False may hide content.

    The failure mode of the opposite default is that a malformed or partial
    payload disables the whole corpus, so each shape is pinned.
    """

    @pytest.mark.parametrize(
        "entry,expected",
        [
            ({}, True),
            ({"available": True}, True),
            ({"available": None}, True),
            ({"available": "false"}, True),  # string, not the boolean
            ({"available": 0}, True),  # falsy but not False
            ({"available": False}, False),
        ],
    )
    def test_entry_is_available(self, entry, expected):
        from rag_api.routers.indexing import _entry_is_available

        assert _entry_is_available(entry) is expected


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
        entry = {"documentId": "doc-001", "locale": "es"}
    return CmsWebhookPayload(event=event, model=model, entry=entry, uid=uid)


# ---------------------------------------------------------------------------
# TestWebhookPayloadParsing
# ---------------------------------------------------------------------------


class TestWebhookPayloadParsing:
    async def test_unsupported_event_returns_not_queued(self):
        from rag_api.routers.indexing import cms_webhook

        payload = _make_payload(event="entry.draft")
        svc = _make_svc()
        result = await cms_webhook(payload, svc=svc, _=None)
        assert result["queued"] is False
        svc.enqueue_document.assert_not_called()

    async def test_supported_content_type_enqueues(self):
        from rag_api.routers.indexing import cms_webhook

        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        payload = _make_payload(event="entry.publish", model="content")
        result = await cms_webhook(payload, svc=svc, _=None)
        assert result["queued"] is True
        svc.enqueue_document.assert_called_once()

    async def test_unavailable_update_enqueues_disable(self):
        from rag_api.routers.indexing import cms_webhook

        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        payload = _make_payload(
            event="entry.update",
            entry={"documentId": "doc-001", "available": False},
        )
        result = await cms_webhook(payload, svc=svc, _=None)
        assert svc.enqueue_document.call_args.kwargs["operation"] == "disable"
        assert result["operation"] == "disable"

    async def test_unavailable_create_enqueues_disable(self):
        """A create for an already-indexed documentId must still hide it.

        Webhook redelivery, a CMS restore and a content re-import can all replay
        a create for content that already has a DocumentSource row.
        """
        from rag_api.routers.indexing import cms_webhook

        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        payload = _make_payload(
            event="entry.create",
            entry={"documentId": "doc-001", "available": False},
        )
        await cms_webhook(payload, svc=svc, _=None)
        assert svc.enqueue_document.call_args.kwargs["operation"] == "disable"

    async def test_available_update_still_enqueues_reindex(self):
        from rag_api.routers.indexing import cms_webhook

        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        payload = _make_payload(
            event="entry.update",
            entry={"documentId": "doc-001", "available": True},
        )
        await cms_webhook(payload, svc=svc, _=None)
        assert svc.enqueue_document.call_args.kwargs["operation"] == "reindex"

    async def test_missing_disponible_treated_as_available(self):
        from rag_api.routers.indexing import cms_webhook

        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        payload = _make_payload(event="entry.update", entry={"documentId": "doc-001"})
        await cms_webhook(payload, svc=svc, _=None)
        assert svc.enqueue_document.call_args.kwargs["operation"] == "reindex"

    async def test_delete_ignores_disponible(self):
        from rag_api.routers.indexing import cms_webhook

        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        payload = _make_payload(
            event="entry.delete",
            entry={"documentId": "doc-001", "available": False},
        )
        await cms_webhook(payload, svc=svc, _=None)
        assert svc.enqueue_document.call_args.kwargs["operation"] == "delete"

    async def test_unsupported_content_type_skipped_even_when_unavailable(self):
        from rag_api.routers.indexing import cms_webhook

        payload = _make_payload(
            model="publicacion",
            entry={"documentId": "doc-001", "available": False},
        )
        svc = _make_svc()
        result = await cms_webhook(payload, svc=svc, _=None)
        assert result["queued"] is False
        svc.enqueue_document.assert_not_called()

    async def test_unsupported_content_type_skipped(self):
        from rag_api.routers.indexing import cms_webhook

        payload = _make_payload(model="publicacion")
        svc = _make_svc()
        result = await cms_webhook(payload, svc=svc, _=None)
        assert result["queued"] is False
        svc.enqueue_document.assert_not_called()

    async def test_locale_none_when_absent(self):
        from rag_api.routers.indexing import cms_webhook

        entry = {"documentId": "doc-002"}  # no locale key — CMS has no localization
        payload = _make_payload(entry=entry)
        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        await cms_webhook(payload, svc=svc, _=None)
        call_kwargs = svc.enqueue_document.call_args.kwargs
        assert call_kwargs["language"] is None

    async def test_locale_none_when_explicit_null(self):
        from rag_api.routers.indexing import cms_webhook

        entry = {"documentId": "doc-003", "locale": None}  # CMS sends null
        payload = _make_payload(entry=entry)
        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        await cms_webhook(payload, svc=svc, _=None)
        call_kwargs = svc.enqueue_document.call_args.kwargs
        assert call_kwargs["language"] is None

    async def test_document_id_preferred_over_id(self):
        from rag_api.routers.indexing import cms_webhook

        entry = {"documentId": "doc-preferred", "id": 999, "locale": "es"}
        payload = _make_payload(entry=entry)
        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        await cms_webhook(payload, svc=svc, _=None)
        call_kwargs = svc.enqueue_document.call_args.kwargs
        assert call_kwargs["source_id"] == "doc-preferred"

    async def test_cooldown_active_returns_not_queued(self):
        from rag_api.routers.indexing import cms_webhook

        payload = _make_payload()
        svc = AsyncMock()
        svc.enqueue_document = AsyncMock(return_value=None)
        result = await cms_webhook(payload, svc=svc, _=None)
        assert result["queued"] is False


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
        priority=0,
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
# TestEnqueueEndpoint
# ---------------------------------------------------------------------------


class TestEnqueueEndpoint:
    """Unit tests for the enqueue_document router function."""

    async def test_enqueue_valid_returns_job(self):
        from rag_api.routers.indexing import enqueue_document
        from rag_api.models.indexing import EnqueueRequest

        mock_job = _make_queue_item()
        svc = _make_svc(job=mock_job)
        body = EnqueueRequest(source_type="content", source_id="doc-001")

        result = await enqueue_document(body=body, svc=svc, _=None)
        assert result == mock_job
        svc.enqueue_document.assert_called_once()

    async def test_enqueue_forwards_skip_cooldown_true(self):
        from rag_api.routers.indexing import enqueue_document
        from rag_api.models.indexing import EnqueueRequest

        mock_job = _make_queue_item()
        svc = _make_svc(job=mock_job)
        body = EnqueueRequest(source_type="content", source_id="doc-001")

        await enqueue_document(body=body, svc=svc, _=None)
        call_kwargs = svc.enqueue_document.call_args.kwargs
        assert call_kwargs["skip_cooldown"] is True

    async def test_enqueue_defaults_language_none(self):
        from rag_api.routers.indexing import enqueue_document
        from rag_api.models.indexing import EnqueueRequest

        mock_job = _make_queue_item()
        svc = _make_svc(job=mock_job)
        body = EnqueueRequest(source_type="content", source_id="doc-002")

        await enqueue_document(body=body, svc=svc, _=None)
        call_kwargs = svc.enqueue_document.call_args.kwargs
        assert call_kwargs["language"] is None

    async def test_enqueue_custom_priority_forwarded(self):
        from rag_api.routers.indexing import enqueue_document
        from rag_api.models.indexing import EnqueueRequest

        mock_job = _make_queue_item(priority=5)
        svc = _make_svc(job=mock_job)
        body = EnqueueRequest(
            source_type="content", source_id="doc-003", priority=5
        )

        await enqueue_document(body=body, svc=svc, _=None)
        call_kwargs = svc.enqueue_document.call_args.kwargs
        assert call_kwargs["priority"] == 5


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
