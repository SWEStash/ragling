"""
Unit tests for rag_api/routers/indexing.py pure helpers and webhook logic.

Covers:
- _operation_from_event: mapping of CMS event names to operations
- cms_webhook: event filtering, content-type filtering, locale defaults,
  documentId vs id preference, cooldown response
"""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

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

    async def test_unsupported_content_type_skipped(self):
        from rag_api.routers.indexing import cms_webhook

        payload = _make_payload(model="publicacion")
        svc = _make_svc()
        result = await cms_webhook(payload, svc=svc, _=None)
        assert result["queued"] is False
        svc.enqueue_document.assert_not_called()

    async def test_locale_defaults_to_es(self):
        from rag_api.routers.indexing import cms_webhook

        entry = {"documentId": "doc-002"}  # no locale key
        payload = _make_payload(entry=entry)
        mock_job = MagicMock()
        mock_job.id = uuid4()
        svc = _make_svc(job=mock_job)
        await cms_webhook(payload, svc=svc, _=None)
        call_kwargs = svc.enqueue_document.call_args.kwargs
        assert call_kwargs["language"] == "es"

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
