"""Unit tests for scripts/reconcile_availability.py.

Covered here: the paginated CMS read, which is pure parsing and is where a
wrong default would silently hide the whole corpus, and the orphan-delete guard
and enqueueing, where a bad CMS read would delete it. The classification and
the `_main` wiring (database scan, flag handling) have no automated test.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = pytest.mark.unit


def _settings():
    from rag_api.config import Settings

    return Settings(
        CMS_URL="http://localhost:1400",
        CMS_API_TOKEN="test-token",
    )


def _client_returning(pages):
    """httpx.AsyncClient mock yielding one JSON payload per call."""
    responses = []
    for payload in pages:
        response = MagicMock()
        response.raise_for_status = MagicMock()
        response.json.return_value = payload
        responses.append(response)

    client = AsyncMock()
    client.get = AsyncMock(side_effect=responses)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


def _page(entries, page=1, page_count=1):
    return {
        "data": entries,
        "meta": {"pagination": {"page": page, "pageCount": page_count}},
    }


class TestFetchCmsAvailability:
    async def test_reads_the_disponible_flag(self):
        from scripts.reconcile_availability import _fetch_cms_availability

        client = _client_returning(
            [
                _page(
                    [
                        {"documentId": "doc-a", "available": True},
                        {"documentId": "doc-b", "available": False},
                    ]
                )
            ]
        )
        with patch("httpx.AsyncClient", return_value=client):
            result = await _fetch_cms_availability(_settings())

        assert result == {"doc-a": True, "doc-b": False}

    @pytest.mark.parametrize(
        "entry,expected",
        [
            ({"documentId": "d"}, True),  # field absent
            ({"documentId": "d", "available": None}, True),  # explicit null
            ({"documentId": "d", "available": True}, True),
            ({"documentId": "d", "available": False}, False),
        ],
    )
    async def test_only_explicit_false_hides_content(self, entry, expected):
        """The failure mode of the opposite default is hiding everything."""
        from scripts.reconcile_availability import _fetch_cms_availability

        client = _client_returning([_page([entry])])
        with patch("httpx.AsyncClient", return_value=client):
            result = await _fetch_cms_availability(_settings())

        assert result == {"d": expected}

    async def test_follows_pagination(self):
        from scripts.reconcile_availability import _fetch_cms_availability

        client = _client_returning(
            [
                _page([{"documentId": "doc-1", "available": True}], 1, 2),
                _page([{"documentId": "doc-2", "available": False}], 2, 2),
            ]
        )
        with patch("httpx.AsyncClient", return_value=client):
            result = await _fetch_cms_availability(_settings())

        assert result == {"doc-1": True, "doc-2": False}
        assert client.get.await_count == 2

    async def test_handles_cms_v4_attributes_shape(self):
        from scripts.reconcile_availability import _fetch_cms_availability

        client = _client_returning(
            [
                _page(
                    [
                        {
                            "id": 7,
                            "attributes": {"documentId": "doc-x", "available": False},
                        }
                    ]
                )
            ]
        )
        with patch("httpx.AsyncClient", return_value=client):
            result = await _fetch_cms_availability(_settings())

        assert result == {"doc-x": False}

    async def test_empty_cms_returns_empty_mapping(self):
        from scripts.reconcile_availability import _fetch_cms_availability

        client = _client_returning([_page([], 1, 0)])
        with patch("httpx.AsyncClient", return_value=client):
            result = await _fetch_cms_availability(_settings())

        assert result == {}


class TestOrphanDeleteGuard:
    """Deleting is irreversible, and a bad CMS read makes everything an orphan."""

    def test_allows_a_small_orphan_set(self):
        from scripts.reconcile_availability import _orphan_delete_blocker

        assert (
            _orphan_delete_blocker(
                cms_count=140, indexed_count=139, orphan_count=3, max_deletes=None
            )
            is None
        )

    def test_refuses_when_the_cms_reports_nothing(self):
        """An empty read would make the whole corpus look orphaned."""
        from scripts.reconcile_availability import _orphan_delete_blocker

        reason = _orphan_delete_blocker(
            cms_count=0, indexed_count=139, orphan_count=139, max_deletes=1000
        )

        assert reason is not None
        assert "no content" in reason

    def test_refuses_above_ten_percent_by_default(self):
        from scripts.reconcile_availability import _orphan_delete_blocker

        reason = _orphan_delete_blocker(
            cms_count=100, indexed_count=139, orphan_count=14, max_deletes=None
        )

        assert reason is not None
        assert "--max-deletes" in reason

    def test_explicit_max_deletes_overrides_the_default(self):
        from scripts.reconcile_availability import _orphan_delete_blocker

        assert (
            _orphan_delete_blocker(
                cms_count=100, indexed_count=139, orphan_count=14, max_deletes=20
            )
            is None
        )

    def test_explicit_max_deletes_can_be_stricter(self):
        from scripts.reconcile_availability import _orphan_delete_blocker

        assert (
            _orphan_delete_blocker(
                cms_count=140, indexed_count=139, orphan_count=3, max_deletes=2
            )
            is not None
        )


class TestEnqueueAll:
    async def test_enqueues_a_delete_per_orphan_with_its_own_language(self):
        """Going through the queue keeps the webhook's delete semantics."""
        from rag_api.models.db import IndexingOperation
        from scripts.reconcile_availability import _enqueue_all

        orphans = [
            MagicMock(source_type="content", source_id="a", language=None),
            MagicMock(source_type="content", source_id="b", language="es"),
        ]
        svc = MagicMock()
        svc.enqueue_document = AsyncMock(side_effect=[MagicMock(), None])

        enqueued = await _enqueue_all(svc, orphans, IndexingOperation.DELETE)

        assert enqueued == 1  # a None return (nothing to do) is not counted
        calls = svc.enqueue_document.await_args_list
        assert [c.kwargs["source_id"] for c in calls] == ["a", "b"]
        assert [c.kwargs["language"] for c in calls] == [None, "es"]
        assert all(c.kwargs["operation"] == IndexingOperation.DELETE for c in calls)
        assert all(c.kwargs["skip_cooldown"] is True for c in calls)
