"""Unit tests for scripts/reconcile_availability.py.

Only the CMS-facing half is covered here: the reconciliation classification
itself is exercised end to end against a real database by the integration and
e2e suites, whereas the paginated CMS read is pure parsing and is where a
wrong default would silently hide the whole corpus.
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
