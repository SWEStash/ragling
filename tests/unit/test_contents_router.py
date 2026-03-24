"""
Unit tests for rag_api/routers/contents.py.

Covers:
- get_document_endpoint: document retrieval by UUID
- get_findbycms_endpoint: document lookup by CMS documentId
"""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from langchain_core.documents import Document

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# TestGetDocument
# ---------------------------------------------------------------------------


class TestGetDocument:
    """Unit tests for get_document_endpoint."""

    async def test_found_returns_document(self):
        from rag_api.routers.contents import get_document_endpoint

        doc = Document(
            page_content="Test content",
            metadata={"documentId": "cms-001", "source_url": "https://example.com"},
        )
        mock_db = AsyncMock()
        mock_db.aget_by_ids = AsyncMock(return_value=[doc])

        result = await get_document_endpoint(
            document_id=uuid4(), db=mock_db, _=None
        )
        assert result == doc

    async def test_not_found_raises_404(self):
        from rag_api.routers.contents import get_document_endpoint

        mock_db = AsyncMock()
        mock_db.aget_by_ids = AsyncMock(return_value=[])

        with pytest.raises(HTTPException) as exc_info:
            await get_document_endpoint(
                document_id=uuid4(), db=mock_db, _=None
            )
        assert exc_info.value.status_code == 404

    async def test_metadata_preserved(self):
        from rag_api.routers.contents import get_document_endpoint

        metadata = {
            "documentId": "cms-002",
            "source_url": "https://example.com/doc",
            "title": "Model Basics",
        }
        doc = Document(page_content="content", metadata=metadata)
        mock_db = AsyncMock()
        mock_db.aget_by_ids = AsyncMock(return_value=[doc])

        result = await get_document_endpoint(
            document_id=uuid4(), db=mock_db, _=None
        )
        assert result.metadata["documentId"] == "cms-002"
        assert result.metadata["source_url"] == "https://example.com/doc"
        assert result.metadata["title"] == "Model Basics"

    async def test_page_content_preserved(self):
        from rag_api.routers.contents import get_document_endpoint

        content = "El Gaussian kernel measures how close two points are."
        doc = Document(page_content=content, metadata={})
        mock_db = AsyncMock()
        mock_db.aget_by_ids = AsyncMock(return_value=[doc])

        result = await get_document_endpoint(
            document_id=uuid4(), db=mock_db, _=None
        )
        assert result.page_content == content


# ---------------------------------------------------------------------------
# TestFindByCMS
# ---------------------------------------------------------------------------


class TestFindByCMS:
    """Unit tests for get_findbycms_endpoint."""

    async def test_returns_matching_documents(self):
        from rag_api.routers.contents import get_findbycms_endpoint

        docs = [
            Document(page_content="chunk 1", metadata={"documentId": "cms-010"}),
            Document(page_content="chunk 2", metadata={"documentId": "cms-010"}),
        ]
        mock_db = AsyncMock()
        mock_db.asimilarity_search = AsyncMock(return_value=docs)

        result = await get_findbycms_endpoint(
            cms_document_id="cms-010", db=mock_db, _=None
        )
        assert len(result) == 2

    async def test_no_matches_returns_empty_list(self):
        from rag_api.routers.contents import get_findbycms_endpoint

        mock_db = AsyncMock()
        mock_db.asimilarity_search = AsyncMock(return_value=[])

        result = await get_findbycms_endpoint(
            cms_document_id="nonexistent", db=mock_db, _=None
        )
        assert result == []

    async def test_filter_uses_documentId_eq(self):
        from rag_api.routers.contents import get_findbycms_endpoint

        mock_db = AsyncMock()
        mock_db.asimilarity_search = AsyncMock(return_value=[])

        await get_findbycms_endpoint(
            cms_document_id="cms-020", db=mock_db, _=None
        )
        mock_db.asimilarity_search.assert_called_once_with(
            query="",
            k=100,
            filter={"documentId": {"$eq": "cms-020"}},
        )
