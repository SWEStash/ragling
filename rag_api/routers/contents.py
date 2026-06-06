from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.documents.base import Document
from pydantic import UUID4

from rag_api.dependencies import check_m2m_rate_limit, get_vector_store, require_api_key

router = APIRouter()

# ---------------------------------------------------------------------------
# M2M authenticated endpoints (X-API-Key)
# ---------------------------------------------------------------------------


@router.get("/{document_id}", response_model=Document, status_code=status.HTTP_200_OK, dependencies=[Depends(check_m2m_rate_limit)])
async def get_document_endpoint(
    document_id: UUID4,
    db=Depends(get_vector_store),
    _: None = Depends(require_api_key),
):
    docs = await db.aget_by_ids([str(document_id)])
    if len(docs) == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    return docs[0]


@router.get("/findByCMS", response_model=list[Document], status_code=status.HTTP_200_OK, dependencies=[Depends(check_m2m_rate_limit)])
async def get_findbycms_endpoint(
    cms_document_id: str,
    db=Depends(get_vector_store),
    _: None = Depends(require_api_key),
):
    return await db.asimilarity_search(
        query="",
        k=100,
        filter={"documentId": {"$eq": cms_document_id}},
    )
