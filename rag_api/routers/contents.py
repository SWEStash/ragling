from fastapi import APIRouter, status, Depends, HTTPException, Request
from langchain_core.documents.base import Document
from sqlalchemy.orm import Session
from pydantic import UUID4

from rag_api.dependencies import get_vector_store

router = APIRouter()

@router.get("/{document_id}", response_model=Document, status_code=status.HTTP_200_OK)
def get_document_endpoint(document_id: UUID4, db: Session = Depends(get_vector_store)):
    docs = db.get_by_ids([str(document_id)])
    if len(docs) == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    return docs[0]


@router.get("/findByCMS", response_model=list[Document], status_code=status.HTTP_200_OK)
def get_findbycms_endpoint(cms_document_id: str, db: Session = Depends(get_vector_store)):
    return db.search(query="", search_type="similarity", k=100, filter={
        "documentId": {"$eq": cms_document_id}
    })