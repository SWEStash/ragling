from fastapi import APIRouter
from rag_api.routers.chat import router as chat_router
from rag_api.routers.contents import router as contents_router


api_router = APIRouter()
api_router.include_router(chat_router, prefix="/chat", tags=["chat"])
api_router.include_router(contents_router, prefix="/contents", tags=["contents"])