from fastapi import APIRouter

from rag_api.routers.chat import router as chat_router
from rag_api.routers.config import router as config_router
from rag_api.routers.contents import router as contents_router
from rag_api.routers.feedback import router as feedback_router
from rag_api.routers.indexing import router as indexing_router

api_router = APIRouter()

api_router.include_router(config_router, prefix="/config", tags=["config"])
api_router.include_router(chat_router, prefix="/chat", tags=["chat"])
api_router.include_router(contents_router, prefix="/contents", tags=["contents"])
api_router.include_router(feedback_router, prefix="/feedback", tags=["feedback"])
api_router.include_router(indexing_router, prefix="/indexing", tags=["indexing"])
