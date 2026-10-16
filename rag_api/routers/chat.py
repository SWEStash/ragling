from fastapi import APIRouter

from rag_api.routers.conversations import router as conversations_router
from rag_api.routers.memory import router as memory_router
from rag_api.routers.responses import router as responses_router

router = APIRouter()
router.include_router(responses_router, prefix="/responses", tags=["responses"])
router.include_router(
    conversations_router, prefix="/conversations", tags=["conversations"]
)
router.include_router(memory_router, prefix="/memory", tags=["memory"])
