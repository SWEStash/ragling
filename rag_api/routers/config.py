from fastapi import APIRouter, Depends, status
from pydantic import BaseModel

from rag_api.config import Settings, get_settings

router = APIRouter()


class ConfigResponse(BaseModel):
    assistant_name: str


@router.get("/", response_model=ConfigResponse, status_code=status.HTTP_200_OK)
async def get_assistant_name(
    settings: Settings = Depends(get_settings),
) -> ConfigResponse:
    """The assistant's name, for your interface."""
    return ConfigResponse(assistant_name=settings.RAG_ASSISTANT_NAME)
