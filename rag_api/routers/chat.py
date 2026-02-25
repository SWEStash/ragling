from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from rag_api.dependencies import (
    get_chat_session,
    get_chat_session_by_id,
    list_chat_sessions,
)
from rag_api.models.chat import CompletionInput, CompletionResponse
from rag_api.services.chat import ChatSession

router = APIRouter()


# ---------------------------------------------------------------------------
# User authenticated endpoints
# ---------------------------------------------------------------------------


@router.get("/completion/", response_model=list[str], status_code=status.HTTP_200_OK)
async def get_all_completion_endpoint(conversations=Depends(list_chat_sessions)):
    return [str(conv.id) for conv in conversations]


@router.get(
    "/completion/{thread_id}",
    response_model=CompletionResponse,
    status_code=status.HTTP_200_OK,
)
async def get_completion_by_id_endpoint(
    thread_id: str,  # used inside get_chat_session_by_id dependency
    message_id: Optional[str] = None,
    chat_session: ChatSession = Depends(get_chat_session_by_id),
):
    try:
        message = await chat_session.get_message(message_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    sources = await chat_session.get_sources()

    return CompletionResponse(
        message=message.content,
        sources=sources,
        message_id=message.id,
        thread_id=chat_session.thread_id,
        created=datetime.now(),
    )


@router.post(
    "/completion/", response_model=CompletionResponse, status_code=status.HTTP_200_OK
)
async def create_completion_endpoint(
    input: CompletionInput,
    chat_session: ChatSession = Depends(get_chat_session),
):
    aimessage, sources, trace_id = await chat_session.ask(input.message)
    return CompletionResponse(
        message=aimessage.content,
        sources=sources,
        message_id=aimessage.id,
        thread_id=chat_session.thread_id,
        created=datetime.now(),
        trace_id=trace_id,
    )


@router.post("/completion/stream", status_code=status.HTTP_200_OK)
async def create_completion_stream_endpoint(
    input: CompletionInput,
    chat_session: ChatSession = Depends(get_chat_session),
):
    return StreamingResponse(
        chat_session.ask_stream(input.message), media_type="text/event-stream"
    )
