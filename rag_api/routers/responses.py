import json
import time
from typing import AsyncGenerator
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from rag_api.dependencies import (
    check_llm_rate_limit,
    get_assistant,
    get_async_db,
    get_chat_session,
    get_current_user,
)
from rag_api.models.chat import (
    AssistantOutputItem,
    CreateResponseRequest,
    OutputItemText,
    ResponseObject,
)
from rag_api.models.db import Conversation, User
from rag_api.services.chat import ChatSession, RAGAssistant

router = APIRouter()


def _build_response_object(
    chat_session: ChatSession,
    message_id: str,
    text: str,
    sources: list,
    trace_id: str | None = None,
) -> ResponseObject:
    output_item = AssistantOutputItem(
        id=message_id,
        content=[OutputItemText(text=text)],
    )
    return ResponseObject(
        id=message_id,
        created_at=int(time.time()),
        output=[output_item],
        output_text=text,
        conversation_id=chat_session.thread_id,
        title=chat_session.title,
        sources=sources,
        trace_id=trace_id,
    )


async def _stream_v2_events(
    chat_session: ChatSession, message: str
) -> AsyncGenerator[str, None]:
    """
    Emit the 5 OpenAI Responses-style SSE events:

    1. response.created           — skeleton ResponseObject, status=in_progress
    2. response.output_item.added — output item skeleton, status=in_progress
    3. response.text.delta        — per LLM chunk
    4. response.text.done         — full accumulated text
    5. response.done              — complete ResponseObject
    """
    item_id = ""
    accumulated_text = ""

    # --- event 1: response.created ---
    yield _sse_event(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "object": "response",
                "id": "",
                "created_at": int(time.time()),
                "status": "in_progress",
                "output": [],
                "output_text": "",
                "conversation_id": chat_session.thread_id,
                "title": chat_session.title,
                "sources": [],
                "trace_id": None,
            },
        },
    )

    # --- event 2: response.output_item.added ---
    yield _sse_event(
        "response.output_item.added",
        {
            "type": "response.output_item.added",
            "item": {
                "object": "response.output_item",
                "id": "",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            },
        },
    )

    # --- events 3: response.text.delta (one per LLM chunk) ---
    run_id = uuid4()
    try:
        async for message_chunk, _metadata in chat_session.stream_chunks(
            message, run_id=run_id
        ):
            node = _metadata.get("langgraph_node", "")
            if (
                message_chunk.content
                and message_chunk.type in ("AIMessageChunk")
                and node in ("respond_casual", "generate")
            ):
                if item_id == "":
                    item_id = message_chunk.id
                chunk_text = message_chunk.content
                accumulated_text += chunk_text
                yield _sse_event(
                    "response.text.delta",
                    {
                        "type": "response.text.delta",
                        "item_id": item_id,
                        "delta": chunk_text,
                    },
                )
    except Exception as exc:
        yield _sse_event(
            "response.error",
            {"type": "response.error", "error": str(exc)},
        )
        return

    # --- event 4: response.text.done ---
    yield _sse_event(
        "response.text.done",
        {
            "type": "response.text.done",
            "item_id": item_id,
            "text": accumulated_text,
        },
    )

    # --- event 5: response.done ---
    sources = await chat_session.get_sources(message_id=item_id)
    trace_id = chat_session.get_last_trace_id()

    response_obj = _build_response_object(
        chat_session=chat_session,
        message_id=item_id,
        text=accumulated_text,
        sources=sources,
        trace_id=trace_id,
    )
    yield _sse_event(
        "response.done",
        {
            "type": "response.done",
            "response": response_obj.model_dump(mode="json"),
        },
    )


def _sse_event(event_name: str, data: dict) -> str:
    """Format a single SSE event frame."""
    serialized = json.dumps(data)
    lines = serialized.split("\n")
    frame = f"event: {event_name}\n"
    for line in lines:
        frame += f"data: {line}\n"
    return frame + "\n"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/",
    response_model=ResponseObject,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(check_llm_rate_limit)],
)
async def create_response_endpoint(
    body: CreateResponseRequest,
    chat_session: ChatSession = Depends(get_chat_session),
):
    run_id = uuid4()
    aimessage, sources, trace_id = await chat_session.ask(
        body.input_text, run_id=run_id
    )
    return _build_response_object(
        chat_session=chat_session,
        message_id=aimessage.id,
        text=aimessage.content,
        sources=sources,
        trace_id=trace_id,
    )


@router.post("/stream", status_code=status.HTTP_200_OK, dependencies=[Depends(check_llm_rate_limit)])
async def create_response_stream_endpoint(
    body: CreateResponseRequest,
    chat_session: ChatSession = Depends(get_chat_session),
):
    return StreamingResponse(
        _stream_v2_events(chat_session, body.input_text),
        media_type="text/event-stream",
    )


@router.get(
    "/{response_id}", response_model=ResponseObject, status_code=status.HTTP_200_OK
)
async def get_response_endpoint(
    response_id: str,
    message_id: str | None = None,
    assistant: RAGAssistant = Depends(get_assistant),
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
):
    """
    Retrieve a response by conversation ID (response_id = conversation/thread ID).

    Note: message_id → conversation_id lookup is not yet implemented.
    Pass the conversation_id as response_id to retrieve the latest (or specific) response.
    """
    try:
        conv_id = UUID(response_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Response {response_id} not found",
        )
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Response {response_id} not found",
        )
    if conv.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You have no access to response {response_id}",
        )

    chat_session = ChatSession(
        assistant=assistant, thread_id=str(conv.id), title=conv.title
    )
    try:
        message = await chat_session.get_message(message_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    sources = await chat_session.get_sources(message_id=message.id)
    return _build_response_object(
        chat_session=chat_session,
        message_id=message.id,
        text=message.content,
        sources=sources,
    )
