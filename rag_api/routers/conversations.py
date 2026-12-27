import time
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from rag_api.dependencies import (
    get_assistant,
    get_async_db,
    get_current_user,
    list_chat_sessions,
)
from rag_api.models.chat import (
    AssistantConversationItem,
    ConversationItem,
    ConversationObject,
    ConversationUpdateRequest,
    ConversationUpdateResponse,
    ListResponse,
    OutputItemText,
    UserConversationItem,
)
from rag_api.models.db import Conversation, User
from rag_api.services.chat import ChatSession, RAGAssistant

router = APIRouter()


def _db_conv_to_object(conv: Conversation) -> ConversationObject:
    """Convert a Conversation ORM instance to a ConversationObject response."""
    created_ts = (
        int(conv.created_at.timestamp())
        if conv.created_at is not None
        else int(time.time())
    )
    return ConversationObject(
        id=str(conv.id),
        created_at=created_ts,
        title=conv.title,
        status="archived" if conv.is_archived else "active",
        is_archived=conv.is_archived,
        metadata=conv.metadata_,
    )


def _msg_to_item(msg, sources: list = []) -> ConversationItem:
    """Convert a LangGraph message to a typed ConversationItem."""
    text = msg.content if isinstance(msg.content, str) else str(msg.content)
    if msg.type == "human":
        return UserConversationItem(
            id=msg.id,
            content=[OutputItemText(text=text)],
        )
    return AssistantConversationItem(
        id=msg.id,
        content=[OutputItemText(text=text)],
        sources=sources,
    )


async def _get_owned_conversation(
    conversation_id: str,
    db: AsyncSession,
    current_user: User,
) -> Conversation:
    """Shared helper: fetch and ownership-check a Conversation by ID."""
    try:
        conv_id = UUID(conversation_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation {conversation_id} not found",
        )
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation {conversation_id} not found",
        )
    if conv.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You have no access to conversation {conversation_id}",
        )
    return conv


# ---------------------------------------------------------------------------
# User authenticated endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/",
    response_model=ListResponse[ConversationObject],
    status_code=status.HTTP_200_OK,
)
async def list_conversations_endpoint(
    conversations: list[Conversation] = Depends(list_chat_sessions),
):
    """The caller's conversations, latest first. Archived ones are left out."""
    data = [_db_conv_to_object(conv) for conv in conversations]
    first_id = data[0].id if data else None
    last_id = data[-1].id if data else None
    return ListResponse(data=data, first_id=first_id, last_id=last_id)


@router.get(
    "/{conversation_id}",
    response_model=ConversationObject,
    status_code=status.HTTP_200_OK,
)
async def get_conversation_endpoint(
    conversation_id: str,
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
):
    """One conversation, without its messages."""
    conv = await _get_owned_conversation(conversation_id, db, current_user)
    return _db_conv_to_object(conv)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationUpdateResponse,
    status_code=status.HTTP_200_OK,
)
async def update_conversation_endpoint(
    conversation_id: str,
    body: ConversationUpdateRequest,
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
):
    """Rename or archive a conversation. Only the fields sent change."""
    conv = await _get_owned_conversation(conversation_id, db, current_user)

    if body.title is not None:
        conv.title = body.title
    if body.is_archived is not None:
        conv.is_archived = body.is_archived
    if body.metadata is not None:
        conv.metadata_ = body.metadata

    await db.commit()
    await db.refresh(conv)

    return ConversationUpdateResponse(
        id=str(conv.id),
        title=conv.title,
        is_archived=conv.is_archived,
        metadata=conv.metadata_,
    )


@router.get(
    "/{conversation_id}/items",
    response_model=ListResponse[ConversationItem],
    status_code=status.HTTP_200_OK,
)
async def list_conversation_items_endpoint(
    conversation_id: str,
    assistant: RAGAssistant = Depends(get_assistant),
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
):
    """The messages of a conversation, oldest first, with the sources of each answer."""
    conv = await _get_owned_conversation(conversation_id, db, current_user)
    chat_session = ChatSession(
        assistant=assistant, thread_id=str(conv.id), title=conv.title
    )
    raw_messages = await chat_session.get_all_messages()
    items = [
        _msg_to_item(msg, sources=await chat_session.get_sources(message_id=msg.id))
        for msg in raw_messages
    ]
    first_id = items[0].id if items else None
    last_id = items[-1].id if items else None
    return ListResponse(data=items, first_id=first_id, last_id=last_id)
