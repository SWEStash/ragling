import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import String, cast, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_api.dependencies import get_async_db, get_current_user
from rag_api.models.db import Conversation, Feedback, User
from rag_api.models.feedback import FeedbackInput, FeedbackResponse
from rag_api.services.feedback import post_observability_score, upsert_feedback

logger = logging.getLogger(__name__)
router = APIRouter()


async def require_own_conversation(
    db: AsyncSession, body: FeedbackInput, user: User
) -> None:
    """404 unless the conversation is the user's and the message is not in another."""
    owned = await db.scalar(
        select(Conversation.id).where(
            cast(Conversation.id, String) == body.thread_id,
            Conversation.user_id == user.id,
        )
    )
    existing_thread = await db.scalar(
        select(Feedback.thread_id).where(Feedback.message_id == body.message_id)
    )
    if owned is None or existing_thread not in (None, body.thread_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Message '{body.message_id}' not found in this conversation",
        )


# ---------------------------------------------------------------------------
# User authenticated endpoints
# ---------------------------------------------------------------------------


@router.post("/", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def create_feedback(
    body: FeedbackInput,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
):
    """
    Submit thumbs-up (score=1) or thumbs-down (score=0) feedback for an AI response.
    Idempotent: posting the same message_id again updates score and comment.
    If trace_id is provided, the score is forwarded to Langfuse asynchronously.
    """
    await require_own_conversation(db, body, current_user)
    feedback = await upsert_feedback(db, body)
    if feedback.trace_id:
        background_tasks.add_task(
            post_observability_score,
            feedback_id=feedback.id,
            trace_id=feedback.trace_id,
            score=feedback.score,
            comment=feedback.comment,
        )
    return feedback


@router.get(
    "/{message_id}", response_model=FeedbackResponse, status_code=status.HTTP_200_OK
)
async def get_feedback(
    message_id: str,
    db: AsyncSession = Depends(get_async_db),
    current_user: User = Depends(get_current_user),
):
    """Return the feedback row for a given message_id, scoped to the caller's conversations."""
    # Join Feedback → Conversation on Conversation.id == Feedback.thread_id (UUID stored as
    # VARCHAR). Filter by current_user to prevent IDOR. Returns 404 on miss to avoid leaking
    # whether a message_id exists for another user.
    # thread_id is stored as String(255); cast Conversation.id to text for portable comparison.
    stmt = (
        select(Feedback)
        .join(Conversation, cast(Conversation.id, String) == Feedback.thread_id)
        .where(
            Feedback.message_id == message_id,
            Conversation.user_id == current_user.id,
        )
    )
    result = await db.execute(stmt)
    feedback = result.scalar_one_or_none()
    if feedback is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No feedback found for message_id '{message_id}'",
        )
    return feedback
