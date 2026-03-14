import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_api.dependencies import get_async_db, get_current_user
from rag_api.models.db import Feedback, User
from rag_api.models.feedback import FeedbackInput, FeedbackResponse
from rag_api.services.feedback import post_observability_score

logger = logging.getLogger(__name__)
router = APIRouter()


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
    result = await db.execute(
        select(Feedback).where(Feedback.message_id == body.message_id)
    )
    feedback = result.scalar_one_or_none()

    if feedback is None:
        feedback = Feedback(
            message_id=body.message_id,
            thread_id=body.thread_id,
            trace_id=body.trace_id,
            score=body.score,
            comment=body.comment,
            feedback_scope=body.feedback_scope,
        )
        db.add(feedback)
    else:
        feedback.score = body.score
        feedback.comment = body.comment
        feedback.trace_id = body.trace_id
        feedback.feedback_scope = body.feedback_scope

    await db.commit()
    await db.refresh(feedback)

    if body.trace_id:
        background_tasks.add_task(
            post_observability_score,
            feedback_id=feedback.id,
            trace_id=body.trace_id,
            score=body.score,
            comment=body.comment,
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
    """Return the feedback row for a given message_id."""
    result = await db.execute(select(Feedback).where(Feedback.message_id == message_id))
    feedback = result.scalar_one_or_none()
    if feedback is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No feedback found for message_id '{message_id}'",
        )
    return feedback
