import asyncio
import logging
from typing import Optional, Protocol, runtime_checkable
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_api.config import Settings, get_settings
from rag_api.database import AsyncSessionDB
from rag_api.models.db import Feedback
from rag_api.models.feedback import FeedbackInput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DB operations
# ---------------------------------------------------------------------------


async def upsert_feedback(db: AsyncSession, body: FeedbackInput) -> Feedback:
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
    return feedback


# ---------------------------------------------------------------------------
# Observability backend abstraction
# ---------------------------------------------------------------------------


@runtime_checkable
class ObservabilityBackend(Protocol):
    def post_score(
        self,
        trace_id: str,
        score: int,
        comment: Optional[str],
        idempotency_key: str,
    ) -> Optional[str]:
        """Post a score and return the external score ID, or None on failure."""
        ...


class LangfuseBackend:
    def __init__(self, settings: Settings) -> None:
        from langfuse import Langfuse

        self._lf = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
            environment=settings.LANGFUSE_TRACING_ENVIRONMENT,
        )

    def post_score(
        self,
        trace_id: str,
        score: int,
        comment: Optional[str],
        idempotency_key: str,
    ) -> Optional[str]:
        self._lf.create_score(
            trace_id=trace_id,
            name="user-feedback",
            value=float(score),
            comment=comment,
            score_id=idempotency_key,
        )
        self._lf.flush()
        return idempotency_key


class NullBackend:
    def post_score(
        self,
        trace_id: str,
        score: int,
        comment: Optional[str],
        idempotency_key: str,
    ) -> Optional[str]:
        logger.debug(
            "NullBackend: observability not configured, score not posted (trace_id=%s)",
            trace_id,
        )
        return None


def get_observability_backend(settings: Settings) -> ObservabilityBackend:
    if (
        settings.LANGFUSE_PUBLIC_KEY
        and settings.LANGFUSE_SECRET_KEY
        and settings.LANGFUSE_HOST
    ):
        return LangfuseBackend(settings)
    return NullBackend()


# ---------------------------------------------------------------------------
# Background task — post score to observability backend
# ---------------------------------------------------------------------------


async def post_observability_score(
    feedback_id: UUID,
    trace_id: str,
    score: int,
    comment: Optional[str],
) -> None:
    settings = get_settings()
    try:
        backend = get_observability_backend(settings)
        loop = asyncio.get_event_loop()
        ext_id = await loop.run_in_executor(
            None,
            lambda: backend.post_score(
                trace_id=trace_id,
                score=score,
                comment=comment,
                idempotency_key=str(feedback_id),
            ),
        )

        if ext_id is not None:
            async with AsyncSessionDB() as session:
                row = await session.get(Feedback, feedback_id)
                if row is not None:
                    row.ext_score_id = ext_id
                    await session.commit()

    except Exception:
        logger.error(
            "Failed to post score to observability backend (trace_id=%s)",
            trace_id,
            exc_info=True,
        )
