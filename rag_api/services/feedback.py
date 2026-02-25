import logging
from typing import Optional
from uuid import UUID

from fastapi import APIRouter

from rag_api.config import get_settings
from rag_api.database import AsyncSessionDB
from rag_api.models.db import Feedback

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Background task — post score to Langfuse
# ---------------------------------------------------------------------------


async def post_langfuse_score(
    feedback_id: UUID,
    trace_id: str,
    score: int,
    comment: Optional[str],
) -> None:
    settings = get_settings()
    try:
        from langfuse import Langfuse

        lf = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
        )
        lf.score(
            trace_id=trace_id,
            name="user-feedback",
            value=float(score),
            comment=comment,
            id=str(feedback_id),  # idempotency key
        )
        lf.flush()

        # Persist the score ID (same as feedback_id — what we passed as idempotency key)
        async with AsyncSessionDB() as session:
            row = await session.get(Feedback, feedback_id)
            if row is not None:
                row.langfuse_score_id = str(feedback_id)
                await session.commit()

    except Exception:
        logger.exception("Failed to post score to Langfuse (trace_id=%s)", trace_id)
