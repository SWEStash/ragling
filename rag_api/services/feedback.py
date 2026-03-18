import logging
from typing import Optional, Protocol, runtime_checkable
from uuid import UUID

from rag_api.config import Settings, get_settings
from rag_api.database import AsyncSessionDB
from rag_api.models.db import Feedback

logger = logging.getLogger(__name__)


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
    if settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY and settings.LANGFUSE_HOST:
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
        ext_id = backend.post_score(
            trace_id=trace_id,
            score=score,
            comment=comment,
            idempotency_key=str(feedback_id),
        )

        if ext_id is not None:
            async with AsyncSessionDB() as session:
                row = await session.get(Feedback, feedback_id)
                if row is not None:
                    row.ext_score_id = ext_id
                    await session.commit()

    except Exception:
        logger.exception(
            "Failed to post score to observability backend (trace_id=%s)", trace_id
        )
