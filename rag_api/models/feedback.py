from datetime import datetime
from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel, field_validator


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class FeedbackInput(BaseModel):
    message_id: str
    thread_id: str
    trace_id: Optional[str] = None
    score: int  # 0 = thumbs down, 1 = thumbs up
    comment: Optional[str] = None
    feedback_scope: Literal["message", "conversation"] = "message"

    @field_validator("score")
    @classmethod
    def validate_score(cls, v: int) -> int:
        if v not in (0, 1):
            raise ValueError("score must be 0 (thumbs down) or 1 (thumbs up)")
        return v


class FeedbackResponse(BaseModel):
    id: UUID
    message_id: str
    thread_id: str
    score: int
    comment: Optional[str]
    feedback_scope: str
    created_at: datetime

    model_config = {"from_attributes": True}

