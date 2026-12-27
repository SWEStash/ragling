from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class FeedbackInput(BaseModel):
    message_id: str = Field(..., max_length=255, description="The `id` of the answer.")
    thread_id: str = Field(..., max_length=255, description="The `conversation_id`.")
    trace_id: str | None = Field(default=None, max_length=255)
    score: int = Field(description="1 for good, 0 for bad.")
    comment: str | None = Field(default=None, max_length=2000)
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
    comment: str | None
    feedback_scope: str
    created_at: datetime

    model_config = {"from_attributes": True}
