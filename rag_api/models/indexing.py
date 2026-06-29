from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class CmsWebhookPayload(BaseModel):
    """
    CMS webhook payload shape.
    Covers both v4 and v5 event names.
    """

    event: str  # e.g. "entry.create", "entry.update", "entry.delete",
    #       "entry.publish", "entry.unpublish"
    createdAt: Optional[datetime] = None
    model: Optional[str] = None  # content-type model name, e.g. "conceptos"
    uid: Optional[str] = None  # "api::content.content"
    entry: Optional[dict] = None  # the full CMS entry


class IndexingQueueItem(BaseModel):
    id: UUID
    document_source_id: Optional[UUID]
    source_type: str
    source_id: str
    language: Optional[str]
    operation: str
    status: str
    priority: int
    attempts: int
    max_attempts: int
    error_message: Optional[str]
    scheduled_at: datetime
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    created_at: datetime

    model_config = {"from_attributes": True}


class EnqueueRequest(BaseModel):
    source_type: str = Field(..., max_length=50)
    source_id: str = Field(..., max_length=255)
    language: Optional[str] = Field(None, max_length=10)
    operation: str = Field("index", max_length=20)
    priority: int = 0
