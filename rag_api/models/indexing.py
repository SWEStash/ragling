from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class IndexingQueueItem(BaseModel):
    id: UUID
    document_source_id: Optional[UUID]
    source_type: str
    source_id: str
    operation: str
    status: str
    attempts: int
    max_attempts: int
    error_message: Optional[str]
    scheduled_at: datetime
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    created_at: datetime

    model_config = {"from_attributes": True}
