from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class IndexingQueueItem(BaseModel):
    id: UUID
    document_source_id: UUID | None
    source_type: str
    source_id: str
    operation: str
    status: str
    attempts: int
    max_attempts: int
    error_message: str | None
    scheduled_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}
