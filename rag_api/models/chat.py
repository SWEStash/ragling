from datetime import datetime
from typing import Annotated, Optional
from pydantic import BaseModel, Field, AnyUrl

class CompletionInput(BaseModel):
    message: str
    thread_id: Optional[str] = Field(default=None)


class CompletionResponse(BaseModel):
    message: str
    message_id: str
    created: datetime = Field(default_factory=datetime.now)
    thread_id: str
    original_input: Optional[CompletionInput] = None
    sources: list[AnyUrl]