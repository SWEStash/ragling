from datetime import datetime
from typing import Annotated, Optional

from pydantic import AnyUrl, BaseModel, Field


class CompletionInput(BaseModel):
    message: str
    thread_id: Optional[str] = Field(default=None)


class CompletionResponse(BaseModel):
    """
    What each identifier represents in langgraph:

    ┌────────────┬─────────────────────────────────┬────────────────────────────────────────┐
    │     ID     │              Level              │            Langfuse concept            │
    ├────────────┼─────────────────────────────────┼────────────────────────────────────────┤
    │ thread_id  │ Session (whole conversation)    │ langfuse_session_id — groups all turns │
    ├────────────┼─────────────────────────────────┼────────────────────────────────────────┤
    │ run_id     │ Single invocation/turn          │ Trace ID — one graph execution         │
    ├────────────┼─────────────────────────────────┼────────────────────────────────────────┤
    │ message_id │ Single AI message within a turn │ No direct Langfuse mapping             │
    └────────────┴─────────────────────────────────┴────────────────────────────────────────┘
    """

    message: str
    message_id: str
    created: datetime = Field(default_factory=datetime.now)
    thread_id: str
    original_input: Optional[CompletionInput] = None
    sources: list[AnyUrl]
    trace_id: Optional[str] = None  # run_id for Langfuse tracing
