from datetime import datetime
from typing import Literal, Optional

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
    title: Optional[str] = None
    original_input: Optional[CompletionInput] = None
    sources: list[AnyUrl]
    trace_id: Optional[str] = None  # run_id for Langfuse tracing


class MessageItem(BaseModel):
    message_id: str
    content: str
    role: Literal["human", "assistant"]


class ConversationHistoryResponse(BaseModel):
    thread_id: str
    title: Optional[str] = None
    messages: list[MessageItem]


class ConversationTitleUpdate(BaseModel):
    title: str


class ConversationTitleResponse(BaseModel):
    thread_id: str
    title: str


class ThreadListItem(BaseModel):
    thread_id: str
    title: Optional[str] = None
    is_archived: bool = False
    created: datetime = Field(default_factory=datetime.now)


class ThreadListResponse(BaseModel):
    threads: list[ThreadListItem]
