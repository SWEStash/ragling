from enum import Enum
from typing import Annotated, Generic, Literal, Optional, TypeVar, Union

from pydantic import AnyUrl, BaseModel, Field


# ---------------------------------------------------------------------------
# Router models for Adaptive RAG
# ---------------------------------------------------------------------------


class RouteDecision(str, Enum):
    """Classification of user intent for routing in the RAG graph."""

    CASUAL = "casual"  # greetings, thanks, smalltalk, off-topic
    SUFFICIENT = "sufficient"  # knowledge query, answer already in conversation window
    RETRIEVE = "retrieve"  # knowledge query, needs document retrieval


class RouterOutput(BaseModel):
    """Structured output from the route_query node."""

    decision: RouteDecision
    reasoning: str  # short justification for observability
    retrieval_query: str | None = None  # optimized search query when decision=RETRIEVE


# ---------------------------------------------------------------------------
# v2 – OpenAI Responses-style models
# ---------------------------------------------------------------------------


class TextInputItem(BaseModel):
    role: Literal["user"] = "user"
    content: str


class CreateResponseRequest(BaseModel):
    input: Union[str, list[TextInputItem]]
    conversation_id: Optional[str] = None   # maps to thread_id; continue existing conv
    previous_response_id: Optional[str] = None
    store: bool = True                      # reserved; no-op for now
    instructions: Optional[str] = None     # reserved; RAG uses Langfuse prompt

    @property
    def input_text(self) -> str:
        if isinstance(self.input, str):
            return self.input
        return self.input[-1].content


# --- Response output items ---


class OutputItemText(BaseModel):
    type: Literal["output_text"] = "output_text"
    text: str


class AssistantOutputItem(BaseModel):
    object: Literal["response.output_item"] = "response.output_item"
    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    status: Literal["completed"] = "completed"
    content: list[OutputItemText]


class ResponseObject(BaseModel):
    object: Literal["response"] = "response"
    id: str                                  # message_id
    created_at: int                          # Unix timestamp
    status: Literal["completed", "in_progress", "failed"] = "completed"
    output: list[AssistantOutputItem]
    output_text: str                         # convenience shortcut
    conversation_id: str                     # thread_id
    title: Optional[str] = None
    sources: list[AnyUrl]
    trace_id: Optional[str] = None


# --- Conversation objects ---


class ConversationObject(BaseModel):
    object: Literal["conversation"] = "conversation"
    id: str
    created_at: int                          # Unix timestamp
    title: Optional[str] = None
    status: Literal["active", "archived"] = "active"
    is_archived: bool = False
    metadata: Optional[dict] = None

    model_config = {"from_attributes": True}


# --- Conversation items (messages) ---


class UserConversationItem(BaseModel):
    object: Literal["conversation.item"] = "conversation.item"
    id: str
    type: Literal["message"] = "message"
    role: Literal["user"] = "user"
    status: Literal["completed"] = "completed"
    content: list[OutputItemText]


class AssistantConversationItem(BaseModel):
    object: Literal["conversation.item"] = "conversation.item"
    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    status: Literal["completed"] = "completed"
    content: list[OutputItemText]
    sources: list[AnyUrl] = []


ConversationItem = Annotated[
    Union[UserConversationItem, AssistantConversationItem],
    Field(discriminator="role"),
]


# --- Conversation update ---


class ConversationUpdateRequest(BaseModel):
    title: Optional[str] = None
    is_archived: Optional[bool] = None
    metadata: Optional[dict] = None


class ConversationUpdateResponse(BaseModel):
    object: Literal["conversation"] = "conversation"
    id: str
    title: Optional[str] = None
    is_archived: bool
    metadata: Optional[dict] = None


# --- Generic list wrapper ---

T = TypeVar("T")


class ListResponse(BaseModel, Generic[T]):
    object: Literal["list"] = "list"
    data: list[T]
    first_id: Optional[str] = None
    last_id: Optional[str] = None
    has_more: bool = False


# ---------------------------------------------------------------------------
# Retrieval observability models
# ---------------------------------------------------------------------------


class ScoredDocument(BaseModel):
    doc_id: str | None
    page_content: str
    metadata: dict
    score: float


class ContextDoc(BaseModel):
    """A retrieved document stored in the active context pool across conversation turns."""

    doc_id: str | None
    page_content: str
    metadata: dict
    rrf_score: float
    turn: int  # monotonic retrieval turn index for LRU ordering (0-based)


class RetrievalTrace(BaseModel):
    query: str
    dense_results: list[ScoredDocument]    # cosine similarity scores
    sparse_results: list[ScoredDocument]   # BM25 scores (post min-filter)
    fused_results: list[ScoredDocument]    # RRF scores (post top_k cap)
