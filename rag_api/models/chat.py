from enum import Enum
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import AnyUrl, BaseModel, Field, field_validator

# Maximum characters for a single user-message turn. Bounds prompt size so a
# single request cannot trigger huge token bills or blow up DB columns.
MAX_USER_INPUT_CHARS = 8000
# Maximum number of items in a multi-item input list.
MAX_INPUT_ITEMS = 20

# ---------------------------------------------------------------------------
# Router models for Adaptive RAG
# ---------------------------------------------------------------------------


class RouteDecision(str, Enum):
    """Classification of user intent for routing in the RAG graph."""

    CASUAL = "casual"  # greetings, thanks, smalltalk, questions about the assistant
    SUFFICIENT = "sufficient"  # knowledge query, answer already in conversation window
    RETRIEVE = "retrieve"  # knowledge query, needs document retrieval
    BLOCKED = "blocked"  # role/instruction override or original-content request


class RouterOutput(BaseModel):
    """Structured output from the route_query node."""

    decision: RouteDecision
    reasoning: str = Field(description="Short justification (1-2 sentences max).")
    retrieval_query: str | None = Field(
        default=None, description="Optimized search query when decision=RETRIEVE."
    )
    detected_language: str | None = Field(
        default=None,
        description="ISO 639-1 code of the language the user wrote in (e.g. 'es', 'en').",
    )


# ---------------------------------------------------------------------------
# v2 – OpenAI Responses-style models
# ---------------------------------------------------------------------------


class TextInputItem(BaseModel):
    role: Literal["user"] = "user"
    content: str = Field(..., max_length=MAX_USER_INPUT_CHARS)


_IGNORED = "Accepted for compatibility and ignored."


class CreateResponseRequest(BaseModel):
    input: str | list[TextInputItem] = Field(
        description="The message, up to 8,000 characters. Of a list, only the last item "
        "is used."
    )
    conversation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Continues that conversation. Without it, a new one starts.",
    )
    # Part of the OpenAI Responses format.
    previous_response_id: str | None = Field(
        default=None,
        max_length=64,
        description="Has no effect, and is refused without `conversation_id`.",
    )
    store: bool = Field(default=True, description=_IGNORED)
    instructions: str | None = Field(
        default=None, max_length=4000, description=_IGNORED
    )

    @field_validator("input")
    @classmethod
    def _validate_input(cls, v: str | list[TextInputItem]) -> str | list[TextInputItem]:
        if isinstance(v, str):
            if len(v) > MAX_USER_INPUT_CHARS:
                raise ValueError(
                    f"input must be at most {MAX_USER_INPUT_CHARS} characters"
                )
        else:
            if len(v) > MAX_INPUT_ITEMS:
                raise ValueError(f"input must contain at most {MAX_INPUT_ITEMS} items")
        text = v if isinstance(v, str) else v[-1].content if v else ""
        if not text.strip():
            raise ValueError("input must not be empty")
        return v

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


class Source(BaseModel):
    number: int = Field(description="The text cites this source as [number].")
    title: str | None = None
    url: AnyUrl | None = Field(
        default=None, description="Null when the document has no public address."
    )
    document_id: str | None = Field(
        default=None, description="The external_id it was submitted with."
    )


class ResponseObject(BaseModel):
    object: Literal["response"] = "response"
    id: str = Field(description="Id of the message. Use it to rate the answer.")
    created_at: int = Field(description="Unix time.")
    status: Literal["completed", "in_progress", "failed"] = "completed"
    output: list[AssistantOutputItem]
    output_text: str = Field(description="The answer, as Markdown.")
    conversation_id: str = Field(description="Send it back to continue.")
    title: str | None = Field(default=None, description="Title of the conversation.")
    sources: list[Source] = Field(
        description="The ones cited in the text, and no others."
    )
    trace_id: str | None = Field(
        default=None, description="Id of the trace in Langfuse, if it is set up."
    )


# --- Conversation objects ---


class ConversationObject(BaseModel):
    object: Literal["conversation"] = "conversation"
    id: str
    created_at: int = Field(description="Unix time.")
    title: str | None = None
    status: Literal["active", "archived"] = "active"
    is_archived: bool = False
    metadata: dict | None = None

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
    sources: list[Source] = []


ConversationItem = Annotated[
    UserConversationItem | AssistantConversationItem,
    Field(discriminator="role"),
]


# --- Conversation update ---


class ConversationUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    is_archived: bool | None = None
    metadata: dict | None = None


class ConversationUpdateResponse(BaseModel):
    object: Literal["conversation"] = "conversation"
    id: str
    title: str | None = None
    is_archived: bool
    metadata: dict | None = None


# --- Generic list wrapper ---

T = TypeVar("T")


class ListResponse(BaseModel, Generic[T]):
    object: Literal["list"] = "list"
    data: list[T]
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = Field(
        default=False, description="Always false: lists are not split in pages."
    )


# ---------------------------------------------------------------------------
# Retrieval models
# ---------------------------------------------------------------------------


class ContextDoc(BaseModel):
    """A retrieved document stored in the active context pool across conversation turns."""

    doc_id: str | None
    page_content: str
    metadata: dict
    rrf_score: float
    turn: int  # monotonic retrieval turn index for LRU ordering (0-based)
