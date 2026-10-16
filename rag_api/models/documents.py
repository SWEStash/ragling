from datetime import date, datetime
from typing import Annotated, Optional
from uuid import UUID

from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
)

_http_url = TypeAdapter(AnyHttpUrl)


def _check_http_url(value: str) -> str:
    _http_url.validate_python(value)
    return value


# Kept as str: AnyHttpUrl would rewrite the URL the client sent.
HttpUrlStr = Annotated[
    str, StringConstraints(max_length=2048), AfterValidator(_check_http_url)
]
Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]


class DocumentMetadata(BaseModel):
    """Everything a client may say about a document. All of it is optional."""

    title: Optional[str] = Field(None, max_length=500)
    description: Optional[str] = Field(None, max_length=5000)
    authors: list[Label] = Field(default_factory=list, max_length=50)
    tags: list[Label] = Field(default_factory=list, max_length=50)
    published_at: Optional[date] = None
    language: Optional[str] = Field(
        None,
        pattern=r"^[a-zA-Z]{2}(-[a-zA-Z0-9]{2,8})?$",
        description="ISO 639-1 code. Detected from the content when omitted.",
    )
    public_url: Optional[HttpUrlStr] = Field(
        None, description="Where readers can find it. Cited as the source in answers."
    )


class DocumentPatch(DocumentMetadata):
    """Only the fields present in the request change."""

    authors: Optional[list[Label]] = Field(None, max_length=50)
    tags: Optional[list[Label]] = Field(None, max_length=50)
    available: Optional[bool] = Field(
        None, description="False hides the document from answers without deleting it."
    )


class DocumentInput(BaseModel):
    kind: str
    name: Optional[str] = None
    url: Optional[str] = None
    size: Optional[int] = None


class DocumentOut(BaseModel):
    id: UUID
    external_id: str
    status: str
    available: bool
    title: Optional[str]
    description: Optional[str] = None
    authors: list[str] = []
    tags: list[str] = []
    published_at: Optional[date] = None
    language: Optional[str] = Field(None, description="Declared, or detected.")
    public_url: Optional[str] = None
    summary: Optional[str] = None
    inputs: list[DocumentInput] = []
    failed_inputs: list[str] = Field(
        [], description="Inputs that could not be read in the last indexing run."
    )
    chunk_count: Optional[int]
    last_indexed_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime


class DocumentAccepted(BaseModel):
    document: DocumentOut
    job_id: Optional[UUID] = Field(
        None, description="Indexing job to follow. Null when nothing has to be indexed."
    )


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    content: str
    metadata: dict
