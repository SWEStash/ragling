from datetime import date, datetime
from typing import Annotated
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

    title: str | None = Field(None, max_length=500)
    description: str | None = Field(None, max_length=5000)
    authors: list[Label] = Field(default_factory=list, max_length=50)
    tags: list[Label] = Field(default_factory=list, max_length=50)
    published_at: date | None = None
    language: str | None = Field(
        None,
        pattern=r"^[a-zA-Z]{2}(-[a-zA-Z0-9]{2,8})?$",
        description="ISO 639-1 code. Detected from the content when omitted.",
    )
    public_url: HttpUrlStr | None = Field(
        None, description="Where readers can find it. Cited as the source in answers."
    )


class DocumentPatch(DocumentMetadata):
    """Only the fields present in the request change."""

    authors: list[Label] | None = Field(None, max_length=50)
    tags: list[Label] | None = Field(None, max_length=50)
    available: bool | None = Field(
        None, description="False hides the document from answers without deleting it."
    )


class DocumentInput(BaseModel):
    kind: str = Field(description="`file`, `url` or `text`.")
    name: str | None = None
    url: str | None = None
    size: int | None = None


class DocumentOut(BaseModel):
    id: UUID
    external_id: str
    status: str = Field(description="`pending`, `indexed` or `error`.")
    available: bool = Field(description="False: hidden from answers.")
    title: str | None
    description: str | None = None
    authors: list[str] = []
    tags: list[str] = []
    published_at: date | None = None
    language: str | None = Field(None, description="Declared, or detected.")
    public_url: str | None = None
    summary: str | None = None
    inputs: list[DocumentInput] = []
    failed_inputs: list[str] = Field(
        [], description="Inputs that could not be read in the last indexing run."
    )
    chunk_count: int | None
    last_indexed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class DocumentAccepted(BaseModel):
    document: DocumentOut
    job_id: UUID | None = Field(
        None, description="Indexing job to follow. Null when nothing has to be indexed."
    )


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    content: str
    metadata: dict
