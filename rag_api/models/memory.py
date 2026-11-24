from typing import Literal

from pydantic import BaseModel, Field


class MemoryItem(BaseModel):
    """A single user-level memory entry."""

    key: str = Field(
        ...,
        max_length=100,
        description="Unique key for this memory (e.g. 'name', 'location')",
    )
    content: str = Field(
        ..., max_length=4000, description="The memory content in natural language"
    )
    category: Literal["identity", "preference", "fact"] = Field(
        "fact", description="Memory category"
    )


class MemoryItemResponse(BaseModel):
    """Memory item as returned by the API."""

    key: str
    content: str
    category: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class MemoryListResponse(BaseModel):
    """Response for listing all user memories."""

    items: list[MemoryItemResponse]
