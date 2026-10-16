from datetime import datetime
from enum import StrEnum
from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# ---------------------------------------------------------------------------
# Column vocabularies
# ---------------------------------------------------------------------------
# The columns stay VARCHAR(20) with no CHECK constraint, so Postgres returns plain
# `str`.


class IndexingJobStatus(StrEnum):
    """Lifecycle of an ``indexing_queue`` row."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class IndexingOperation(StrEnum):
    """What an ``indexing_queue`` job asks the worker to do."""

    INDEX = "index"
    DELETE = "delete"


class DocumentSourceStatus(StrEnum):
    """Pipeline state of a ``document_sources`` row."""

    PENDING = "pending"
    INDEXED = "indexed"
    STALE = "stale"
    ARCHIVED = "archived"
    ERROR = "error"


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Conversational domain
# ---------------------------------------------------------------------------


class User(Base):
    """
    Represents an authenticated user. Conversations can optionally be linked to a user
    but this table is not required for the core RAG functionality and can be bypassed
    for anonymous sessions.
    external_id is the unique identifier from the authentication provider.
    """

    __tablename__ = "users"

    id: Mapped[uuid4] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    external_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    conversations: Mapped[list["Conversation"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Conversation(Base):
    """
    Represents a chat thread. Conversations can be optionally linked to a user
    (for authenticated sessions) but can also exist without a user (for anonymous
    sessions). The thread_id exposed in the API is the stringified UUID of this table.
    """

    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_user_id_last_message_at", "user_id", "last_message_at"),
    )

    id: Mapped[uuid4] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    user_id: Mapped[Optional[uuid4]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
    )
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    last_message_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", JSONB, nullable=True)
    is_archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    user: Mapped[Optional["User"]] = relationship(back_populates="conversations")


# ---------------------------------------------------------------------------
# Content & embedding domain
# ---------------------------------------------------------------------------


class EmbeddingModel(Base):
    """
    Catalog of embedding models ever used. Enables staleness detection when
    switching providers: any DocumentSource whose embedding_model_id differs
    from the active model is a re-index candidate.
    """

    __tablename__ = "embedding_models"
    __table_args__ = (
        UniqueConstraint(
            "provider", "model_name", name="uq_embedding_models_provider_name"
        ),
        # Only one active model at a time — partial unique index
        Index(
            "uq_embedding_models_one_active",
            "is_active",
            unique=True,
            postgresql_where=text("is_active = true"),
        ),
    )

    id: Mapped[uuid4] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    # Azure-specific deployment name; null for OpenAI / Cohere
    deployment_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    dimensions: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deprecated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document_sources: Mapped[list["DocumentSource"]] = relationship(
        back_populates="embedding_model"
    )


class DocumentSource(Base):
    """
    One row per document submitted to the content API.
    Tracks provenance, change detection, and which model generated its chunks.

    pgvector_table_name stores the name of the langchain_postgres v2 collection table
    (e.g. "rag_int_test", "rag_eval") where this document's embeddings live.
    No DB-level FK — that table is auto-managed by langchain_postgres.
    """

    __tablename__ = "document_sources"
    __table_args__ = (
        UniqueConstraint(
            "source_type",
            "source_id",
            name="uq_document_sources_type_id",
        ),
        Index(
            "ix_document_sources_pgvector_table_status", "pgvector_table_name", "status"
        ),
        Index("ix_document_sources_model_status", "embedding_model_id", "status"),
        Index(
            "ix_document_sources_metadata_gin",
            "metadata",
            postgresql_using="gin",
            postgresql_ops={"metadata": "jsonb_path_ops"},
        ),
        Index(
            "ix_document_sources_metadata_tsv",
            "metadata_tsv",
            postgresql_using="gin",
        ),
        Index(
            "ix_document_sources_available",
            "pgvector_table_name",
            postgresql_where=text("available"),
        ),
    )

    id: Mapped[uuid4] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    # Name of the pgvector collection table (langchain_postgres v2 uses one table per collection)
    pgvector_table_name: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )
    embedding_model_id: Mapped[Optional[uuid4]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("embedding_models.id"),
        nullable=True,
    )
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    source_id: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Language declared by the client; None means detect it while indexing
    language: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    # Values: DocumentSourceStatus
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default=DocumentSourceStatus.PENDING.value
    )
    # False hides the document from every retrieval path while keeping its chunks
    # and vectors intact, so showing it again costs nothing.
    available: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    # SHA-256 of raw source content — change detection
    content_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    char_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    last_indexed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # What to index: [{"kind": "file"|"text", "name", "path"} | {"kind": "url", "url"}].
    # Kept so a re-index never needs the client to send the content again.
    inputs: Mapped[list[dict]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", JSONB, nullable=True)
    # Weighted FTS vector built from title + authors + tags + date at index
    # time (with unaccent applied). OR-joined into BM25 Stage 1 so author/tag/year
    # queries surface chunks whose document metadata matches even when the chunk
    # body does not contain the query terms.
    metadata_tsv: Mapped[Optional[Any]] = mapped_column(TSVECTOR, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    embedding_model: Mapped[Optional["EmbeddingModel"]] = relationship(
        back_populates="document_sources"
    )
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document_source", cascade="all, delete-orphan"
    )
    indexing_jobs: Mapped[list["IndexingQueue"]] = relationship(
        back_populates="document_source"
    )


class DocumentChunk(Base):
    """
    Shadow table that extends collection table for hybrid search.
    langchain owns the embedding/vector layer; this table owns the FTS layer.

    id (VARCHAR) matches collection table langchain_id exactly — logical reference,
    no DB-level FK because that table is auto-managed by langchain_postgres.
    """

    __tablename__ = "document_chunks"
    __table_args__ = (
        # Core FTS index — required for @@ queries
        Index(
            "ix_document_chunks_content_tsv_gin",
            "content_tsv",
            postgresql_using="gin",
        ),
        # Ordered chunk retrieval + efficient cascade delete by source
        Index("ix_document_chunks_source_idx", "document_source_id", "chunk_index"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    document_source_id: Mapped[uuid4] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_sources.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    # Token count for LLM context-window budgeting at retrieval time
    token_count: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    # Pre-computed from chunk text using document_sources.language
    content_tsv: Mapped[Any] = mapped_column(TSVECTOR, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document_source: Mapped["DocumentSource"] = relationship(back_populates="chunks")


class IndexingQueue(Base):
    """
    Async job queue for document processing.
    Workers use SELECT … FOR UPDATE SKIP LOCKED against the partial index
    ix_indexing_queue_pending which only covers status='pending' rows.
    """

    __tablename__ = "indexing_queue"
    __table_args__ = (
        # Worker polling index — stays small because it covers only pending rows
        Index(
            "ix_indexing_queue_pending",
            "scheduled_at",
            postgresql_where=text(f"status = '{IndexingJobStatus.PENDING.value}'"),
        ),
        # Deduplication check before enqueuing
        Index("ix_indexing_queue_source", "source_type", "source_id"),
        # Two workers must never process the same document at once
        Index(
            "uq_indexing_queue_one_processing",
            "source_type",
            "source_id",
            unique=True,
            postgresql_where=text(f"status = '{IndexingJobStatus.PROCESSING.value}'"),
        ),
    )

    id: Mapped[uuid4] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    document_source_id: Mapped[Optional[uuid4]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_sources.id"),
        nullable=True,
    )
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    source_id: Mapped[str] = mapped_column(String(255), nullable=False)
    # Values: IndexingOperation
    operation: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default=IndexingOperation.INDEX.value
    )
    # Values: IndexingJobStatus
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default=IndexingJobStatus.PENDING.value
    )
    attempts: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=3)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Supports delayed/retry scheduling (now() + backoff interval)
    scheduled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    document_source: Mapped[Optional["DocumentSource"]] = relationship(
        back_populates="indexing_jobs"
    )


# ---------------------------------------------------------------------------
# Feedback domain
# ---------------------------------------------------------------------------


class Feedback(Base):
    """
    User feedback on AI-generated messages for continuous improvement.
    One row per rated message. thread_id is denormalized for efficient retrieval
    of all feedback for a conversation without needing to join the conversations
    table.
    message_id is the unique identifier of the AI-generated message being rated.
    trace_id is the optional identifier from the AI service response for correlation
    with Langfuse.
    """

    __tablename__ = "feedback"
    __table_args__ = (
        Index("ix_feedback_thread_id", "thread_id"),
        CheckConstraint(
            "feedback_scope IN ('message', 'conversation')", name="ck_feedback_scope"
        ),
    )

    id: Mapped[uuid4] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    message_id: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    thread_id: Mapped[str] = mapped_column(String(255), nullable=False)
    trace_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    score: Mapped[int] = mapped_column(SmallInteger, nullable=False)  # 0=down, 1=up
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ext_score_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    feedback_scope: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default="message"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
