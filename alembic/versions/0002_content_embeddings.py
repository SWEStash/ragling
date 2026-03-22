"""content and embedding domain tables

Revision ID: 0002
Revises: 0001
Create Date: 2026-02-19

Tables created:
  embedding_models   — catalog of embedding models (provider/dimensions/active flag)
  document_sources   — one row per source document from CMS or file
  document_chunks    — shadow table for hybrid BM25+vector search (tsvector)
  indexing_queue     — async job queue for CMS ingestion pipeline

Tables/Indexes created automatically by langchain_postgres (not in this migration):
  - Langchain collection table: <collection_name> (e.g. "rag_documents")
    based on VECTORSTORE_COLLECTION_NAME setting, with columns:
        langchain_id (PK), content (text), embedding (VECTOR), langchain_metadata (JSONB)
  - IVFFlat index: Applied at app startup via apply_vector_index(IVFFlatIndex()) on the live
  PGVectorStore instance (see rag_api/main.py lifespan).  Equivalent SQL:
    CREATE INDEX IF NOT EXISTS ix_<collection_name>_ivfflat
        ON <collection_name>
        USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100);
    lists=100 is appropriate for up to ~1 M vectors; rebuild after bulk loads.

Notes:
  - document_sources.collection_id has NO FK to langchain collection table because
    that table is auto-managed by langchain_postgres at app startup.
  - document_chunks.id has NO FK to langchain collection for the same reason.
    The application enforces referential integrity when writing both rows.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID

from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # embedding_models
    # ------------------------------------------------------------------
    op.create_table(
        "embedding_models",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("provider", sa.String(50), nullable=False),
        sa.Column("model_name", sa.String(100), nullable=False),
        sa.Column("deployment_name", sa.String(100), nullable=True),
        sa.Column("dimensions", sa.SmallInteger, nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default="false"),
        sa.Column("deprecated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_unique_constraint(
        "uq_embedding_models_provider_name",
        "embedding_models",
        ["provider", "model_name"],
    )
    # Partial unique index: only one row may have is_active = true
    op.create_index(
        "uq_embedding_models_one_active",
        "embedding_models",
        ["is_active"],
        unique=True,
        postgresql_where=sa.text("is_active = true"),
    )

    # ------------------------------------------------------------------
    # document_sources
    # ------------------------------------------------------------------
    op.create_table(
        "document_sources",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        # Logical reference to pgvector table name — no FK constraint
        sa.Column("pgvector_table_name", sa.String(255), nullable=True),
        sa.Column(
            "embedding_model_id",
            UUID(as_uuid=True),
            sa.ForeignKey("embedding_models.id"),
            nullable=True,
        ),
        sa.Column("source_type", sa.String(50), nullable=False),
        sa.Column("source_id", sa.String(255), nullable=False),
        sa.Column("source_url", sa.Text, nullable=True),
        sa.Column("title", sa.Text, nullable=True),
        sa.Column("language", sa.String(10), nullable=False, server_default="es"),
        sa.Column("status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("content_hash", sa.String(64), nullable=True),
        sa.Column("char_count", sa.Integer, nullable=True),
        sa.Column("chunk_count", sa.SmallInteger, nullable=True),
        sa.Column("last_indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata", JSONB, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_unique_constraint(
        "uq_document_sources_type_id",
        "document_sources",
        ["source_type", "source_id"],
    )
    op.create_index(
        "ix_document_sources_pgvector_table_status",
        "document_sources",
        ["pgvector_table_name", "status"],
    )
    op.create_index(
        "ix_document_sources_model_status",
        "document_sources",
        ["embedding_model_id", "status"],
    )
    op.create_index(
        "ix_document_sources_metadata_gin",
        "document_sources",
        ["metadata"],
        postgresql_using="gin",
        postgresql_ops={"metadata": "jsonb_path_ops"},
    )

    # ------------------------------------------------------------------
    # document_chunks  (shadow table for hybrid BM25 + vector search)
    # ------------------------------------------------------------------
    op.create_table(
        "document_chunks",
        # VARCHAR PK matches collection table langchain_id — no FK (langchain-managed)
        sa.Column("id", sa.String, primary_key=True),
        sa.Column(
            "document_source_id",
            UUID(as_uuid=True),
            sa.ForeignKey("document_sources.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunk_index", sa.SmallInteger, nullable=False),
        sa.Column("token_count", sa.SmallInteger, nullable=True),
        sa.Column("content_tsv", TSVECTOR, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    # Core FTS index — required for @@ operator
    op.create_index(
        "ix_document_chunks_content_tsv_gin",
        "document_chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )
    # Ordered chunk retrieval and efficient delete-by-source
    op.create_index(
        "ix_document_chunks_source_idx",
        "document_chunks",
        ["document_source_id", "chunk_index"],
    )

    # ------------------------------------------------------------------
    # indexing_queue
    # ------------------------------------------------------------------
    op.create_table(
        "indexing_queue",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "document_source_id",
            UUID(as_uuid=True),
            sa.ForeignKey("document_sources.id"),
            nullable=True,
        ),
        sa.Column("source_type", sa.String(50), nullable=False),
        sa.Column("source_id", sa.String(255), nullable=False),
        sa.Column("operation", sa.String(20), nullable=False, server_default="index"),
        sa.Column("status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("priority", sa.SmallInteger, nullable=False, server_default="0"),
        sa.Column("attempts", sa.SmallInteger, nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.SmallInteger, nullable=False, server_default="3"),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column(
            "scheduled_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    # Partial index covers only pending rows — stays small as jobs complete
    op.create_index(
        "ix_indexing_queue_pending",
        "indexing_queue",
        ["priority", "scheduled_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.create_index(
        "ix_indexing_queue_source",
        "indexing_queue",
        ["source_type", "source_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_indexing_queue_source", table_name="indexing_queue")
    op.drop_index("ix_indexing_queue_pending", table_name="indexing_queue")
    op.drop_table("indexing_queue")

    op.drop_index("ix_document_chunks_source_idx", table_name="document_chunks")
    op.drop_index("ix_document_chunks_content_tsv_gin", table_name="document_chunks")
    op.drop_table("document_chunks")

    op.drop_index("ix_document_sources_metadata_gin", table_name="document_sources")
    op.drop_index("ix_document_sources_model_status", table_name="document_sources")
    op.drop_index(
        "ix_document_sources_pgvector_table_status", table_name="document_sources"
    )
    op.drop_constraint(
        "uq_document_sources_type_id", "document_sources", type_="unique"
    )
    op.drop_table("document_sources")

    op.drop_index("uq_embedding_models_one_active", table_name="embedding_models")
    op.drop_constraint(
        "uq_embedding_models_provider_name", "embedding_models", type_="unique"
    )
    op.drop_table("embedding_models")
