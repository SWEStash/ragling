"""Content API: stored inputs, one row per document, one running job per document

Revision ID: 0010
Revises: 0009
Create Date: 2026-10-16

What has to be indexed is stored in ``document_sources.inputs``. Two columns are no
longer used and go away: ``document_sources.source_url`` and
``indexing_queue.priority``.

A document is identified by (source_type, source_id) alone. Language stops being
part of the key: it is a property of the content, and the previous three-column
constraint did not cover rows with a NULL language. The upgrade stops if
duplicates exist rather than choosing which one to drop.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0010"
down_revision: Union[str, Sequence[str], None] = "0009"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "document_sources",
        sa.Column(
            "inputs",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.drop_constraint("uq_document_sources_type_id_lang", "document_sources")
    op.create_unique_constraint(
        "uq_document_sources_type_id", "document_sources", ["source_type", "source_id"]
    )
    op.drop_index("ix_indexing_queue_source", table_name="indexing_queue")
    op.drop_column("indexing_queue", "language")
    op.create_index(
        "ix_indexing_queue_source", "indexing_queue", ["source_type", "source_id"]
    )
    op.create_index(
        "uq_indexing_queue_one_processing",
        "indexing_queue",
        ["source_type", "source_id"],
        unique=True,
        postgresql_where=sa.text("status = 'processing'"),
    )
    op.drop_column("document_sources", "source_url")
    op.drop_index("ix_indexing_queue_pending", table_name="indexing_queue")
    op.drop_column("indexing_queue", "priority")
    op.create_index(
        "ix_indexing_queue_pending",
        "indexing_queue",
        ["scheduled_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )


def downgrade() -> None:
    op.drop_index("ix_indexing_queue_pending", table_name="indexing_queue")
    op.add_column(
        "indexing_queue",
        sa.Column("priority", sa.SmallInteger(), nullable=False, server_default="0"),
    )
    op.create_index(
        "ix_indexing_queue_pending",
        "indexing_queue",
        ["priority", "scheduled_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.add_column("document_sources", sa.Column("source_url", sa.Text(), nullable=True))
    op.drop_index("uq_indexing_queue_one_processing", table_name="indexing_queue")
    op.drop_index("ix_indexing_queue_source", table_name="indexing_queue")
    op.add_column("indexing_queue", sa.Column("language", sa.String(10), nullable=True))
    op.create_index(
        "ix_indexing_queue_source",
        "indexing_queue",
        ["source_type", "source_id", "language"],
    )
    op.drop_constraint("uq_document_sources_type_id", "document_sources")
    op.create_unique_constraint(
        "uq_document_sources_type_id_lang",
        "document_sources",
        ["source_type", "source_id", "language"],
    )
    op.drop_column("document_sources", "inputs")
