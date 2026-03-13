"""Locale (language) support for indexing pipeline

Revision ID: 0005
Revises: 0004
Create Date: 2026-03-11

"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: Union[str, Sequence[str], None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 1. Add language column to indexing_queue
    op.add_column(
        "indexing_queue",
        sa.Column("language", sa.String(10), nullable=False, server_default="es"),
    )

    # 2. Drop old deduplication index on (source_type, source_id),
    #    recreate on (source_type, source_id, language)
    op.drop_index("ix_indexing_queue_source", table_name="indexing_queue")
    op.create_index(
        "ix_indexing_queue_source",
        "indexing_queue",
        ["source_type", "source_id", "language"],
    )

    # 3. Drop old unique constraint on document_sources (source_type, source_id)
    op.drop_constraint(
        "uq_document_sources_type_id", "document_sources", type_="unique"
    )

    # 4. Recreate with language included
    op.create_unique_constraint(
        "uq_document_sources_type_id_lang",
        "document_sources",
        ["source_type", "source_id", "language"],
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        "uq_document_sources_type_id_lang", "document_sources", type_="unique"
    )
    op.create_unique_constraint(
        "uq_document_sources_type_id",
        "document_sources",
        ["source_type", "source_id"],
    )

    op.drop_index("ix_indexing_queue_source", table_name="indexing_queue")
    op.create_index(
        "ix_indexing_queue_source",
        "indexing_queue",
        ["source_type", "source_id"],
    )

    op.drop_column("indexing_queue", "language")
