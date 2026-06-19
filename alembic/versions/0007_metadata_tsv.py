"""Add metadata_tsv on document_sources and unaccent extension

Revision ID: 0007
Revises: 0006
Create Date: 2026-06-19

"""

from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: Union[str, Sequence[str], None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE EXTENSION IF NOT EXISTS unaccent")
    op.add_column(
        "document_sources",
        sa.Column("metadata_tsv", postgresql.TSVECTOR(), nullable=True),
    )
    op.create_index(
        "ix_document_sources_metadata_tsv",
        "document_sources",
        ["metadata_tsv"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_document_sources_metadata_tsv", table_name="document_sources")
    op.drop_column("document_sources", "metadata_tsv")
    # leave unaccent extension in place — harmless if other consumers exist
