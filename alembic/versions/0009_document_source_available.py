"""Add available flag on document_sources (CMS `available` mirror)

Revision ID: 0009
Revises: 0008
Create Date: 2026-09-09

Content deactivated in the CMS (`content.available = false`) must stop being
retrieved by the assistant while its chunks and vectors stay in place, so that
re-activating it is a plain re-index rather than a re-ingest from scratch.

This is deliberately a column of its own rather than a new `status` value:
`status` tracks *pipeline* state (pending | indexed | stale | archived | error)
while availability is *editorial* state. Overloading `status` would destroy the
pipeline signal on disable and make "unavailable AND error" inexpressible.

The partial index backs the retrieval-side filter, which always pairs the
availability predicate with the collection guard.

"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0009"
down_revision: Union[str, Sequence[str], None] = "0008"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "document_sources",
        sa.Column(
            "available",
            sa.Boolean(),
            nullable=False,
            server_default=sa.true(),
        ),
    )
    op.create_index(
        "ix_document_sources_available",
        "document_sources",
        ["pgvector_table_name"],
        postgresql_where=sa.text("available"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_document_sources_available", table_name="document_sources")
    op.drop_column("document_sources", "available")
