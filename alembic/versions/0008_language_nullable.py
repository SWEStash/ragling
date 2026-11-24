"""Make language nullable on document_sources and indexing_queue

Revision ID: 0008
Revises: 0007
Create Date: 2026-07-05

"""

from collections.abc import Sequence

from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "document_sources",
        "language",
        nullable=True,
        server_default=None,
    )
    op.alter_column(
        "indexing_queue",
        "language",
        nullable=True,
        server_default=None,
    )


def downgrade() -> None:
    op.alter_column(
        "document_sources",
        "language",
        nullable=False,
        server_default="es",
    )
    op.alter_column(
        "indexing_queue",
        "language",
        nullable=False,
        server_default="es",
    )
