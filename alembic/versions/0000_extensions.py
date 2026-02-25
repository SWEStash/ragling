"""Enable pgvector extension

Revision ID: 0000
Revises:
Create Date: 2026-02-19

Enables the pgvector extension so that VECTOR column types and similarity
search operators are available.  Must run before any other migration that
creates tables with VECTOR columns or before the first app startup (which
lets langchain_postgres create its own tables via create_all).
"""

from typing import Sequence, Union

from alembic import op

revision: str = "0000"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS vector")
