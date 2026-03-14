"""Add feedback_scope and rename langfuse_score_id to ext_score_id

Revision ID: 0006
Revises: 0005
Create Date: 2026-03-13

"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: Union[str, Sequence[str], None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.alter_column("feedback", "langfuse_score_id", new_column_name="ext_score_id")
    op.add_column(
        "feedback",
        sa.Column(
            "feedback_scope",
            sa.String(20),
            nullable=False,
            server_default="message",
        ),
    )
    op.create_check_constraint(
        "ck_feedback_scope",
        "feedback",
        "feedback_scope IN ('message', 'conversation')",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint("ck_feedback_scope", "feedback", type_="check")
    op.drop_column("feedback", "feedback_scope")
    op.alter_column("feedback", "ext_score_id", new_column_name="langfuse_score_id")
