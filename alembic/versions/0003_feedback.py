"""feedback table

Revision ID: 0003
Revises: 0002
Create Date: 2026-02-19

Tables created:
  feedback  — stores user thumbs-up/down ratings on AI responses,
               forwarded to Langfuse for quality dashboards.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

from alembic import op

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "feedback",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("message_id", sa.String(255), nullable=False),
        sa.Column("thread_id", sa.String(255), nullable=False),
        sa.Column("trace_id", sa.String(255), nullable=True),
        sa.Column("score", sa.SmallInteger, nullable=False),
        sa.Column("comment", sa.Text, nullable=True),
        sa.Column("langfuse_score_id", sa.String(255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("score IN (0, 1)", name="ck_feedback_score"),
    )
    op.create_unique_constraint("uq_feedback_message_id", "feedback", ["message_id"])
    op.create_index("ix_feedback_thread_id", "feedback", ["thread_id"])


def downgrade() -> None:
    op.drop_index("ix_feedback_thread_id", table_name="feedback")
    op.drop_constraint("uq_feedback_message_id", "feedback", type_="unique")
    op.drop_table("feedback")
