"""human-review loop: review_comments + issue review columns

Revision ID: 0002_review_loop
Revises: 0001_initial
Create Date: 2026-05-31

Adds the ``review_comments`` table and two columns on ``issues``
(``review_sent_at``, ``review_token``) for the human-review loop.

Note: we resolve the schema from the live dialect rather than relying on the
connection's ``schema_translate_map``. That map rewrites CREATE TABLE/INDEX on
SQLite but not ``ALTER TABLE ... ADD COLUMN``, so a hard-coded ``ai_news`` schema
would leak into the ALTER and fail on SQLite. On Postgres this resolves to the
``ai_news`` schema; on SQLite to the default (None).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_review_loop"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    """ai_news on Postgres, default schema (None) on SQLite."""
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    issues_fk = "issues.id" if schema is None else f"{SCHEMA}.issues.id"

    op.add_column(
        "issues",
        sa.Column("review_sent_at", sa.DateTime(timezone=True), nullable=True),
        schema=schema,
    )
    op.add_column(
        "issues",
        sa.Column("review_token", sa.String(length=64), nullable=True),
        schema=schema,
    )
    # Unique among non-null tokens (both engines allow multiple NULLs here).
    op.create_index(
        "ix_issues_review_token", "issues", ["review_token"], unique=True, schema=schema
    )

    op.create_table(
        "review_comments",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("issue_id", sa.Uuid(), nullable=False),
        sa.Column("sender", sa.String(length=320), nullable=True),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("processed", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["issue_id"], [issues_fk], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        schema=schema,
    )
    op.create_index(
        "ix_review_comments_issue_id", "review_comments", ["issue_id"], schema=schema
    )


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_review_comments_issue_id", table_name="review_comments", schema=schema)
    op.drop_table("review_comments", schema=schema)
    op.drop_index("ix_issues_review_token", table_name="issues", schema=schema)
    op.drop_column("issues", "review_token", schema=schema)
    op.drop_column("issues", "review_sent_at", schema=schema)
