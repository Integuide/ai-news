"""comment_authors + comments (reader comments on each edition)

Revision ID: 0038_comments
Revises: 0037_audio_episodes
Create Date: 2026-11-23

Subscribers can comment on an edition's archive page through a signed link in
their own morning email (``ai_news/comments.py``). ``comment_authors`` holds
one row per subscriber who has commented (the display name they chose, its
folded ``name_key`` for uniqueness, a block stamp); ``comments`` holds the
comments themselves (plain text, the optional story it is about, a hide
stamp). Both cascade from the subscriber row, so deleting a subscriber
deletes their name and comments.

Additive only: two new tables, no existing row changes. The way back is the
downgrade, which drops both (and every comment in them). As in 0002-0037 the
schema is resolved from the live dialect (``ai_news`` on Postgres, default on
SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0038_comments"
down_revision: Union[str, None] = "0037_audio_episodes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def _ref(schema: str | None, table: str) -> str:
    return f"{schema}.{table}.id" if schema else f"{table}.id"


def upgrade() -> None:
    schema = _schema()
    op.create_table(
        "comment_authors",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("subscriber_id", sa.Uuid(),
                  sa.ForeignKey(_ref(schema, "subscribers"), ondelete="CASCADE"),
                  nullable=False),
        sa.Column("display_name", sa.String(40), nullable=False),
        sa.Column("name_key", sa.String(80), nullable=False),
        sa.Column("blocked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        schema=schema,
    )
    op.create_index("ux_comment_authors_subscriber_id", "comment_authors",
                    ["subscriber_id"], unique=True, schema=schema)
    op.create_index("ux_comment_authors_name_key", "comment_authors",
                    ["name_key"], unique=True, schema=schema)
    op.create_table(
        "comments",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("issue_id", sa.Uuid(),
                  sa.ForeignKey(_ref(schema, "issues"), ondelete="CASCADE"),
                  nullable=False),
        sa.Column("author_id", sa.Uuid(),
                  sa.ForeignKey(_ref(schema, "comment_authors"), ondelete="CASCADE"),
                  nullable=False),
        sa.Column("item_id", sa.Uuid(),
                  sa.ForeignKey(_ref(schema, "items"), ondelete="SET NULL"),
                  nullable=True),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("hidden_at", sa.DateTime(timezone=True), nullable=True),
        schema=schema,
    )
    op.create_index("ix_comments_issue_created", "comments",
                    ["issue_id", "created_at"], schema=schema)
    op.create_index("ix_comments_author_created", "comments",
                    ["author_id", "created_at"], schema=schema)
    op.create_index("ix_comments_created_at", "comments", ["created_at"], schema=schema)


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_comments_created_at", table_name="comments", schema=schema)
    op.drop_index("ix_comments_author_created", table_name="comments", schema=schema)
    op.drop_index("ix_comments_issue_created", table_name="comments", schema=schema)
    op.drop_table("comments", schema=schema)
    op.drop_index("ux_comment_authors_name_key", table_name="comment_authors", schema=schema)
    op.drop_index("ux_comment_authors_subscriber_id", table_name="comment_authors",
                  schema=schema)
    op.drop_table("comment_authors", schema=schema)
