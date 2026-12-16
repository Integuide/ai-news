"""initial ai_news schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-05-31

Creates the ai_news tables (subscribers, sources, source_cursors, issues,
items, contact_messages) in the ``ai_news`` schema. On SQLite the schema is
translated away by env.py.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def upgrade() -> None:
    op.create_table(
        "sources",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("key", sa.String(length=80), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("type", sa.String(length=40), nullable=False),
        sa.Column("url", sa.String(length=1000), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("key", name="uq_sources_key"),
        schema=SCHEMA,
    )

    op.create_table(
        "source_cursors",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_item_key", sa.String(length=1000), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["source_id"], [f"{SCHEMA}.sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source_id", name="uq_source_cursors_source_id"),
        schema=SCHEMA,
    )

    op.create_table(
        "issues",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_date", sa.Date(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("subject", sa.Text(), nullable=True),
        sa.Column("intro", sa.Text(), nullable=True),
        sa.Column("item_count", sa.Integer(), nullable=False),
        sa.Column("recipient_count", sa.Integer(), nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        schema=SCHEMA,
    )
    op.create_index("ix_issues_run_date", "issues", ["run_date"], schema=SCHEMA)
    op.create_index("ix_issues_status", "issues", ["status"], schema=SCHEMA)

    op.create_table(
        "items",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=True),
        sa.Column("external_id", sa.String(length=500), nullable=True),
        sa.Column("url", sa.String(length=1000), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("author", sa.String(length=300), nullable=True),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("fetched_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("relevance_score", sa.Integer(), nullable=True),
        sa.Column("relevance_reason", sa.Text(), nullable=True),
        sa.Column("categories", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("issue_id", sa.Uuid(), nullable=True),
        sa.Column("position", sa.Integer(), nullable=True),
        sa.Column("blurb", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["source_id"], [f"{SCHEMA}.sources.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["issue_id"], [f"{SCHEMA}.issues.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("url", name="uq_items_url"),
        schema=SCHEMA,
    )
    op.create_index("ix_items_status", "items", ["status"], schema=SCHEMA)
    op.create_index("ix_items_published_at", "items", ["published_at"], schema=SCHEMA)
    op.create_index("ix_items_issue_id", "items", ["issue_id"], schema=SCHEMA)

    op.create_table(
        "subscribers",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("email_normalized", sa.String(length=320), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("unsubscribe_token", sa.String(length=64), nullable=False),
        sa.Column("signup_source", sa.String(length=64), nullable=True),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("unsubscribed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("email", name="uq_subscribers_email"),
        sa.UniqueConstraint("unsubscribe_token"),
        schema=SCHEMA,
    )
    op.create_index("ix_subscribers_email_normalized", "subscribers", ["email_normalized"], schema=SCHEMA)
    op.create_index("ix_subscribers_status", "subscribers", ["status"], schema=SCHEMA)

    op.create_table(
        "contact_messages",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=True),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(length=30), nullable=False),
        sa.Column("handled", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        schema=SCHEMA,
    )
    op.create_index("ix_contact_messages_created_at", "contact_messages", ["created_at"], schema=SCHEMA)


def downgrade() -> None:
    op.drop_index("ix_contact_messages_created_at", table_name="contact_messages", schema=SCHEMA)
    op.drop_table("contact_messages", schema=SCHEMA)
    op.drop_index("ix_subscribers_status", table_name="subscribers", schema=SCHEMA)
    op.drop_index("ix_subscribers_email_normalized", table_name="subscribers", schema=SCHEMA)
    op.drop_table("subscribers", schema=SCHEMA)
    op.drop_index("ix_items_issue_id", table_name="items", schema=SCHEMA)
    op.drop_index("ix_items_published_at", table_name="items", schema=SCHEMA)
    op.drop_index("ix_items_status", table_name="items", schema=SCHEMA)
    op.drop_table("items", schema=SCHEMA)
    op.drop_index("ix_issues_status", table_name="issues", schema=SCHEMA)
    op.drop_index("ix_issues_run_date", table_name="issues", schema=SCHEMA)
    op.drop_table("issues", schema=SCHEMA)
    op.drop_table("source_cursors", schema=SCHEMA)
    op.drop_table("sources", schema=SCHEMA)
