"""mcp_event_subscriptions — MCP Events (ChatGPT plugin) subscriptions

Revision ID: 0034_mcp_event_subscriptions
Revises: 0033_issue_vibes_spans
Create Date: 2026-10-02

The public MCP endpoint (``/mcp``) lets ChatGPT subscribe to an
``edition.published`` event: it hands us a callback URL and a Standard
Webhooks signing secret, and we POST a signed event there each time an
edition is published (``ai_news/mcp_events.py``). One row per subscription,
keyed by a deterministic ``subscription_key`` so a refresh updates its row.

A new table only — nothing to backfill. As in 0002-0033 the schema is
resolved from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0034_mcp_event_subscriptions"
down_revision: Union[str, None] = "0033_issue_vibes_spans"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    op.create_table(
        "mcp_event_subscriptions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("subscription_key", sa.String(80), nullable=False),
        sa.Column("event_name", sa.String(64), nullable=False),
        sa.Column("arguments", sa.JSON(), nullable=False),
        sa.Column("callback_url", sa.Text(), nullable=False),
        sa.Column("callback_site", sa.String(255), nullable=False),
        sa.Column("secret", sa.Text(), nullable=False),
        sa.Column("previous_secret", sa.Text(), nullable=True),
        sa.Column("secret_rotated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("refreshed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("delivered_through", sa.DateTime(timezone=True), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("failed_editions", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_status", sa.String(32), nullable=True),
        sa.Column("last_delivered_at", sa.DateTime(timezone=True), nullable=True),
        schema=schema,
    )
    op.create_index(
        "ix_mcp_event_subscriptions_key", "mcp_event_subscriptions",
        ["subscription_key"], unique=True, schema=schema,
    )
    op.create_index(
        "ix_mcp_event_subscriptions_expires_at", "mcp_event_subscriptions",
        ["expires_at"], schema=schema,
    )
    op.create_index(
        "ix_mcp_event_subscriptions_callback_site", "mcp_event_subscriptions",
        ["callback_site"], schema=schema,
    )


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_mcp_event_subscriptions_callback_site",
                  table_name="mcp_event_subscriptions", schema=schema)
    op.drop_index("ix_mcp_event_subscriptions_expires_at",
                  table_name="mcp_event_subscriptions", schema=schema)
    op.drop_index("ix_mcp_event_subscriptions_key",
                  table_name="mcp_event_subscriptions", schema=schema)
    op.drop_table("mcp_event_subscriptions", schema=schema)
