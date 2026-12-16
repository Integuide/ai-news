"""subscriber lifecycle event log: subscriber_events

Revision ID: 0005_subscriber_events
Revises: 0004_x_ingest_stats
Create Date: 2026-06-08

Adds ``subscriber_events`` — the append-only demand-side history (subscribed /
resubscribed / unsubscribed / bounced / complained), so growth, churn, and
tenure are computable (the current-state columns on ``subscribers`` can't
reconstruct them). As in 0002-0004 the schema is resolved from the live dialect
so the FK target resolves on both Postgres (``ai_news``) and SQLite (default).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0005_subscriber_events"
down_revision: Union[str, None] = "0004_x_ingest_stats"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def _ref(table: str, schema: str | None) -> str:
    return f"{table}.id" if schema is None else f"{schema}.{table}.id"


def upgrade() -> None:
    schema = _schema()
    op.create_table(
        "subscriber_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("subscriber_id", sa.Uuid(), nullable=True),
        sa.Column("event", sa.String(length=20), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=True),
        sa.Column("meta", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["subscriber_id"], [_ref("subscribers", schema)], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        schema=schema,
    )
    op.create_index("ix_subscriber_events_subscriber_id", "subscriber_events", ["subscriber_id"], schema=schema)
    op.create_index("ix_subscriber_events_event", "subscriber_events", ["event"], schema=schema)
    op.create_index("ix_subscriber_events_created_at", "subscriber_events", ["created_at"], schema=schema)


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_subscriber_events_created_at", table_name="subscriber_events", schema=schema)
    op.drop_index("ix_subscriber_events_event", table_name="subscriber_events", schema=schema)
    op.drop_index("ix_subscriber_events_subscriber_id", table_name="subscriber_events", schema=schema)
    op.drop_table("subscriber_events", schema=schema)
