"""x ingestion cost ledger: x_ingest_stats

Revision ID: 0004_x_ingest_stats
Revises: 0003_manifold
Create Date: 2026-06-08

Adds ``x_ingest_stats`` — one row per (run_date, X source, post-type) recording
how many posts of each kind (original/reply/quote/retweet) we ingested per
account per day, so the replies/retweets cost can be tracked and tuned per
account. As in 0002/0003 the schema is resolved from the live dialect so the
FK target resolves on both Postgres (``ai_news``) and SQLite (default schema).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0004_x_ingest_stats"
down_revision: Union[str, None] = "0003_manifold"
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
        "x_ingest_stats",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_date", sa.Date(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=True),
        sa.Column("handle", sa.String(length=80), nullable=True),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["source_id"], [_ref("sources", schema)], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_date", "source_id", "kind", name="uq_x_ingest_stats_day_source_kind"),
        schema=schema,
    )
    op.create_index("ix_x_ingest_stats_run_date", "x_ingest_stats", ["run_date"], schema=schema)
    op.create_index("ix_x_ingest_stats_handle", "x_ingest_stats", ["handle"], schema=schema)


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_x_ingest_stats_handle", table_name="x_ingest_stats", schema=schema)
    op.drop_index("ix_x_ingest_stats_run_date", table_name="x_ingest_stats", schema=schema)
    op.drop_table("x_ingest_stats", schema=schema)
