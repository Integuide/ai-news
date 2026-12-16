"""manifold market-swing monitor: markets + snapshots + swings

Revision ID: 0003_manifold
Revises: 0002_review_loop
Create Date: 2026-06-01

Adds the three Manifold tables (``manifold_markets``, ``manifold_snapshots``,
``manifold_swings``) for component 11. As in 0002, the schema is resolved from
the live dialect rather than relying on the connection's schema_translate_map,
so foreign-key targets resolve correctly on both Postgres (``ai_news`` schema)
and SQLite (default schema).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003_manifold"
down_revision: Union[str, None] = "0002_review_loop"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    """ai_news on Postgres, default schema (None) on SQLite."""
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def _ref(table: str, schema: str | None) -> str:
    return f"{table}.id" if schema is None else f"{schema}.{table}.id"


def upgrade() -> None:
    schema = _schema()
    markets_fk = _ref("manifold_markets", schema)
    items_fk = _ref("items", schema)

    op.create_table(
        "manifold_markets",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("manifold_id", sa.String(length=60), nullable=False),
        sa.Column("slug", sa.String(length=300), nullable=True),
        sa.Column("url", sa.String(length=1000), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("outcome_type", sa.String(length=40), nullable=False),
        sa.Column("answers", sa.JSON(), nullable=False),
        sa.Column("group_slugs", sa.JSON(), nullable=False),
        sa.Column("volume", sa.Float(), nullable=True),
        sa.Column("unique_bettor_count", sa.Integer(), nullable=True),
        sa.Column("close_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("is_resolved", sa.Boolean(), nullable=False),
        sa.Column("resolution", sa.String(length=40), nullable=True),
        sa.Column("tracked", sa.Boolean(), nullable=False),
        sa.Column("featured", sa.Boolean(), nullable=False),
        sa.Column("last_polled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_swing_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("manifold_id", name="uq_manifold_markets_manifold_id"),
        schema=schema,
    )
    op.create_index("ix_manifold_markets_tracked", "manifold_markets", ["tracked"], schema=schema)
    op.create_index("ix_manifold_markets_featured", "manifold_markets", ["featured"], schema=schema)

    op.create_table(
        "manifold_snapshots",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("market_id", sa.Uuid(), nullable=False),
        sa.Column("run_date", sa.Date(), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("probability", sa.Float(), nullable=True),
        sa.Column("answer_probs", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["market_id"], [markets_fk], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("market_id", "run_date", name="uq_manifold_snapshots_market_run"),
        schema=schema,
    )
    op.create_index("ix_manifold_snapshots_market_id", "manifold_snapshots", ["market_id"], schema=schema)
    op.create_index("ix_manifold_snapshots_run_date", "manifold_snapshots", ["run_date"], schema=schema)

    op.create_table(
        "manifold_swings",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("market_id", sa.Uuid(), nullable=False),
        sa.Column("run_date", sa.Date(), nullable=False),
        sa.Column("answer_id", sa.String(length=60), nullable=True),
        sa.Column("answer_text", sa.String(length=500), nullable=True),
        sa.Column("prob_before", sa.Float(), nullable=False),
        sa.Column("prob_after", sa.Float(), nullable=False),
        sa.Column("delta", sa.Float(), nullable=False),
        sa.Column("window_days", sa.Integer(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("item_id", sa.Uuid(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["market_id"], [markets_fk], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["item_id"], [items_fk], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "market_id", "run_date", "answer_id", name="uq_manifold_swings_market_run_answer"
        ),
        schema=schema,
    )
    op.create_index("ix_manifold_swings_market_id", "manifold_swings", ["market_id"], schema=schema)
    op.create_index("ix_manifold_swings_run_date", "manifold_swings", ["run_date"], schema=schema)


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_manifold_swings_run_date", table_name="manifold_swings", schema=schema)
    op.drop_index("ix_manifold_swings_market_id", table_name="manifold_swings", schema=schema)
    op.drop_table("manifold_swings", schema=schema)
    op.drop_index("ix_manifold_snapshots_run_date", table_name="manifold_snapshots", schema=schema)
    op.drop_index("ix_manifold_snapshots_market_id", table_name="manifold_snapshots", schema=schema)
    op.drop_table("manifold_snapshots", schema=schema)
    op.drop_index("ix_manifold_markets_featured", table_name="manifold_markets", schema=schema)
    op.drop_index("ix_manifold_markets_tracked", table_name="manifold_markets", schema=schema)
    op.drop_table("manifold_markets", schema=schema)
