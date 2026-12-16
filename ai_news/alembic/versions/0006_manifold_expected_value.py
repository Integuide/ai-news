"""manifold: numeric markets' expected value + swing kind

Revision ID: 0006_manifold_expected_value
Revises: 0005_subscriber_events
Create Date: 2026-06-09

Adds ``manifold_snapshots.expected_value`` so numeric markets (NUMBER /
MULTI_NUMERIC / DATE) can be tracked by the aggregate estimate over their range
buckets — a swing in a numeric market is a move in this value, not a per-bucket
probability shift. Nullable: binary/multiple-choice snapshots leave it NULL and
keep using ``probability`` / ``answer_probs``.

Also adds ``manifold_swings.kind`` ("probability" | "numeric") so readers can
tell a probability move (prob_before/after are 0–1) from a numeric one (those
columns carry the expected value, so ``delta`` is a value diff, not points).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0006_manifold_expected_value"
down_revision: Union[str, None] = "0005_subscriber_events"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    """ai_news on Postgres, default schema (None) on SQLite."""
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    op.add_column(
        "manifold_snapshots",
        sa.Column("expected_value", sa.Float(), nullable=True),
        schema=schema,
    )
    op.add_column(
        "manifold_swings",
        sa.Column("kind", sa.String(length=20), nullable=False,
                  server_default="probability"),
        schema=schema,
    )


def downgrade() -> None:
    schema = _schema()
    op.drop_column("manifold_swings", "kind", schema=schema)
    op.drop_column("manifold_snapshots", "expected_value", schema=schema)
