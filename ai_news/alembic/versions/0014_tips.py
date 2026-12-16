"""tip_submissions table + items.maintainer_pick — the maintainer tips channel

Revision ID: 0014_tips
Revises: 0013_resubscribe_confirm
Create Date: 2026-07-03

Backs the "forward a link to the tips address" channel:

- ``tip_submissions``: raw inbound tip emails stored by the tips webhook
  (sender/subject/body), consumed by the daily pipeline's tips step
  (``consumed_at`` is the idempotence watermark; ``result`` records what the
  extraction produced).
- ``items.maintainer_pick`` (bool, non-null, default False): marks an item the
  maintainer submitted directly — pre-scored high so the generic scorer can't
  bin it, and flagged to the assembly editor as a strong inclusion default.

``maintainer_pick`` is added non-null with ``server_default=sa.false()`` so
existing rows back-fill to False (mirrors 0009/0011). As in 0002-0013 the
schema is resolved from the live dialect (``ai_news`` on Postgres, default on
SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0014_tips"
down_revision: Union[str, None] = "0013_resubscribe_confirm"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.create_table(
        "tip_submissions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("sender", sa.String(length=320), nullable=True),
        sa.Column("subject", sa.String(length=500), nullable=True),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True),
                  server_default=sa.func.now(), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        schema=_schema(),
    )
    op.create_index(
        "ix_tip_submissions_consumed_at",
        "tip_submissions",
        ["consumed_at"],
        schema=_schema(),
    )
    op.add_column(
        "items",
        sa.Column("maintainer_pick", sa.Boolean(), nullable=False,
                  server_default=sa.false()),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("items", "maintainer_pick", schema=_schema())
    op.drop_index(
        "ix_tip_submissions_consumed_at", table_name="tip_submissions", schema=_schema()
    )
    op.drop_table("tip_submissions", schema=_schema())
