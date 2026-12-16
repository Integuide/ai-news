"""items.source_label — a per-item publisher that overrides the Source name

Revision ID: 0008_item_source_label
Revises: 0007_merge_heads
Create Date: 2026-06-15

The grouped web-search scouts attribute every result to one Source row — so an
item the model found from, say, Alibaba Qwen surfaced as "Chinese AI labs
(Qwen · Kimi · Z.ai · Seed)" in the digest. This nullable column carries the
individual publisher the model reports (and the publication a model-added
assembly/revise item names) so the digest can credit the real source instead of
the grouped name or a bare "web". As in 0002-0006 the schema is resolved from
the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0008_item_source_label"
down_revision: Union[str, None] = "0007_merge_heads"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "items",
        sa.Column("source_label", sa.String(length=200), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("items", "source_label", schema=_schema())
