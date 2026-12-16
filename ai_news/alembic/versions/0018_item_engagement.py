"""items.engagement — reception/traction signals for the importance judgement.

Revision ID: 0018_item_engagement
Revises: 0017_quick_takes
Create Date: 2026-07-11

Evidence of how a story is being received, captured where the pipeline already
sees it and fed (whitelisted + int-clamped) into the scoring and assembly
prompts: HN points/comments, X likes/reposts, LessWrong / Alignment Forum
karma, arXiv citation counts, Manifold bettors/liquidity, and the
``corroborated_by`` list of other source keys whose fetch returned the same
URL (ingest's URL-dedup records the duplicate instead of discarding the
signal). Schemaless JSON like ``categories`` — adding a key needs no
migration. Nullable, so existing rows need no backfill. As in 0002-0017 the
schema is resolved from the live dialect (``ai_news`` on Postgres, default on
SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0018_item_engagement"
down_revision: Union[str, None] = "0017_quick_takes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "items",
        sa.Column("engagement", sa.JSON(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("items", "engagement", schema=_schema())
