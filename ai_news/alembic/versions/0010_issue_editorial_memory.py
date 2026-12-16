"""issues.draft_snapshot + issues.editorial_memo — cross-day editorial memory

Revision ID: 0010_issue_editorial_memory
Revises: 0009_issue_vibes_lighter_side
Create Date: 2026-06-21

(Re-chained from 0009 → 0010 at merge time: master landed its own 0009
[``0009_issue_vibes_lighter_side``] in parallel — the documented parallel-feature
migration collision. This one now follows it for a single linear head.)

Two nullable columns on ``issues`` that let today's editor learn from yesterday:

- ``draft_snapshot`` (JSON): the assembled issue (subject/intro/ordered items +
  blurbs) captured BEFORE the revise pass overwrites the row in place, so a
  later edition can be shown "what we drafted → the maintainer's reply → what we
  published".
- ``editorial_memo`` (text): the distilled standing-preferences memo active for
  this issue (an audit trail, and so revise reuses the exact memo assembly used).

Both nullable — only populated from the day this ships onward (no back-fill). As
in 0002-0008 the schema is resolved from the live dialect (``ai_news`` on
Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0010_issue_editorial_memory"
down_revision: Union[str, None] = "0009_issue_vibes_lighter_side"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues",
        sa.Column("draft_snapshot", sa.JSON(), nullable=True),
        schema=_schema(),
    )
    op.add_column(
        "issues",
        sa.Column("editorial_memo", sa.Text(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("issues", "editorial_memo", schema=_schema())
    op.drop_column("issues", "draft_snapshot", schema=_schema())
