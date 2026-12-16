"""issues.corrections + review_comments.attempts (corrections to sent editions)

Revision ID: 0036_issue_corrections
Revises: 0035_live_edition_unique
Create Date: 2026-11-11

The correction channel (``ai_news/pipeline/corrections.py``): a maintainer
reply beginning "Correction:" on an edition that is already SENT changes the
archive copy, and readers see a dated note saying so.

- ``issues.corrections``: an append-only JSON list, one entry per applied
  correction (when, the note readers see, the request, and the before/after of
  every change, which is the audit trail). NULL on an edition never corrected.
- ``review_comments.attempts``: how many editor calls a correction reply has
  claimed. Counted and committed before each call, so a request that keeps
  failing stops after two instead of spending one call per finalize tick.

Additive only: both columns are new, the first nullable and the second
defaulted, so rows written before this migration read as "never corrected,
never attempted". ``review_comments.kind`` gains the value ``correction``,
which fits its existing ``String(16)``. As in 0002-0035 the schema is
resolved from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0036_issue_corrections"
down_revision: Union[str, None] = "0035_live_edition_unique"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    op.add_column("issues", sa.Column("corrections", sa.JSON(), nullable=True), schema=schema)
    op.add_column(
        "review_comments",
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        schema=schema,
    )


def downgrade() -> None:
    schema = _schema()
    op.drop_column("review_comments", "attempts", schema=schema)
    op.drop_column("issues", "corrections", schema=schema)
