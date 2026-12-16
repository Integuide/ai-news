"""issues.preview_email — the preview text exactly as the reviewer got it.

Revision ID: 0024_issue_preview_email
Revises: 0023_llm_usage_web_fetch
Create Date: 2026-08-11

The 2026-08-11 review: the maintainer's reply referenced posts they'd read in
the preview's appendices, but the revise pass sees only its own re-derived
pools — it had no view of the email the reply was written against. This
column snapshots the preview's text part at send time (reply token scrubbed);
``apply_feedback`` feeds it to the revise prompt as a fenced block so the
editor reads the same page as the reviewer. Nullable, no backfill. As in
0002-0023 the schema is resolved from the live dialect (``ai_news`` on
Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0024_issue_preview_email"
down_revision: Union[str, None] = "0023_llm_usage_web_fetch"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues",
        sa.Column("preview_email", sa.Text(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("issues", "preview_email", schema=_schema())
