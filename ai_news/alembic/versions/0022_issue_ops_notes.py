"""issues.ops_notes — the run's operational-anomaly ledger, per edition.

Revision ID: 0022_issue_ops_notes
Revises: 0021_llm_usage
Create Date: 2026-08-05

The 2026-08-05 review: an X-credit outage silently degraded the reply-link
pre-fetch and the revise editor guessed a wrong explanation — every relevant
failure was a journald WARNING nobody reads until the weekly /check-logs.
``ops_notes`` (JSON list of ``{stage, message, count, at}``, drained from
``ai_news/anomalies.py``) puts the run's anomalies on the issue itself: the
preview email renders them as a reviewer-only OPERATIONAL NOTES block, and the
revise call reads them as trusted context. Nullable, no backfill. As in
0002-0021 the schema is resolved from the live dialect (``ai_news`` on
Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0022_issue_ops_notes"
down_revision: Union[str, None] = "0021_llm_usage"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues",
        sa.Column("ops_notes", sa.JSON(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("issues", "ops_notes", schema=_schema())
