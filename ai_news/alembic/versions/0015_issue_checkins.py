"""issues.checkins — the retrospective "30 Days On" / "Six Months On" sections

Revision ID: 0015_issue_checkins
Revises: 0014_tips
Create Date: 2026-07-03

Adds ``issues.checkins`` (JSON, nullable): for each configured lookback (30 and
183 days by default) that resolved to a past sent edition, a short model-written
"what has happened since" note plus follow-up links —
``[{"kind", "label", "target_issue_id", "target_run_date", "text",
"links": [{"title", "url"}]}]``. NULL means no sections (a young archive, the
feature disabled, or the best-effort generation step failed), so existing rows
need no backfill. Renumbered 0013→0015 at the master merge (0013_resubscribe_confirm
and 0014_tips landed first — the documented fan-out migration reconciliation).
As in 0002-0014 the schema is resolved from the live dialect
(``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0015_issue_checkins"
down_revision: Union[str, None] = "0014_tips"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues", sa.Column("checkins", sa.JSON(), nullable=True), schema=_schema()
    )


def downgrade() -> None:
    op.drop_column("issues", "checkins", schema=_schema())
