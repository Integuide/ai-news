"""llm_usage.web_fetch_requests — count the editor's article reads.

Revision ID: 0023_llm_usage_web_fetch
Revises: 0022_issue_ops_notes
Create Date: 2026-08-05

The web_fetch budget went from 5 (spend-it-sparingly) to 50 (read any
candidate you're deciding on) on 2026-08-05, so "does the editor actually
read the articles?" becomes a question the ledger should answer with data —
the fee-bearing web_search calls were already counted, fetches (free) were
not. Nullable-free additive int with a 0 default, no backfill (counting
starts at deploy, like the ledger itself). As in 0002-0022 the schema is
resolved from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0023_llm_usage_web_fetch"
down_revision: Union[str, None] = "0022_issue_ops_notes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "llm_usage",
        sa.Column("web_fetch_requests", sa.Integer(), nullable=False,
                  server_default="0"),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("llm_usage", "web_fetch_requests", schema=_schema())
