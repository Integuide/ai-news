"""funding_opportunities: size, length, place and the sentences they came from

Revision ID: 0044_funding_facts
Revises: 0043_comment_notices
Create Date: 2026-12-17

Four nullable columns, nothing else (docs/funding.md, "Size, length and
place"). No backfill here: a row whose ``fact_quotes`` is NULL is read again
on the next scheduled runs (``funding.facts_due``), which fills it from its
own page. The way back is the downgrade, which drops the columns; the code
before this one never reads them. As in 0002-0043 the schema is resolved from
the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0044_funding_facts"
down_revision: Union[str, None] = "0043_comment_notices"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"
COLUMNS = (("size", sa.Text), ("length", sa.Text), ("place", sa.Text), ("fact_quotes", sa.JSON))


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    for name, kind in COLUMNS:
        op.add_column("funding_opportunities", sa.Column(name, kind(), nullable=True),
                      schema=_schema())


def downgrade() -> None:
    for name, _ in reversed(COLUMNS):
        op.drop_column("funding_opportunities", name, schema=_schema())
