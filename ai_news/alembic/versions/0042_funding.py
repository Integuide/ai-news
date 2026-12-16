"""funding_opportunities + funding_leads + issues.funding (Funding and Fellowships)

Revision ID: 0042_funding
Revises: 0041_correction_1119_quick_take
Create Date: 2026-12-07

The digest's noticeboard (docs/funding.md): funding and fellowship
opportunities a reader can apply to, listed in an edition once when first
read and once before they close, and on /grants.

- ``funding_opportunities``: one row per opportunity round, created and
  changed only by a validated read of the organiser's own page
  (``ai_news/funding.py``). Its state is derived, never stored.
- ``funding_leads``: the seen-set of URLs that might describe one, keyed by
  ``url_key`` (unique), with what reading each found.
- ``issues.funding``: the edition's snapshot list (or NULL when it lists
  none), which every surface renders instead of the table.

Additive only: two new tables and one nullable column, so no existing row
changes and nothing needs a backfill. The way back is the downgrade, which
drops them (and every opportunity and lead in them). As in 0002-0041 the
schema is resolved from the live dialect (``ai_news`` on Postgres, default on
SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0042_funding"
down_revision: Union[str, None] = "0041_correction_1119_quick_take"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def _ref(schema: str | None, table: str) -> str:
    return f"{schema}.{table}.id" if schema else f"{table}.id"


def upgrade() -> None:
    schema = _schema()
    op.add_column("issues", sa.Column("funding", sa.JSON(), nullable=True), schema=schema)
    op.create_table(
        "funding_opportunities",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("url", sa.String(2048), nullable=False),
        sa.Column("url_key", sa.String(2048), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("funder", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("note", sa.Text(), nullable=False, server_default=""),
        sa.Column("deadline", sa.Date(), nullable=True),
        sa.Column("deadline_quote", sa.Text(), nullable=True),
        sa.Column("rolling", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_read_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("read_failures", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("announced_issue_id", sa.Uuid(),
                  sa.ForeignKey(_ref(schema, "issues"), ondelete="SET NULL"), nullable=True),
        sa.Column("reminded_issue_id", sa.Uuid(),
                  sa.ForeignKey(_ref(schema, "issues"), ondelete="SET NULL"), nullable=True),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("closed_reason", sa.String(16), nullable=True),
        sa.Column("dismissed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deadline_history", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        schema=schema,
    )
    op.create_index("ix_funding_opportunities_url_key", "funding_opportunities",
                    ["url_key"], schema=schema)
    op.create_index("ix_funding_opportunities_announced", "funding_opportunities",
                    ["announced_issue_id"], schema=schema)
    op.create_table(
        "funding_leads",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("url_key", sa.String(2048), nullable=False),
        sa.Column("url", sa.String(2048), nullable=False),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("outcome", sa.String(20), nullable=False),
        sa.Column("opportunity_id", sa.Uuid(),
                  sa.ForeignKey(_ref(schema, "funding_opportunities"), ondelete="SET NULL"),
                  nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("read_at", sa.DateTime(timezone=True), nullable=True),
        schema=schema,
    )
    op.create_index("ux_funding_leads_url_key", "funding_leads", ["url_key"],
                    unique=True, schema=schema)


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ux_funding_leads_url_key", table_name="funding_leads", schema=schema)
    op.drop_table("funding_leads", schema=schema)
    op.drop_index("ix_funding_opportunities_announced", table_name="funding_opportunities",
                  schema=schema)
    op.drop_index("ix_funding_opportunities_url_key", table_name="funding_opportunities",
                  schema=schema)
    op.drop_table("funding_opportunities", schema=schema)
    op.drop_column("issues", "funding", schema=schema)
