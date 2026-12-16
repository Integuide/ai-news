"""LLM cost ledger: llm_usage

Revision ID: 0021_llm_usage
Revises: 0020_item_roundup_extracted
Create Date: 2026-07-29

Adds ``llm_usage`` — one row per Anthropic API response, tagged with the
pipeline stage (scoring / assembly / revise / checkin / scout / tips /
roundups / manifold / editorial_memo / research), the model that actually ran
(post-failover), token counts by category (input / output / cache read /
cache write), the web-search request count (billed per search on top of
tokens), the batch flag (50% token discount), and the USD cost computed at
record time from ``ai_news.llm.pricing``. Powers the /admin Costs dashboard
(daily / weekly / monthly, by feature). As in prior revisions the schema is
resolved from the live dialect so the table lands in ``ai_news`` on Postgres
and the default schema on SQLite.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0021_llm_usage"
down_revision: Union[str, None] = "0020_item_roundup_extracted"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    op.create_table(
        "llm_usage",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_date", sa.Date(), nullable=False),
        sa.Column("stage", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=80), nullable=False),
        sa.Column("batch", sa.Boolean(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("cache_read_tokens", sa.Integer(), nullable=False),
        sa.Column("cache_write_tokens", sa.Integer(), nullable=False),
        sa.Column("web_search_requests", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        schema=schema,
    )
    op.create_index("ix_llm_usage_run_date", "llm_usage", ["run_date"], schema=schema)
    op.create_index("ix_llm_usage_stage", "llm_usage", ["stage"], schema=schema)


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_llm_usage_stage", table_name="llm_usage", schema=schema)
    op.drop_index("ix_llm_usage_run_date", table_name="llm_usage", schema=schema)
    op.drop_table("llm_usage", schema=schema)
