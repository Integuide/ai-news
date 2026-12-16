"""issues.vibes + issues.lighter_side — Claude's Vibes column and the Lighter Side item

Revision ID: 0009_issue_vibes_lighter_side
Revises: 0008_item_source_label
Create Date: 2026-06-16

Adds the two closing-section columns plus the scorer's Lighter-Side flag:

- ``issues.vibes`` (text, nullable): Claude's Vibes — the short first-person
  editorial the assembly pass writes reflecting on the whole day (incl. the
  stories it didn't pick).
- ``issues.lighter_side`` (JSON, nullable): a display-only snapshot of the one
  fun/charming pool item the editor picked to close the digest —
  ``{"title", "url", "blurb", "source_name"}``, or NULL when none was flagged.
- ``items.lighter_side`` (bool, NOT NULL default false): set by the scorer to
  mark a fun-but-not-newsworthy item (a tweet, a demo, an AI Village moment) as
  Lighter-Side material — such items stay candidates even below the news
  threshold, and the assembly editor picks one.

The issue columns are nullable and the item flag has a server default, so
existing rows need no backfill. As in 0002-0008 the schema is resolved from the
live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0009_issue_vibes_lighter_side"
down_revision: Union[str, None] = "0008_item_source_label"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    op.add_column("issues", sa.Column("vibes", sa.Text(), nullable=True), schema=schema)
    op.add_column(
        "issues",
        sa.Column("lighter_side", sa.JSON(), nullable=True),
        schema=schema,
    )
    op.add_column(
        "items",
        sa.Column("lighter_side", sa.Boolean(), nullable=False,
                  server_default=sa.false()),
        schema=schema,
    )


def downgrade() -> None:
    schema = _schema()
    op.drop_column("items", "lighter_side", schema=schema)
    op.drop_column("issues", "lighter_side", schema=schema)
    op.drop_column("issues", "vibes", schema=schema)
