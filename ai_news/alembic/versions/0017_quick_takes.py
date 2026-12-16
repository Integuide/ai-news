"""issues.quick_takes + items.quick_take — the Quick Takes shortform section.

Revision ID: 0017_quick_takes
Revises: 0016_item_author_affiliation
Create Date: 2026-07-07

The digest gains a "Quick Takes" section: substantive shortform content
(notable tweets, quotes, one-liner takes) rendered as quote cards between the
news and the closing sections. Mirrors the Lighter-Side machinery (0009), but
multi-item:

- ``items.quick_take`` (bool, NOT NULL default false): set by the scorer for
  shortform-but-substantive items — such items stay candidates even below the
  news threshold, and the assembly editor picks up to a few.
- ``issues.quick_takes`` (JSON, nullable): the display-only snapshot LIST of
  the picked takes — ``[{"title", "url", "quote", "blurb", "source_name",
  "author", "affiliation"}, ...]``, or NULL when none.

Nullable / server-defaulted, so existing rows need no backfill. As in
0002-0016 the schema is resolved from the live dialect (``ai_news`` on
Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0017_quick_takes"
down_revision: Union[str, None] = "0016_item_author_affiliation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    op.add_column(
        "issues",
        sa.Column("quick_takes", sa.JSON(), nullable=True),
        schema=schema,
    )
    op.add_column(
        "items",
        sa.Column("quick_take", sa.Boolean(), nullable=False,
                  server_default=sa.false()),
        schema=schema,
    )


def downgrade() -> None:
    schema = _schema()
    op.drop_column("items", "quick_take", schema=schema)
    op.drop_column("issues", "quick_takes", schema=schema)
