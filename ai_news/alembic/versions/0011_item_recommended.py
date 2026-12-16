"""items.recommended — editor's "you should read this" flag

Revision ID: 0011_item_recommended
Revises: 0010_issue_editorial_memory
Create Date: 2026-06-22

One non-null boolean column on ``items``:

- ``recommended`` (bool, default False): the assembly/revise editor's
  "recommended reading" flag, independent of the item's position. Rendered as a
  **bold** headline (HTML email) or a "[Recommended]" label (plain text +
  archive). Most days it is False for every item, occasionally a few are flagged.

Added non-null with ``server_default=sa.false()`` so existing rows back-fill to
False (mirrors how ``items.lighter_side`` was added in 0009). As in 0002-0010
the schema is resolved from the live dialect (``ai_news`` on Postgres, default
on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0011_item_recommended"
down_revision: Union[str, None] = "0010_issue_editorial_memory"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "items",
        sa.Column("recommended", sa.Boolean(), nullable=False,
                  server_default=sa.false()),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("items", "recommended", schema=_schema())
