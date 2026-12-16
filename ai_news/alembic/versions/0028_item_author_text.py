"""Item.author: VARCHAR(300) -> TEXT

Revision ID: 0028_item_author_text
Revises: 0027_author_notes_coauthors
Create Date: 2026-08-25

The author-notes step now thanks every co-author on a featured paper
(``AUTHOR_NOTES_MAX_PER_ITEM`` 4 -> 100), but a 300-char byline holds only
the first ~15 names of an arXiv author list — the truncation happened at
ingest, before discovery ever saw the rest. The column becomes unbounded;
ingest still clamps at ``models.ITEM_AUTHOR_MAX_LEN`` (10 000 chars).

Schema resolved from the live dialect as in prior revisions. The downgrade
re-clamps to 300 chars (data over that length is cut, not refused).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0028_item_author_text"
down_revision: Union[str, None] = "0027_author_notes_coauthors"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    with op.batch_alter_table("items", schema=_schema()) as batch:
        batch.alter_column(
            "author", type_=sa.Text(), existing_type=sa.String(300),
            existing_nullable=True,
        )


def downgrade() -> None:
    schema = _schema()
    if op.get_bind().dialect.name != "sqlite":
        op.execute(
            f"UPDATE {SCHEMA}.items SET author = LEFT(author, 300) "
            "WHERE LENGTH(author) > 300"
        )
    with op.batch_alter_table("items", schema=schema) as batch:
        batch.alter_column(
            "author", type_=sa.String(300), existing_type=sa.Text(),
            existing_nullable=True,
        )
