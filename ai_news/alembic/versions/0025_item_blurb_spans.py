"""items.blurb_spans — a blurb's inline links, pre-split like a check-in note's.

Revision ID: 0025_item_blurb_spans
Revises: 0024_issue_preview_email
Create Date: 2026-08-12

The 2026-08-12 edition shipped raw ``[words](url)`` markdown in two blurbs:
the revise editor wove reviewer-supplied X links into item blurbs with the
one link idiom it knows (the check-in note syntax its own prompt displays),
and blurbs had no link machinery at all — every renderer printed them
verbatim. Blurbs now ride the same parse-time split as check-in notes:
``Item.blurb`` stays the canonical plain text and this column holds the
renderable ``[{"t", "u"?}]`` runs, so rendering stays a pure read and no
stored URL reaches an ``href`` unchecked. Nullable, no backfill (pre-existing
blurbs simply have no inline links). As in 0002-0024 the schema is resolved
from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0025_item_blurb_spans"
down_revision: Union[str, None] = "0024_issue_preview_email"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "items",
        sa.Column("blurb_spans", sa.JSON(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("items", "blurb_spans", schema=_schema())
