"""issues.revise_note — persist the revise pass's reviewer-facing note.

Revision ID: 0019_issue_revise_note
Revises: 0018_item_engagement
Create Date: 2026-07-16

The revise pass's note ("couldn't retrieve the post — X blocks fetching",
"already ran on <date>") used to be emailed to the reviewer and logged, then
discarded. Persisting it on the issue lets the weekly editorial retro
(``GET /admin/api/retro``) mine recurring blockers — a note the editor keeps
writing is a tooling/prompt defect to fix, not a one-off. Nullable, so
existing rows need no backfill. As in 0002-0018 the schema is resolved from
the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0019_issue_revise_note"
down_revision: Union[str, None] = "0018_item_engagement"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues",
        sa.Column("revise_note", sa.Text(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("issues", "revise_note", schema=_schema())
