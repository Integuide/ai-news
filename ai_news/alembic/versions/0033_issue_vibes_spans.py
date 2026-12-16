"""issues.vibes_spans — inline links in Claude's Vibes

Revision ID: 0033_issue_vibes_spans
Revises: 0032_issue_releases
Create Date: 2026-09-27

Claude's Vibes gains inline links: the column now nudges its writer toward
connections outside the day's news (another field's idea, who predicted this,
what follows), and a named source the reader can't click is half a citation.
Mirrors the blurb contract (0025): ``Issue.vibes`` stays the canonical plain
text (paragraphs blank-line separated, stanza newlines kept) and this column
holds its pre-split renderable runs — one list of ``{"t", "u"?}`` spans per
paragraph, ``t`` keeping any stanza newlines — so every surface renders links
as a pure read, never parsing markup.

Nullable, so existing rows need no backfill (a link-free column stores NULL
and renders from the plain text). As in 0002-0032 the schema is resolved from
the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0033_issue_vibes_spans"
down_revision: Union[str, None] = "0032_issue_releases"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues",
        sa.Column("vibes_spans", sa.JSON(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("issues", "vibes_spans", schema=_schema())
