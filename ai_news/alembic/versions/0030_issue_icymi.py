"""issues.icymi — the "In Case You Missed It" section

Revision ID: 0030_issue_icymi
Revises: 0029_review_comment_kind
Create Date: 2026-09-08

The digest gains an occasional "In Case You Missed It" section between the
Quick Takes and the check-ins: an OLDER piece (a paper, an essay, a report)
whose salience has risen since it was published — cited by today's news,
tipped by the maintainer — and which no edition has ever covered. Empty on
most days; the assembly editor may add at most ``ICYMI_MAX`` entries, the
revise pass can add/drop/re-list on the reviewer's ask.

Mirrors the Quick Takes machinery (0017): a display-only snapshot LIST on the
issue — ``[{"title", "url", "blurb", "blurb_spans", "source_name", "author",
"affiliation", "published"}, ...]`` — or NULL when the edition carries none,
so the entries never enter the news list, ``item_count``, trends, or the
dedup lookback (a covered-before check over items + cards + past ICYMI
entries is the section's own invariant).

Nullable, so existing rows need no backfill. As in 0002-0029 the schema is
resolved from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0030_issue_icymi"
down_revision: Union[str, None] = "0029_review_comment_kind"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues",
        sa.Column("icymi", sa.JSON(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("issues", "icymi", schema=_schema())
