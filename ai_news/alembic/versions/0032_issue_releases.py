"""issues.releases — the "Notable AI Releases" section

Revision ID: 0032_issue_releases
Revises: 0031_goodfire_host
Create Date: 2026-09-22

The digest gains a "Notable AI Releases" section between the news and the
Quick Takes: one standardised line per release in the candidate window — the
model's name linked to its announcement, its launch thread on X, an Artificial
Analysis score and a cached/in/out cost where the editor could read them, and
a one-clause note on why it is notable (frontier-pushing, best open model,
cheapest at its tier). Hidden on a day with no releases; the stories and
cards carry the detail.

Mirrors the Quick Takes (0017) / ICYMI (0030) machinery: a display-only
snapshot LIST on the issue — ``[{"name", "url", "thread_url", "aa_score",
"cost", "kind", "note", "source_name"}, ...]`` — or NULL when the edition
lists none, so the entries never enter the news list, ``item_count`` or
trends. A release any SENT edition listed is never listed again.

Nullable, so existing rows need no backfill. As in 0002-0031 the schema is
resolved from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0032_issue_releases"
down_revision: Union[str, None] = "0031_goodfire_host"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues",
        sa.Column("releases", sa.JSON(), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("issues", "releases", schema=_schema())
