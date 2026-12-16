"""items.author_affiliation — the authors' organisation, for the attribution line.

Revision ID: 0016_item_author_affiliation
Revises: 0015_issue_checkins
Create Date: 2026-07-05

The digest's source suffix became "Author, Affiliation via Site" (e.g.
"Grace et al., UK AISI via arXiv"); the scorer extracts the affiliation from
the title/summary when it is evident, else NULL. As in 0002-0015 the schema is
resolved from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0016_item_author_affiliation"
down_revision: Union[str, None] = "0015_issue_checkins"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "items",
        sa.Column("author_affiliation", sa.String(length=200), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("items", "author_affiliation", schema=_schema())
