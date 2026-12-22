"""issues.release_updates: what an edition adds to a past release on /releases

Revision ID: 0045_release_updates
Revises: 0044_funding_facts
Create Date: 2026-12-20

One nullable JSON column, nothing else (docs/editorial.md, "Updates to a
past release"). An edition that adds nothing leaves it NULL, as every edition
before this one does. The way back is the downgrade, which drops the column;
the code before this one never reads it. As in 0002-0044 the schema is
resolved from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0045_release_updates"
down_revision: Union[str, None] = "0044_funding_facts"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column("issues", sa.Column("release_updates", sa.JSON(), nullable=True),
                  schema=_schema())


def downgrade() -> None:
    op.drop_column("issues", "release_updates", schema=_schema())
