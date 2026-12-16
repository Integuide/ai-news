"""items.roundup_extracted_at — roundup-explosion watermark.

Revision ID: 0020_item_roundup_extracted
Revises: 0019_issue_revise_note
Create Date: 2026-07-18

Roundup newsletters (Transformer Weekly, Import AI, Good Ancestors) used to
enter the pipeline as ONE item per issue, so the digest could only consider
the roundup as a whole. The roundup-explosion stage
(``ai_news/pipeline/roundups.py``) now unpacks each issue into its individual
stories as ordinary candidates; this stamp records that an issue has been
unpacked (NULL = not yet, so a failed extraction retries next run). Nullable,
no backfill — pre-existing issues simply age out of the candidate window. As
in 0002-0019 the schema is resolved from the live dialect (``ai_news`` on
Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0020_item_roundup_extracted"
down_revision: Union[str, None] = "0019_issue_revise_note"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "items",
        sa.Column("roundup_extracted_at", sa.DateTime(timezone=True), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("items", "roundup_extracted_at", schema=_schema())
