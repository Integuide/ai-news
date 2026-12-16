"""review_comments.kind — separate the preview channel from the retro channel

Revision ID: 0029_review_comment_kind
Revises: 0028_item_author_text
Create Date: 2026-09-04

The post-send editor's note is now repliable, and that reply is feedback about
the edition that SHIPPED — for the weekly ``/editorial-retro`` run, never for
the (already sent) edition it hangs off. Both channels store a ``ReviewComment``
against the same issue, so the row needs to say which one it came in on:
finalize must not treat a retro reply as pending edits, the late-reply "NOT
applied" notice must not fire on a channel that is post-send by design, and the
retro export wants them labelled.

Backfill is the server_default: every existing row predates the retro channel
and is therefore a preview reply.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0029_review_comment_kind"
down_revision: Union[str, None] = "0028_item_author_text"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "review_comments",
        sa.Column(
            "kind", sa.String(16), nullable=False, server_default="review",
        ),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("review_comments", "kind", schema=_schema())
