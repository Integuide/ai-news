"""comments.spam_verdict + spam_checked_at (the spam check on each new comment)

Revision ID: 0039_comment_spam_check
Revises: 0038_comments
Create Date: 2026-11-23

After a comment is posted, a small model answers "is this obvious spam?"
(``ai_news/comments.py`` ``check_spam``); a yes hides it. These two nullable
columns keep the answer and when it came, so the ops panel can say "hidden by
the spam check" or "not checked". Additive only; the downgrade drops both.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0039_comment_spam_check"
down_revision: Union[str, None] = "0038_comments"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    op.add_column("comments", sa.Column("spam_verdict", sa.String(16), nullable=True),
                  schema=schema)
    op.add_column("comments", sa.Column("spam_checked_at", sa.DateTime(timezone=True),
                                        nullable=True), schema=schema)
    # Comments from before the check existed were never checked: say so,
    # rather than show them as pending for ever.
    table = f"{schema}.comments" if schema else "comments"
    op.execute(f"UPDATE {table} SET spam_verdict = 'unchecked' WHERE spam_verdict IS NULL")


def downgrade() -> None:
    schema = _schema()
    op.drop_column("comments", "spam_checked_at", schema=schema)
    op.drop_column("comments", "spam_verdict", schema=schema)
