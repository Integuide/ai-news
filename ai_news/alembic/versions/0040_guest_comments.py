"""comments.guest_name, and author_id nullable (comments from non-subscribers)

Revision ID: 0040_guest_comments
Revises: 0039_comment_spam_check
Create Date: 2026-11-24

A reader who isn't a subscriber may comment with a name and nothing else
(``ai_news/comments.py`` ``post_guest_comment``). Their comment has no author
row: ``author_id`` is NULL and ``guest_name`` holds the name; a CHECK keeps
exactly one of the two. Additive for every existing row (each has an author).
The downgrade deletes guest comments first, since they can't satisfy the
NOT NULL that comes back: that loses them, and only them.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0040_guest_comments"
down_revision: Union[str, None] = "0039_comment_spam_check"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"
CHECK = "ck_comments_author_or_guest"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    with op.batch_alter_table("comments", schema=schema) as batch:
        batch.add_column(sa.Column("guest_name", sa.String(80), nullable=True))
        batch.alter_column("author_id", existing_type=sa.Uuid(), nullable=True)
        batch.create_check_constraint(CHECK, "(author_id IS NULL) <> (guest_name IS NULL)")


def downgrade() -> None:
    schema = _schema()
    table = f"{schema}.comments" if schema else "comments"
    op.execute(f"DELETE FROM {table} WHERE author_id IS NULL")
    with op.batch_alter_table("comments", schema=schema) as batch:
        batch.drop_constraint(CHECK, type_="check")
        batch.alter_column("author_id", existing_type=sa.Uuid(), nullable=False)
        batch.drop_column("guest_name")
