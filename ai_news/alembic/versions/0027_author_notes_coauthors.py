"""Author notes: one note per co-author, HTML part, the approval reply kept

Revision ID: 0027_author_notes_coauthors
Revises: 0026_author_notes
Create Date: 2026-08-25

The maintainer's 2026-08-24 approval reply asked for three things: email
each co-author individually, link the author's own article, and make the
links real hyperlinks. So:

- the per-item unique constraint (one note per ITEM ever) becomes one note
  per (item, recipient) — a co-authored paper drafts one note per author
  with a published address;
- ``body_html`` stores the hyperlinked HTML part alongside the plain-text
  ``body`` (both fixed at draft time, so what the reviewer approved is what
  sends);
- ``approval_reply`` keeps the maintainer's reply text (their own words,
  minus the quoted approval email) on every note of the batch — the feedback
  channel the weekly editorial retro mines (``/admin/api/retro``), which
  previously saw nothing of this loop but a status flip.

Schema resolved from the live dialect as in prior revisions.

NOT symmetric once the feature has run: the downgrade recreates the per-item
unique constraint, which fails on any story that has two co-author notes.
Delete the extra per-recipient rows (keep one per item_id) before
downgrading a populated table.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0027_author_notes_coauthors"
down_revision: Union[str, None] = "0026_author_notes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    with op.batch_alter_table("author_notes", schema=schema) as batch:
        batch.drop_constraint("uq_author_notes_item_id", type_="unique")
        batch.create_unique_constraint(
            "uq_author_notes_item_recipient", ["item_id", "recipient_email"]
        )
        batch.add_column(sa.Column("body_html", sa.Text(), nullable=True))
        batch.add_column(sa.Column("approval_reply", sa.Text(), nullable=True))


def downgrade() -> None:
    schema = _schema()
    with op.batch_alter_table("author_notes", schema=schema) as batch:
        batch.drop_column("approval_reply")
        batch.drop_column("body_html")
        batch.drop_constraint("uq_author_notes_item_recipient", type_="unique")
        batch.create_unique_constraint("uq_author_notes_item_id", ["item_id"])
