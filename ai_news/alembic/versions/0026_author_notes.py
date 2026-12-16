"""Author thank-you notes: author_notes

Revision ID: 0026_author_notes
Revises: 0025_item_blurb_spans
Create Date: 2026-08-22

Adds ``author_notes`` — one drafted "your article was featured" email per
featured item (unique per item — the idempotence watermark). Notes are created
``pending`` after the digest sends, batched under an ``approval_token`` that is
emailed to the maintainer, and only an explicit reply approval flips one to
``sent`` (``declined`` / ``expired`` otherwise). ``recipient_email`` is indexed
for the per-author cooldown; ``delivery_note`` records a bounce/complaint the
Mailgun events webhook later matched to a sent note. As in prior revisions the
schema is resolved from the live dialect so the table lands in ``ai_news`` on
Postgres and the default schema on SQLite.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0026_author_notes"
down_revision: Union[str, None] = "0025_item_blurb_spans"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    fk_prefix = f"{SCHEMA}." if schema else ""
    op.create_table(
        "author_notes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("issue_id", sa.Uuid(), nullable=True),
        sa.Column("item_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("author_name", sa.String(length=200), nullable=False),
        sa.Column("recipient_email", sa.String(length=320), nullable=False),
        sa.Column("address_source", sa.String(length=300), nullable=False),
        sa.Column("subject", sa.Text(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("approval_token", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True),
            server_default=sa.func.now(), nullable=False,
        ),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("delivery_note", sa.String(length=300), nullable=True),
        sa.ForeignKeyConstraint(
            ["issue_id"], [f"{fk_prefix}issues.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["item_id"], [f"{fk_prefix}items.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("item_id", name="uq_author_notes_item_id"),
        schema=schema,
    )
    op.create_index("ix_author_notes_status", "author_notes", ["status"], schema=schema)
    op.create_index(
        "ix_author_notes_approval_token", "author_notes", ["approval_token"],
        schema=schema,
    )
    op.create_index(
        "ix_author_notes_recipient_email", "author_notes", ["recipient_email"],
        schema=schema,
    )


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_author_notes_recipient_email", table_name="author_notes", schema=schema)
    op.drop_index("ix_author_notes_approval_token", table_name="author_notes", schema=schema)
    op.drop_index("ix_author_notes_status", table_name="author_notes", schema=schema)
    op.drop_table("author_notes", schema=schema)
