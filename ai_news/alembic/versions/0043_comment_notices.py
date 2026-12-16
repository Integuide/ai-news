"""comment_notices + comments.notice_id (mail the maintainer about comments)

Revision ID: 0043_comment_notices
Revises: 0042_funding
Create Date: 2026-12-09

Each reader comment is emailed to the maintainer once its spam check has
answered; the ones the check calls spam are only counted
(``ai_news/comment_mail.py``, docs/subscribers.md "Mail to the maintainer").

- ``comment_notices``: one row per email, claimed before the Mailgun call, so
  a crash or a lost answer leaves a record and never a second email; the
  hourly cap and the morning count read it.
- ``comments.notice_id``: the email that accounted for the comment (NULL
  until one does).

The comments already posted are accounted for by one "backfill" notice, so
the first deploy mails nothing about them (the maintainer has seen them on
the panel). The way back is the downgrade, which drops
the column and the table (the record of which comments were mailed).
As in 0002-0042 the schema is resolved from the live dialect (``ai_news`` on
Postgres, default on SQLite).
"""
import uuid
from datetime import datetime, timezone
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0043_comment_notices"
down_revision: Union[str, None] = "0042_funding"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    notices = op.create_table(
        "comment_notices",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("quoted", sa.Integer(), nullable=False),
        sa.Column("counted", sa.Integer(), nullable=False),
        sa.Column("outcome", sa.String(16), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        schema=schema,
    )
    op.create_index("ix_comment_notices_created_at", "comment_notices", ["created_at"],
                    schema=schema)
    # Batch mode, as 0040: SQLite can't ALTER in a foreign key (Postgres gets
    # plain ALTERs).
    with op.batch_alter_table("comments", schema=schema) as batch:
        batch.add_column(sa.Column("notice_id", sa.Uuid(), nullable=True))
        batch.create_foreign_key("fk_comments_notice_id", "comment_notices", ["notice_id"],
                                 ["id"], referent_schema=schema, ondelete="SET NULL")

    bind = op.get_bind()
    comments = sa.table("comments", sa.column("notice_id", sa.Uuid()), schema=schema)
    existing = bind.execute(sa.select(sa.func.count()).select_from(comments)).scalar_one()
    if existing:
        now = datetime.now(timezone.utc)
        backfill = uuid.uuid4()
        bind.execute(notices.insert().values(
            id=backfill, created_at=now, kind="backfill", quoted=0, counted=existing,
            outcome="logged", finished_at=now,
        ))
        bind.execute(comments.update().values(notice_id=backfill))


def downgrade() -> None:
    schema = _schema()
    with op.batch_alter_table("comments", schema=schema) as batch:
        batch.drop_constraint("fk_comments_notice_id", type_="foreignkey")
        batch.drop_column("notice_id")
    op.drop_index("ix_comment_notices_created_at", table_name="comment_notices", schema=schema)
    op.drop_table("comment_notices", schema=schema)
