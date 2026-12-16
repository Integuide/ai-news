"""Queue the maintainer's correction to the 19 Nov 2026 edition (Quick Take 7)

Revision ID: 0041_correction_1119_quick_take
Revises: 0040_guest_comments
Create Date: 2026-12-03

The 19 Nov edition's Quick Take 7 shows "How good are fable 5 2 and gpt 6 2
astra at real work" as Epoch AI's words: it is the article's web address, not
a quote (the quoting bug is fixed for later editions). The maintainer chose on
3 Dec to fix it in the archive without sending a ``Correction:`` reply.

This queues exactly the request that reply would have stored: one
``review_comments`` row of kind ``correction``, unprocessed, on that SENT
edition. Nothing here edits the edition. The next corrections pass (the end
of any finalize tick with no edition waiting, 07:00-15:55 Sydney, or the
panel's "Apply corrections now") applies it through ``pipeline/corrections.py``
like any other: one validated editor call that can only remove or reword, a
dated note readers see, the before/after in ``Issue.corrections``, the
maintainer's ack email, and the episode rebuilt with the correction read out.

It acts only where that edition still carries the card (matched on the
article's URL in ``issues.quick_takes``), so on dev and staging databases,
and once the card is gone, it does nothing. Idempotent (a fixed
``message_id`` under ``ux_review_comments_message_id``).

Downgrade removes the request only while it is still unprocessed. Once
applied, the edition's ``corrections`` list holds the before/after; undoing
it is a data edit by hand, not a schema step.
"""
import uuid
from datetime import datetime, timezone
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0041_correction_1119_quick_take"
down_revision: Union[str, None] = "0040_guest_comments"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"
RUN_DATE = "2026-11-19"
CARD_URL = "epoch.ai/publications/how-good-are-fable-5-2-and-gpt-6-2-astra-at-real-work"
BODY = ("Correction: remove Quick Take 7 (Epoch AI); it quotes the article's "
        "web address as Epoch's words.")
MESSAGE_ID = "<correction-2026-11-19-quick-take-7@migration.ai-news>"


def _tables():
    schema = None if op.get_bind().dialect.name == "sqlite" else SCHEMA
    issues = sa.table("issues", sa.column("id", sa.Uuid()), sa.column("run_date", sa.Date()),
                      sa.column("status", sa.String()), sa.column("quick_takes", sa.Text()),
                      schema=schema)
    comments = sa.table("review_comments", sa.column("id", sa.Uuid()), sa.column("issue_id", sa.Uuid()),
                        sa.column("sender", sa.String()), sa.column("body", sa.Text()),
                        sa.column("kind", sa.String()), sa.column("processed", sa.Boolean()),
                        sa.column("message_id", sa.String()), sa.column("attempts", sa.Integer()),
                        sa.column("created_at", sa.DateTime(timezone=True)), schema=schema)
    return issues, comments


def upgrade() -> None:
    bind = op.get_bind()
    issues, comments = _tables()
    issue_id = bind.execute(
        sa.select(issues.c.id).where(
            issues.c.run_date == datetime.strptime(RUN_DATE, "%Y-%m-%d").date(),
            issues.c.status == "sent",
            sa.cast(issues.c.quick_takes, sa.Text()).contains(CARD_URL),
        )
    ).scalar()
    if issue_id is None:
        return
    if bind.execute(sa.select(comments.c.id).where(comments.c.message_id == MESSAGE_ID)).first():
        return
    bind.execute(comments.insert().values(
        id=uuid.uuid4(), issue_id=issue_id, sender=None, body=BODY, kind="correction",
        processed=False, message_id=MESSAGE_ID, attempts=0, created_at=datetime.now(timezone.utc),
    ))


def downgrade() -> None:
    _, comments = _tables()
    op.get_bind().execute(comments.delete().where(
        comments.c.message_id == MESSAGE_ID, comments.c.processed.is_(False)))
