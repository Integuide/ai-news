"""subscribers.confirm_token/_sent_at — confirm-to-return for suppressed addresses

Revision ID: 0013_resubscribe_confirm
Revises: 0012_raw_feed
Create Date: 2026-07-03

Two nullable columns on ``subscribers`` backing the confirm-to-return flow:
an address that previously left the list (unsubscribed, hard-bounced, or
complained — all end up status ``unsubscribed``) is no longer reactivated by a
bare ``/subscribe`` submit; it gets an emailed ``confirm_token`` link and stays
suppressed until the link is clicked.

- ``confirm_token`` (str, nullable, unique): the pending confirmation token;
  cleared on confirm. Unique via an index (NULLs don't collide on either
  Postgres or SQLite).
- ``confirm_sent_at`` (tz datetime, nullable): when the confirm email last went
  out — throttles resends so the public form can't mail-bomb the address.

As in 0002-0012 the schema is resolved from the live dialect (``ai_news`` on
Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0013_resubscribe_confirm"
down_revision: Union[str, None] = "0012_raw_feed"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "subscribers",
        sa.Column("confirm_token", sa.String(length=64), nullable=True),
        schema=_schema(),
    )
    op.add_column(
        "subscribers",
        sa.Column("confirm_sent_at", sa.DateTime(timezone=True), nullable=True),
        schema=_schema(),
    )
    op.create_index(
        "ux_subscribers_confirm_token",
        "subscribers",
        ["confirm_token"],
        unique=True,
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_index(
        "ux_subscribers_confirm_token", table_name="subscribers", schema=_schema()
    )
    op.drop_column("subscribers", "confirm_sent_at", schema=_schema())
    op.drop_column("subscribers", "confirm_token", schema=_schema())
