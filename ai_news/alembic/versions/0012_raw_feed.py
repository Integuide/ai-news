"""Raw-feed mailing list — subscribers.list_key + items.raw_feed_sent_at

Revision ID: 0012_raw_feed
Revises: 0011_item_recommended
Create Date: 2026-07-03

Two changes backing the unfiltered raw-feed broadcast:

- ``subscribers.list_key`` (varchar(20), non-null, default ``'digest'``): which
  mailing list the row belongs to (``digest`` = the curated daily digest,
  ``raw`` = the unfiltered feed). The unique constraint moves from ``email`` to
  ``(email, list_key)`` so one address can hold a membership on each list —
  each row keeping its own unsubscribe token.
- ``items.raw_feed_sent_at`` (timestamptz, nullable): the raw-feed broadcast's
  idempotence watermark — stamped when an item ships in a raw feed, so re-runs
  never double-send and a late-scored item still goes out next time.
- ``ix_items_fetched_at``: the raw-feed selection (email + /api/raw) windows on
  fetch time daily, so index it as the table grows.

Existing subscriber rows back-fill to ``'digest'`` via the server default. The
constraint swap uses batch mode on SQLite (which can't ALTER constraints; the
migration suite runs on SQLite) and plain ALTERs on Postgres. As in 0002-0011
the schema is resolved from the live dialect.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0012_raw_feed"
down_revision: Union[str, None] = "0011_item_recommended"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _is_sqlite() -> bool:
    return op.get_bind().dialect.name == "sqlite"


def _schema() -> str | None:
    return None if _is_sqlite() else SCHEMA


def upgrade() -> None:
    op.add_column(
        "items",
        sa.Column("raw_feed_sent_at", sa.DateTime(timezone=True), nullable=True),
        schema=_schema(),
    )
    op.create_index("ix_items_fetched_at", "items", ["fetched_at"], schema=_schema())
    list_col = sa.Column(
        "list_key", sa.String(length=20), nullable=False, server_default="digest"
    )
    if _is_sqlite():
        # SQLite can't add/drop constraints in place — batch mode recreates the
        # table (constraints are named in 0001, so reflection round-trips them).
        with op.batch_alter_table("subscribers") as batch:
            batch.add_column(list_col)
            batch.drop_constraint("uq_subscribers_email", type_="unique")
            batch.create_unique_constraint(
                "uq_subscribers_email_list", ["email", "list_key"]
            )
    else:
        op.add_column("subscribers", list_col, schema=SCHEMA)
        op.drop_constraint(
            "uq_subscribers_email", "subscribers", schema=SCHEMA, type_="unique"
        )
        op.create_unique_constraint(
            "uq_subscribers_email_list", "subscribers", ["email", "list_key"],
            schema=SCHEMA,
        )


def downgrade() -> None:
    # NOTE: downgrading with raw-list rows present would violate the restored
    # email-only unique constraint if an address holds both memberships; the
    # raw rows are deleted first (the digest list is the product of record).
    if _is_sqlite():
        op.execute("DELETE FROM subscribers WHERE list_key != 'digest'")
        with op.batch_alter_table("subscribers") as batch:
            batch.drop_constraint("uq_subscribers_email_list", type_="unique")
            batch.create_unique_constraint("uq_subscribers_email", ["email"])
            batch.drop_column("list_key")
    else:
        op.execute(f"DELETE FROM {SCHEMA}.subscribers WHERE list_key != 'digest'")
        op.drop_constraint(
            "uq_subscribers_email_list", "subscribers", schema=SCHEMA, type_="unique"
        )
        op.create_unique_constraint(
            "uq_subscribers_email", "subscribers", ["email"], schema=SCHEMA
        )
        op.drop_column("subscribers", "list_key", schema=SCHEMA)
    op.drop_index("ix_items_fetched_at", table_name="items", schema=_schema())
    op.drop_column("items", "raw_feed_sent_at", schema=_schema())
