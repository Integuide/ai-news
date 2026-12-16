"""items.url: goodfire.ai -> goodfire.com (the seed row's host move)

Revision ID: 0031_goodfire_host
Revises: 0030_issue_icymi
Create Date: 2026-09-18

The 2026-09-18 retro re-pointed the ``goodfire`` html row from
``www.goodfire.ai/blog`` to ``www.goodfire.com/blog`` (the old host 301s
there). ``ensure_sources_seeded`` reconciles the row's URL, but nothing
downstream knows the two hosts are one site: ingest dedups on the exact stored
``items.url``, ``assemble.coverage_key`` keeps the host, and ``filter_since``
keeps every undated item — and Goodfire's blog index carries no ``<time>``, so
without this rewrite the whole index (17 posts, sent ones included) would come
back as NEW under the new host on the first poll after deploy: a raw-feed
blast plus a scoring pass on posts we already hold.

Rewrites the host in ``url`` and ``external_id`` (the html adapter stores the
post URL in both) for every row on either spelling of the old host. A row
whose rewritten URL already exists (a tip or the editor's own web fetch
could have stored the .com form first) is left alone — ``uq_items_url`` —
so the migration never fails on a collision; that one post may re-ingest
once, which the LLM's ``already_covered`` judgement handles. Idempotent.

Not rewritten: the display-only snapshots — ``Issue.quick_takes``,
``Issue.icymi`` and ``Issue.draft_snapshot`` are JSON blobs that keep a card's
or entry's URL as sent. ``assemble.coverage_key`` keeps the host, so
``exclude_sent_snapshots`` and ``covered_urls`` will not recognise the ``.com``
form of a Goodfire piece an edition ran as a card or ICYMI entry; that piece
could be proposed once more, which the editor's ``already_covered`` judgement
and the reviewer's preview both see. Narrow and self-limiting (a handful of
posts, one host move), so left to them rather than editing sent editions.

Downgrade is a no-op on purpose: the old host is a redirect, and rewriting
the URLs back would recreate the hazard for nothing.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0031_goodfire_host"
down_revision: Union[str, None] = "0030_issue_icymi"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"

_OLD_HOSTS = ("//www.goodfire.ai/", "//goodfire.ai/")
_NEW_HOST = "//www.goodfire.com/"


def _table() -> str:
    return "items" if op.get_bind().dialect.name == "sqlite" else f"{SCHEMA}.items"


def upgrade() -> None:
    items = _table()
    for old in _OLD_HOSTS:
        # REPLACE, UPDATE … AS and NOT EXISTS are portable across Postgres
        # and SQLite; the correlated subquery keeps ``uq_items_url`` from
        # ever tripping.
        op.execute(
            f"UPDATE {items} AS it SET "
            f"url = REPLACE(it.url, '{old}', '{_NEW_HOST}'), "
            f"external_id = REPLACE(it.external_id, '{old}', '{_NEW_HOST}') "
            f"WHERE it.url LIKE '%{old}%' AND NOT EXISTS ("
            f"SELECT 1 FROM {items} AS other "
            f"WHERE other.url = REPLACE(it.url, '{old}', '{_NEW_HOST}'))"
        )


def downgrade() -> None:
    pass
