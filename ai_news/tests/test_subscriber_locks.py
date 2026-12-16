"""The per-address lock (events.lock_address) and the row locks beside it.

2026-11-07 state-machine audit: SUB-8 (two spellings of one address
submitted at once each inserted a row: twins), SUB-6 (two submits for a
departed address each minted and mailed a token, the first link dead) and
SUB-2's events half (two concurrent Mailgun events each recorded the
departure). SQLite has neither advisory locks nor FOR UPDATE, so these pin the
SQL each path runs as Postgres would see it, and that the lock comes first.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from ai_news.events import lock_address
from ai_news.models import Subscriber, SubscriberStatus


async def test_lock_address_is_a_blocking_pg_advisory_xact_lock_and_free_on_sqlite(session):
    await lock_address(session, "a@example.org")  # SQLite: a no-op, no error

    seen = []

    class _PgSession:
        async def connection(self):
            return NS(dialect=NS(name="postgresql"))

        async def execute(self, stmt, params):
            seen.append((str(stmt), params))

    await lock_address(_PgSession(), "a@example.org")
    await lock_address(_PgSession(), "a@example.org")
    await lock_address(_PgSession(), "b@example.org")
    sql, params = seen[0]
    # Blocking (the second writer waits and then reads the first's rows), and
    # transaction-scoped (released at the caller's commit).
    assert "pg_advisory_xact_lock(:ns, :key)" in sql and "try" not in sql
    assert -(2**31) <= params["key"] < 2**31 and params["ns"] < 2**31
    assert seen[0][1] == seen[1][1] != seen[2][1]  # one key per address


def _spy_lock(monkeypatch, target: str) -> list:
    """Replace ``lock_address`` in ``target``; from the lock on, record every
    statement the locked session runs, compiled for Postgres."""
    log: list = []

    async def spy(session, normalized):
        log.append(("lock", normalized))
        real = session.execute

        async def execute(stmt, *a, **kw):
            log.append(("sql", str(stmt.compile(dialect=postgresql.dialect()))))
            return await real(stmt, *a, **kw)

        session.execute = execute

    monkeypatch.setattr(target, spy)
    return log


def _first_subscriber_read(log) -> str:
    return next(q for kind, q in log if kind == "sql" and "FROM ai_news.subscribers" in q)


def test_subscribe_locks_the_address_before_reading_its_rows(client, monkeypatch):
    log = _spy_lock(monkeypatch, "server.routes.lock_address")
    from tests.test_routes import _tok

    r = client.post("/subscribe", json={**_tok(), "email": "Jane.Doe+news@gmail.com"})
    assert r.json()["ok"] is True
    assert log[0] == ("lock", "janedoe@gmail.com")  # the normalized identity
    assert "FOR UPDATE" in _first_subscriber_read(log)


async def test_delivery_event_locks_the_address_before_reading_its_rows(session, monkeypatch):
    from server.review_routes import _apply_delivery_event

    session.add(Subscriber(email="x@example.org", email_normalized="x@example.org"))
    await session.flush()
    log = _spy_lock(monkeypatch, "server.review_routes.lock_address")
    await _apply_delivery_event(session, event="complained", recipient="X@example.org")
    assert log[0] == ("lock", "x@example.org")
    assert "FOR UPDATE" in _first_subscriber_read(log)
    sub = (await session.execute(select(Subscriber))).scalar_one()
    assert sub.status == SubscriberStatus.UNSUBSCRIBED


async def test_delivered_and_soft_bounce_events_take_no_lock(session, monkeypatch):
    """Events that change nothing return before the lock."""
    from server.review_routes import _apply_delivery_event

    log = _spy_lock(monkeypatch, "server.review_routes.lock_address")
    await _apply_delivery_event(session, event="delivered", recipient="x@example.org")
    await _apply_delivery_event(session, event="failed", severity="temporary",
                                recipient="x@example.org")
    assert log == []


def test_normalize_email_still_matches_the_stored_column():
    """``Subscriber.email_normalized`` is a STORED copy of integuide's
    ``normalize_email`` output, never recomputed (SUB-8). If the shared
    function changes, every lookup by identity (signup dedup, the address
    lock, bounce suppression) stops matching the rows written before: twins
    and missed suppressions. A failure here means: re-derive the column for
    every row (one UPDATE per changed value, twins checked first) in the same
    change that ships the new function."""
    from integuide.email import normalize_email

    assert normalize_email("Jane.Doe+news@GoogleMail.com") == "janedoe@gmail.com"
    assert normalize_email("j.doe+x@outlook.com") == "j.doe@outlook.com"
    assert normalize_email("Plain@Example.ORG") == "plain@example.org"
