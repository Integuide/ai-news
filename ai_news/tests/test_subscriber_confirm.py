"""Confirm-to-return fixes from the 2026-11-07 state-machine audit.

SUB-9: the confirm email went to the STORED spelling, so a reader whose
``+tag`` address hard-bounced could never return with the plain one.
SUB-12: ``provision_db.py --seed-subscriber`` wrote an ACTIVE row with
``confirmed_at`` NULL, which reads as "never active" after it leaves.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from tests.test_routes import _client_db_path, _tok


def _capture(monkeypatch) -> list[tuple[str, str]]:
    import integuide.email as integuide_email

    sent: list[tuple[str, str]] = []

    async def fake_send(self, to, subject, text, **kw):
        sent.append((to, text))
        return {"id": "<ok@mailgun>"}

    async def fake_unsuppress(self, address):
        return True

    monkeypatch.setattr(integuide_email.MailgunClient, "send", fake_send)
    monkeypatch.setattr(integuide_email.MailgunClient, "delete_suppressions", fake_unsuppress)
    return sent


def _row(client, normalized: str):
    con = sqlite3.connect(_client_db_path(client))
    con.row_factory = sqlite3.Row
    try:
        return con.execute(
            "SELECT email, status, confirm_token, confirm_sent_at, confirmed_at "
            "FROM subscribers WHERE email_normalized=?", (normalized,)
        ).fetchone()
    finally:
        con.close()


def _bounce_out(client, email: str) -> None:
    """Subscribe, then leave the way a dead address does (UNSUBSCRIBED)."""
    client.post("/subscribe", json={**_tok(), "email": email})
    con = sqlite3.connect(_client_db_path(client))
    con.execute(
        "UPDATE subscribers SET status='unsubscribed', unsubscribed_at=? WHERE email=?",
        (datetime.now(timezone.utc).isoformat(), email),
    )
    con.commit()
    con.close()


def _age_last_confirm(client, normalized: str, hours: int = 25) -> None:
    con = sqlite3.connect(_client_db_path(client))
    con.execute(
        "UPDATE subscribers SET confirm_sent_at=? WHERE email_normalized=?",
        ((datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(), normalized),
    )
    con.commit()
    con.close()


# --- SUB-9 ---------------------------------------------------------------------


def test_return_with_another_spelling_mails_and_adopts_the_typed_one(client, monkeypatch):
    _bounce_out(client, "jane+news@example.org")
    sent = _capture(monkeypatch)
    r = client.post("/subscribe", json={**_tok(), "email": "jane@example.org"})
    assert r.json()["ok"] is True
    # The confirm goes where the reader says they are, not to the dead spelling.
    assert [to for to, _ in sent] == ["jane@example.org"]
    row = _row(client, "jane@example.org")
    assert row["email"] == "jane@example.org" and row["status"] == "unsubscribed"
    assert row["confirm_token"] in sent[0][1]
    # The click proves that inbox and resumes the digest to that spelling.
    assert client.post(f"/confirm?token={row['confirm_token']}").status_code == 200
    row = _row(client, "jane@example.org")
    assert (row["email"], row["status"]) == ("jane@example.org", "active")


def test_an_active_twin_wins_over_an_unsubscribed_one(client, monkeypatch):
    """SUB-8 review: with an ACTIVE twin on the list, typing the unsubscribed
    twin's spelling is "already subscribed", not a confirm-to-return that
    would end with two active rows (two digests) for one inbox."""
    import uuid

    _bounce_out(client, "kim+a@example.org")
    con = sqlite3.connect(_client_db_path(client))
    con.row_factory = sqlite3.Row
    row = dict(con.execute("SELECT * FROM subscribers WHERE email='kim+a@example.org'").fetchone())
    row.update(id=uuid.uuid4().hex, email="kim@example.org", status="active",
               unsubscribed_at=None, confirm_token=None,
               unsubscribe_token=uuid.uuid4().hex)
    con.execute(f"INSERT INTO subscribers ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                list(row.values()))
    con.commit()
    con.close()
    sent = _capture(monkeypatch)
    assert client.post("/subscribe", json={**_tok(), "email": "kim+a@example.org"}).json()["ok"]
    assert sent == []  # no confirm-to-return mailed to the unsubscribed twin
    con = sqlite3.connect(_client_db_path(client))
    statuses = sorted(r[0] for r in con.execute(
        "SELECT status FROM subscribers WHERE email_normalized='kim@example.org'"))
    con.close()
    assert statuses == ["active", "unsubscribed"]


def test_a_link_mailed_to_the_old_spelling_dies_when_the_spelling_changes(client, monkeypatch):
    _bounce_out(client, "sam+a@example.org")
    _capture(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "sam+a@example.org"})
    old_token = _row(client, "sam@example.org")["confirm_token"]
    _age_last_confirm(client, "sam@example.org")  # past the 24 h throttle
    client.post("/subscribe", json={**_tok(), "email": "sam@example.org"})
    row = _row(client, "sam@example.org")
    assert row["email"] == "sam@example.org" and row["confirm_token"] != old_token
    # The old link can't activate the row under its new spelling.
    assert "looks broken" in client.post(f"/confirm?token={old_token}").text.lower()
    assert _row(client, "sam@example.org")["status"] == "unsubscribed"


def test_a_throttled_submit_changes_no_spelling(client, monkeypatch):
    """Within the window nothing is sent, so nothing is adopted either: the
    one email per window still went to one spelling, with one live token."""
    _bounce_out(client, "kim+a@example.org")
    sent = _capture(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "kim+a@example.org"})
    before = dict(_row(client, "kim@example.org"))
    client.post("/subscribe", json={**_tok(), "email": "kim@example.org"})
    assert dict(_row(client, "kim@example.org")) == before
    assert [to for to, _ in sent] == ["kim+a@example.org"]


def test_the_same_spelling_keeps_its_token(client, monkeypatch):
    _bounce_out(client, "lee@example.org")
    _capture(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "lee@example.org"})
    token = _row(client, "lee@example.org")["confirm_token"]
    _age_last_confirm(client, "lee@example.org")
    client.post("/subscribe", json={**_tok(), "email": "lee@example.org"})
    assert _row(client, "lee@example.org")["confirm_token"] == token


# --- SUB-12 --------------------------------------------------------------------


def _provision_db():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "provision_db_sub12", Path(__file__).resolve().parent.parent / "scripts" / "provision_db.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def test_seeded_subscriber_is_written_like_a_signup(session):
    from sqlalchemy import select

    from ai_news.models import Subscriber, SubscriberEvent, SubscriberStatus

    provision_db = _provision_db()
    assert await provision_db._seed_subscriber(session, "me@example.org") is True
    assert await provision_db._seed_subscriber(session, "me@example.org") is False
    sub = (await session.execute(select(Subscriber))).scalar_one()
    assert sub.status == SubscriberStatus.ACTIVE and sub.confirmed_at is not None
    events = (await session.execute(select(SubscriberEvent))).scalars().all()
    assert [(e.event, e.source, e.subscriber_id) for e in events] == [
        ("subscribed", "provision-seed", sub.id)
    ]


def test_a_legacy_seeded_row_that_left_returns_as_a_resubscribe(client, monkeypatch):
    """A row seeded before the fix (ACTIVE, confirmed_at NULL) that later
    left is a returning reader: resubscribe copy and a RESUBSCRIBED event,
    not the first-time confirm and a second SUBSCRIBED."""
    from tests.test_routes import _token_for

    client.post("/subscribe", json={**_tok(), "email": "seed@example.org"})
    con = sqlite3.connect(_client_db_path(client))
    con.execute("UPDATE subscribers SET confirmed_at=NULL WHERE email='seed@example.org'")
    con.commit()
    con.close()
    client.post(f"/unsubscribe?token={_token_for(client, 'seed@example.org')}")

    sent = _capture(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "seed@example.org"})
    assert "resubscribe" in sent[0][1]
    token = _row(client, "seed@example.org")["confirm_token"]
    assert "Resume the daily digest" in client.get(f"/confirm?token={token}").text
    assert "back on the list" in client.post(f"/confirm?token={token}").text.lower()
    con = sqlite3.connect(_client_db_path(client))
    events = [e for (e,) in con.execute("SELECT event FROM subscriber_events ORDER BY created_at")]
    con.close()
    assert events[-1] == "resubscribed"
    assert events.count("subscribed") == 1


def test_a_gated_signup_still_confirms_as_a_first_signup(client, monkeypatch):
    """The never-active marker still holds for the real case: a signup gated
    because the address left the other list."""
    _bounce_out(client, "gate@example.org")  # left the digest
    sent = _capture(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "gate@example.org", "list": "raw"})
    assert [to for to, _ in sent] == ["gate@example.org"]
    assert "start receiving the raw feed" in sent[0][1]  # the first-time copy
    con = sqlite3.connect(_client_db_path(client))
    token = con.execute(
        "SELECT confirm_token FROM subscribers WHERE list_key='raw'"
    ).fetchone()[0]
    con.close()
    assert "Start the raw feed" in client.get(f"/confirm?token={token}").text
