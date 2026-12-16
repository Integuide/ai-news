"""Reconfirmation (ai_news/reconfirm.py + scripts/reconfirm_subscribers.py).

Unit tests for the send (stamps only on success, the email names the signup
date, the deadline and both links), the sweep (lapses only overdue rows that
were actually emailed, keeps the token) and the cohort survey. Route tests for
the click (stays active, token spent, `reconfirmed` event) and for a late
click after the sweep (confirm-to-return resubscribes).
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from ai_news import antispam, config, reconfirm
from ai_news.models import (
    Subscriber,
    SubscriberEvent,
    SubscriberEventType,
    SubscriberList,
    SubscriberStatus,
)

NOW = datetime(2026, 11, 8, 3, 0, tzinfo=timezone.utc)  # Sun 8 Nov, 14:00 Sydney
JULY = datetime(2026, 7, 18, 2, 0, tzinfo=timezone.utc)


def _load_script():
    from scripts import reconfirm_subscribers

    return reconfirm_subscribers


class _FakeMailgun:
    def __init__(self, result=None, raises=False):
        self.result = {"id": "fake"} if result is None else result
        self.raises = raises
        self.sent = []

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        if self.raises:
            raise RuntimeError("mailgun down")
        self.sent.append({"to": to, "subject": subject, "text": text,
                          "reply_to": reply_to, "headers": headers or {}})
        return self.result or None


def _sub(email, *, created=JULY, status=SubscriberStatus.ACTIVE, list_key=SubscriberList.DIGEST,
         token=None, sent_at=None):
    return Subscriber(
        email=email, email_normalized=email.lower(), status=status, list_key=list_key,
        confirmed_at=created, created_at=created, confirm_token=token, confirm_sent_at=sent_at,
    )


# --- send ---------------------------------------------------------------------


async def test_send_stamps_token_and_names_date_deadline_and_links(session, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example")
    monkeypatch.setattr(config, "RECONFIRM_DAYS", 14)
    sub = _sub("bot@example.com")
    session.add(sub)
    await session.flush()
    fake = _FakeMailgun()

    assert await reconfirm.send_reconfirmation(sub, client=fake, now=NOW)

    assert sub.confirm_token and sub.confirm_sent_at == NOW
    assert reconfirm.is_pending(sub)
    [mail] = fake.sent
    text = mail["text"]
    assert mail["to"] == "bot@example.com"
    assert "flagged as potentially an automated sign-up" in text
    assert "added on 18 July" in text  # the row's own signup day (Sydney)
    assert "Sunday 22 November" in text  # NOW + 14 days, in Sydney
    assert f"https://news.example/confirm?token={sub.confirm_token}" in text
    assert f"https://news.example/unsubscribe?token={sub.unsubscribe_token}" in text
    assert mail["headers"]["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click"


@pytest.mark.parametrize("fake", [_FakeMailgun(result={}), _FakeMailgun(raises=True)])
async def test_failed_send_leaves_the_row_untouched(session, fake):
    # result={} makes the fake return None, which is MailgunClient's API-error shape.
    sub = _sub("bot@example.com")
    session.add(sub)
    await session.flush()

    assert not await reconfirm.send_reconfirmation(sub, client=fake, now=NOW)

    assert sub.confirm_token is None and sub.confirm_sent_at is None
    assert not reconfirm.is_pending(sub)  # never pending, so never expired


# --- sweep --------------------------------------------------------------------


async def test_sweep_lapses_only_overdue_emailed_rows_and_keeps_the_token(session, monkeypatch):
    monkeypatch.setattr(config, "RECONFIRM_DAYS", 14)
    # NOW is 14:00 on Sun 8 Nov in Sydney. Sent 15 days ago, the stated last day
    # was Sat 7 Nov, so it lapsed at midnight. Sent 14 days ago, the last day is
    # today, so the reader still has until midnight.
    overdue = _sub("overdue@example.com", token="t1", sent_at=NOW - timedelta(days=15))
    in_time = _sub("in-time@example.com", token="t2", sent_at=NOW - timedelta(days=14))
    never_sent = _sub("never-sent@example.com", token="t3")
    already_gone = _sub("gone@example.com", status=SubscriberStatus.UNSUBSCRIBED,
                        token="t4", sent_at=NOW - timedelta(days=30))
    plain = _sub("plain@example.com")
    session.add_all([overdue, in_time, never_sent, already_gone, plain])
    await session.flush()

    assert await reconfirm.expire_reconfirmations(session, now=NOW) == 1

    assert overdue.status == SubscriberStatus.UNSUBSCRIBED
    assert overdue.unsubscribed_at == NOW
    assert overdue.confirm_token == "t1"  # a late click can still bring them back
    for s in (in_time, never_sent, plain):
        assert s.status == SubscriberStatus.ACTIVE
    events = (await session.execute(select(SubscriberEvent))).scalars().all()
    assert [(e.subscriber_id, e.event, e.source) for e in events] == [
        (overdue.id, SubscriberEventType.UNSUBSCRIBED, reconfirm.EXPIRED_SOURCE)
    ]
    assert await reconfirm.expire_reconfirmations(session, now=NOW) == 0  # idempotent


async def test_an_early_morning_send_still_gets_the_whole_stated_day(session, monkeypatch):
    """Sent at 05:00 Sydney, the stated last day is 14 days on. The 06:30 sweep
    ON that day must not lapse it (an exact-instant deadline would); the next
    morning's must."""
    from zoneinfo import ZoneInfo

    monkeypatch.setattr(config, "RECONFIRM_DAYS", 14)
    syd = ZoneInfo("Australia/Sydney")
    sent = datetime(2026, 11, 8, 5, 0, tzinfo=syd)
    sub = _sub("early@example.com", token="t", sent_at=sent.astimezone(timezone.utc))
    session.add(sub)
    await session.flush()
    assert reconfirm.last_day(sub.confirm_sent_at).isoformat() == "2026-11-22"

    on_the_day = datetime(2026, 11, 22, 6, 30, tzinfo=syd)
    assert await reconfirm.expire_reconfirmations(session, now=on_the_day) == 0
    day_after = datetime(2026, 11, 23, 6, 30, tzinfo=syd)
    assert await reconfirm.expire_reconfirmations(session, now=day_after) == 1


async def test_sweep_boundary_is_midnight_after_the_last_day(session, monkeypatch):
    monkeypatch.setattr(config, "RECONFIRM_DAYS", 14)
    sub = _sub("edge@example.com", token="t", sent_at=NOW)
    session.add(sub)
    await session.flush()
    edge = reconfirm.deadline(sub.confirm_sent_at)
    assert await reconfirm.expire_reconfirmations(session, now=edge - timedelta(seconds=1)) == 0
    assert await reconfirm.expire_reconfirmations(session, now=edge) == 1


# --- cohort survey (the script) ----------------------------------------------


async def test_survey_classifies_the_window(session, monkeypatch):
    script = _load_script()
    monkeypatch.setattr(config, "REVIEW_EMAIL", "Owner@Example.com")
    start = datetime(2026, 7, 15, tzinfo=timezone.utc)
    end = datetime(2026, 7, 25, tzinfo=timezone.utc)
    to_ask = _sub("a@x.com", created=start)  # the window's first instant is in
    pending = _sub("b@x.com", token="t", sent_at=NOW)
    left = _sub("c@x.com", status=SubscriberStatus.UNSUBSCRIBED)
    done = _sub("d@x.com")
    owner = _sub("owner@example.com")
    raw = _sub("e@x.com", list_key=SubscriberList.RAW)
    after = _sub("f@x.com", created=end)  # the end is exclusive
    before = _sub("g@x.com", created=start - timedelta(seconds=1))
    # The sweep unsubscribed it, and it stayed gone.
    lapsed = _sub("h@x.com", status=SubscriberStatus.UNSUBSCRIBED, token="t2", sent_at=NOW)
    # The sweep unsubscribed it, then a late click resubscribed it: confirm_post
    # spent the token, so without the lapse on record it read as "to ask" and a
    # re-run --send mailed it a second time.
    returned = _sub("i@x.com")
    # Lapsed, came back on a late click, then left by the unsubscribe link:
    # its latest departure is the reader's, so it is "left".
    came_and_went = _sub("j@x.com", status=SubscriberStatus.UNSUBSCRIBED)
    session.add_all([to_ask, pending, left, done, owner, raw, after, before, lapsed, returned,
                     came_and_went])
    await session.flush()
    session.add(SubscriberEvent(subscriber_id=done.id, event=SubscriberEventType.RECONFIRMED))
    for sub in (lapsed, returned, came_and_went):
        session.add(SubscriberEvent(subscriber_id=sub.id, event=SubscriberEventType.UNSUBSCRIBED,
                                    source=reconfirm.EXPIRED_SOURCE, created_at=NOW))
    session.add(SubscriberEvent(subscriber_id=came_and_went.id, event=SubscriberEventType.UNSUBSCRIBED,
                                source="email-link", created_at=NOW + timedelta(days=20)))
    # A reader who left by the email's own unsubscribe link is "left", not lapsed.
    session.add(SubscriberEvent(subscriber_id=left.id, event=SubscriberEventType.UNSUBSCRIBED,
                                source="email-link"))
    await session.flush()

    rows = await script.survey(session, start=start, end=end)
    by_email = {r.sub.email: r.state for r in rows}
    assert by_email == {
        "a@x.com": script.TO_ASK, "b@x.com": script.PENDING, "c@x.com": script.LEFT,
        "d@x.com": script.RECONFIRMED, "owner@example.com": script.SKIPPED,
        "e@x.com": script.TO_ASK, "h@x.com": script.LAPSED, "i@x.com": script.RECONFIRMED,
        "j@x.com": script.LEFT,
    }
    digest_only = await script.survey(session, start=start, end=end, list_key="digest")
    assert "e@x.com" not in {r.sub.email for r in digest_only}

    text = script.report(rows, await script.wave_shape(session, start=start, end=end),
                         start=start, end=end)
    assert "@x.com" not in text and "owner@" not in text  # ids + domain buckets only
    assert "x.com" not in text  # a non-public domain shows as "other"
    assert "2 to ask, 1 pending, 2 reconfirmed, 1 lapsed, 2 left, 1 skipped (maintainer)" in text


async def test_script_send_mails_only_rows_still_to_ask(session, monkeypatch):
    script = _load_script()
    fake = _FakeMailgun()
    monkeypatch.setattr("integuide.email.MailgunClient", lambda: fake)
    start = datetime(2026, 7, 15, tzinfo=timezone.utc)
    end = datetime(2026, 7, 25, tzinfo=timezone.utc)
    session.add_all([_sub("a@x.com"), _sub("b@x.com", token="t", sent_at=NOW),
                     _sub("c@x.com", status=SubscriberStatus.UNSUBSCRIBED)])
    await session.flush()

    rows = await script.survey(session, start=start, end=end)
    assert await script.send(session, rows) == (1, 0)
    assert [m["to"] for m in fake.sent] == ["a@x.com"]
    again = await script.survey(session, start=start, end=end)
    assert await script.send(session, again) == (0, 0)  # a re-run never double-mails


def test_send_guards_refuse_a_wrong_count_or_no_mailgun():
    script = _load_script()
    assert script.send_refusal(7, 7, mailgun_configured=True) is None
    assert "7 to ask, but --expect 6" in script.send_refusal(7, 6, mailgun_configured=True)
    assert "Mailgun" in script.send_refusal(7, 7, mailgun_configured=False)


def test_send_without_expect_is_refused_before_touching_the_db(monkeypatch):
    import asyncio
    import sys

    script = _load_script()
    monkeypatch.setattr(sys, "argv", ["x", "--from", "2026-07-15", "--to", "2026-07-25", "--send"])
    monkeypatch.setattr(script.config, "require_database",
                        lambda: pytest.fail("must refuse before the DB"))
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2


# --- the click (routes) -------------------------------------------------------


def _client_db(client):
    from tests.test_routes import _client_db_path
    return sqlite3.connect(_client_db_path(client))


def _subscribe_and_mark_pending(client, email, *, sent_at):
    client.post("/subscribe", json={"form_ts": antispam.new_challenge()[1], "email": email})
    con = _client_db(client)
    con.execute(
        "UPDATE subscribers SET confirm_token='tok-' || email, confirm_sent_at=? WHERE email=?",
        (sent_at.strftime("%Y-%m-%d %H:%M:%S.%f"), email),
    )
    con.execute("DELETE FROM subscriber_events")
    con.commit()
    con.close()
    return f"tok-{email}"


def _row_and_events(client, email):
    con = _client_db(client)
    row = con.execute(
        "SELECT status, confirm_token FROM subscribers WHERE email=?", (email,)
    ).fetchone()
    events = con.execute("SELECT event, source FROM subscriber_events").fetchall()
    con.close()
    return row, events


def test_click_keeps_the_subscriber_and_records_it(client):
    token = _subscribe_and_mark_pending(client, "real@example.net", sent_at=NOW)

    page = client.get(f"/confirm?token={token}")
    assert "Keep the daily digest?" in page.text
    assert "Yes, keep me subscribed" in page.text
    assert _row_and_events(client, "real@example.net")[0] == ("active", token)  # GET never mutates

    done = client.post(f"/confirm?token={token}")
    assert "staying on the list" in done.text
    row, events = _row_and_events(client, "real@example.net")
    assert row == ("active", None)  # single-use
    assert events == [("reconfirmed", "email-confirm")]
    assert "looks broken" in client.post(f"/confirm?token={token}").text


def test_late_click_after_the_sweep_resubscribes(client):
    # The state the sweep leaves (unit-tested above): UNSUBSCRIBED, token kept.
    token = _subscribe_and_mark_pending(client, "late@example.net", sent_at=NOW - timedelta(days=30))
    con = _client_db(client)
    con.execute("UPDATE subscribers SET status='unsubscribed' WHERE email='late@example.net'")
    con.commit()
    con.close()

    assert "Resume the daily digest?" in client.get(f"/confirm?token={token}").text
    assert "back on the list" in client.post(f"/confirm?token={token}").text
    row, events = _row_and_events(client, "late@example.net")
    assert row == ("active", None)
    assert events == [("resubscribed", "email-confirm")]
