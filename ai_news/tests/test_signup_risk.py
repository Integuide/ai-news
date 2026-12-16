"""The signup risk gate + anomaly tripwire (ai_news/signup_risk.py).

Unit tests for the signals, route tests for the confirm-by-email degrade
(risky signup → suppressed row + confirm link → click activates + SUBSCRIBED
event + welcome), and the anomaly math. The conftest autouse fixture primes an
empty Tor cache (no network) and clears the in-process memories per test;
tests here re-prime with fake exit sets via ``reset_state``.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from ai_news import antispam, config, signup_risk


def _tok():
    return {"form_ts": antispam.new_challenge()[1]}


def _client_db(client):
    from tests.test_routes import _client_db_path

    return sqlite3.connect(_client_db_path(client))


def _sub_row(client, email):
    con = _client_db(client)
    row = con.execute(
        "SELECT status, confirmed_at, confirm_token FROM subscribers WHERE email=?",
        (email,),
    ).fetchone()
    con.close()
    return row


# --- signals (unit) -----------------------------------------------------------


def test_subnet_parsing():
    assert signup_risk._subnet("203.0.113.47") == "203.0.113.0/24"
    assert signup_risk._subnet("2001:db8::1") == "2001:db8::/64"
    assert signup_risk._subnet("testclient") is None  # TestClient's fake host
    assert signup_risk._subnet("") is None


@pytest.mark.asyncio
async def test_tor_exit_flags_and_fail_open():
    signup_risk.reset_state(tor_exits={"9.9.9.9"})
    assert await signup_risk.assess("9.9.9.9") == "tor-exit"
    assert await signup_risk.assess("8.8.8.8") is None
    # Empty (failed/unavailable) list → no signal, never a gate.
    signup_risk.reset_state(tor_exits=set())
    assert await signup_risk.assess("9.9.9.9") is None


@pytest.mark.asyncio
async def test_trap_marks_the_whole_subnet():
    signup_risk.note_trap("203.0.113.47")
    assert await signup_risk.assess("203.0.113.182") == "recent-spam-ip"  # same /24
    assert await signup_risk.assess("198.51.100.1") is None  # different /24


@pytest.mark.asyncio
async def test_subnet_burst_gates_after_max():
    for _ in range(config.SIGNUP_RISK_BURST_MAX):
        signup_risk.note_signup("198.51.100.10")
    assert await signup_risk.assess("198.51.100.99") == "subnet-burst"
    # One-below-threshold stays clean.
    signup_risk.reset_state(tor_exits=set())
    for _ in range(config.SIGNUP_RISK_BURST_MAX - 1):
        signup_risk.note_signup("198.51.100.10")
    assert await signup_risk.assess("198.51.100.99") is None


@pytest.mark.asyncio
async def test_disabled_flag_kills_all_signals(monkeypatch):
    monkeypatch.setattr(config, "SIGNUP_RISK_ENABLED", False)
    signup_risk.reset_state(tor_exits={"9.9.9.9"})
    signup_risk.note_trap("9.9.9.9")
    assert await signup_risk.assess("9.9.9.9") is None


@pytest.mark.asyncio
async def test_non_ip_host_is_never_gated():
    signup_risk.note_trap("testclient")  # ignored: not an IP
    signup_risk.note_signup("testclient")
    assert await signup_risk.assess("testclient") is None


# --- the route-level degrade to confirm-by-email ------------------------------


def test_risky_signup_degrades_to_confirm(client):
    signup_risk.reset_state(tor_exits={"203.0.113.7"})
    r = client.post(
        "/subscribe",
        json={**_tok(), "email": "gated@example.net"},
        headers={"x-real-ip": "203.0.113.7"},
    )
    body = r.json()
    assert body["ok"] is True
    assert "confirmation link" in body["message"]
    status, confirmed_at, confirm_token = _sub_row(client, "gated@example.net")
    # Suppressed until the click: broadcasts skip it, and confirmed_at=None
    # marks it first-time for /confirm.
    assert status == "unsubscribed"
    assert confirmed_at is None
    assert confirm_token
    # No SUBSCRIBED event yet — analytics must not count unconfirmed signups.
    con = _client_db(client)
    assert con.execute("SELECT count(*) FROM subscriber_events").fetchone()[0] == 0
    con.close()


def test_confirm_click_activates_first_time_signup(client):
    signup_risk.reset_state(tor_exits={"203.0.113.7"})
    client.post(
        "/subscribe",
        json={**_tok(), "email": "gated@example.net"},
        headers={"x-real-ip": "203.0.113.7"},
    )
    _, _, token = _sub_row(client, "gated@example.net")

    page = client.get(f"/confirm?token={token}")
    assert "Start the daily digest?" in page.text  # first-time copy, not "Resume"

    done = client.post(f"/confirm?token={token}")
    assert "You're on the list" in done.text
    status, confirmed_at, confirm_token = _sub_row(client, "gated@example.net")
    assert status == "active"
    assert confirmed_at is not None
    assert confirm_token is None  # single-use
    con = _client_db(client)
    rows = con.execute("SELECT event, source FROM subscriber_events").fetchall()
    con.close()
    assert rows == [("subscribed", "email-confirm")]


def test_gated_resubmit_keeps_first_time_copy(client):
    # A gated reader who lost the confirm email and submits again must NOT be
    # told "previously unsubscribed / resume" — they never subscribed (the
    # auto-review's catch). The resend rides the per-address throttle.
    signup_risk.reset_state(tor_exits={"203.0.113.7"})
    for _ in range(2):
        r = client.post(
            "/subscribe",
            json={**_tok(), "email": "gated@example.net"},
            headers={"x-real-ip": "203.0.113.7"},
        )
    body = r.json()
    assert "confirmation link" in body["message"]
    assert "previously unsubscribed" not in body["message"]
    assert "resume" not in body["message"]


def test_gated_raw_confirm_skips_welcome(client, monkeypatch):
    # The welcome email is digest-only on the immediate path; the delayed
    # (confirm-click) path must keep that rule for a gated RAW signup.
    import server.routes as routes_mod

    sent = []

    async def _fake_welcome(sub):
        sent.append(sub.email)

    monkeypatch.setattr(routes_mod, "_send_welcome", _fake_welcome)
    signup_risk.reset_state(tor_exits={"203.0.113.7"})
    client.post(
        "/subscribe",
        json={**_tok(), "email": "rawgated@example.net", "list": "raw"},
        headers={"x-real-ip": "203.0.113.7"},
    )
    _, _, token = _sub_row(client, "rawgated@example.net")
    done = client.post(f"/confirm?token={token}")
    assert "raw feed" in done.text
    assert _sub_row(client, "rawgated@example.net")[0] == "active"
    assert sent == []  # no welcome for the raw list


def test_clean_signup_stays_single_opt_in(client):
    signup_risk.reset_state(tor_exits={"203.0.113.7"})
    r = client.post(
        "/subscribe",
        json={**_tok(), "email": "clean@example.net"},
        headers={"x-real-ip": "198.51.100.1"},
    )
    assert "You're subscribed!" in r.json()["message"]
    status, confirmed_at, _ = _sub_row(client, "clean@example.net")
    assert status == "active" and confirmed_at is not None


def test_contact_spam_trip_gates_subsequent_signup(client):
    # The observed bot: contact spam and the signup come from the same subnet.
    ip = {"x-real-ip": "192.0.2.55"}
    client.post("/contact", json={"email": None, "body": "junk", "form_ts": "junk"}, headers=ip)
    r = client.post(
        "/subscribe",
        json={**_tok(), "email": "victim@example.net"},
        headers={"x-real-ip": "192.0.2.99"},  # same /24, different exit
    )
    assert "confirmation link" in r.json()["message"]
    assert _sub_row(client, "victim@example.net")[0] == "unsubscribed"


def test_burst_gates_fourth_signup_from_one_subnet(client):
    for i in range(config.SIGNUP_RISK_BURST_MAX):
        r = client.post(
            "/subscribe",
            json={**_tok(), "email": f"burst{i}@example.net"},
            headers={"x-real-ip": "198.51.100.10"},
        )
        assert "You're subscribed!" in r.json()["message"]
    r = client.post(
        "/subscribe",
        json={**_tok(), "email": "burst-final@example.net"},
        headers={"x-real-ip": "198.51.100.10"},
    )
    assert "confirmation link" in r.json()["message"]


@pytest.mark.asyncio
async def test_first_time_confirm_email_composes_and_stamps(session):
    # _send_confirm swallows every exception (mail is best-effort), so a bug in
    # the email composition — an undefined helper, a bad format — would surface
    # only as a warning log while the confirm silently never sends (flake8
    # caught exactly this: _signup_host wasn't imported). The unconfigured
    # Mailgun path stamps confirm_sent_at only AFTER composing + "sending", so
    # the stamp is the canary that composition completed.
    from ai_news.models import Subscriber, SubscriberStatus
    from server.routes import _send_confirm

    sub = Subscriber(
        email="pending@example.net", email_normalized="pending@example.net",
        status=SubscriberStatus.UNSUBSCRIBED, confirmed_at=None,
    )
    session.add(sub)
    await session.flush()
    await _send_confirm(sub, first_time=True)
    assert sub.confirm_sent_at is not None
    assert sub.confirm_token


# --- the Tor refresh (stale-while-revalidate, off the request path) -----------


class _FakeResp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


class _FakeClient:
    def __init__(self, text):
        self._text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url):
        return _FakeResp(self._text)


@pytest.mark.asyncio
async def test_tor_refresh_parses_and_stamps_ttl(monkeypatch):
    import httpx

    signup_risk.reset_state(tor_exits=None)  # cache due
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _FakeClient("# comment\n1.2.3.4\n5.6.7.8\n"))
    await signup_risk._refresh_tor()
    assert signup_risk._tor_exits == {"1.2.3.4", "5.6.7.8"}
    assert signup_risk._tor_next_fetch > __import__("time").time() + signup_risk._TOR_TTL_S - 60
    assert await signup_risk.assess("1.2.3.4") == "tor-exit"


@pytest.mark.asyncio
async def test_tor_refresh_empty_body_uses_retry_fuse(monkeypatch):
    import httpx

    signup_risk.reset_state(tor_exits=None)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _FakeClient(""))
    await signup_risk._refresh_tor()
    import time as _t

    # A broken-but-200 mirror must retry on the short fuse, not park for a TTL.
    assert signup_risk._tor_next_fetch <= _t.time() + signup_risk._TOR_RETRY_S + 5
    assert signup_risk._tor_exits == frozenset()


@pytest.mark.asyncio
async def test_current_exits_never_blocks_on_stale_cache(monkeypatch):
    # Stale cache → the caller gets the current set immediately; the refresh
    # happens in a background task (a real reader's signup never waits on the
    # fetch timeout).
    import httpx

    signup_risk.reset_state(tor_exits=None)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _FakeClient("9.9.9.9\n"))
    got = await signup_risk._current_tor_exits()
    assert got == frozenset()  # served stale (empty) without waiting
    assert signup_risk._tor_task is not None
    await signup_risk._tor_task  # let the background refresh finish
    assert await signup_risk._current_tor_exits() == {"9.9.9.9"}


# --- the anomaly tripwire -----------------------------------------------------


async def _seed_events(session, *, last_24h: int, per_day_prior: int):
    from ai_news.events import record_subscriber_event
    from ai_news.models import Subscriber, SubscriberEventType, SubscriberStatus

    now = datetime.now(timezone.utc)
    n = 0

    async def add(created_at):
        nonlocal n
        n += 1
        sub = Subscriber(
            email=f"e{n}@x.example.net", email_normalized=f"e{n}@x.example.net",
            status=SubscriberStatus.ACTIVE, confirmed_at=now,
        )
        session.add(sub)
        await session.flush()
        ev = await record_subscriber_event(
            session, subscriber=sub,
            event=SubscriberEventType.SUBSCRIBED, source="web",
        )
        ev.created_at = created_at
    for i in range(last_24h):
        await add(now - timedelta(hours=1 + i % 20))
    for day in range(2, 15):
        for _ in range(per_day_prior):
            await add(now - timedelta(days=day))
    await session.flush()


@pytest.mark.asyncio
async def test_anomaly_fires_on_wave(session):
    await _seed_events(session, last_24h=8, per_day_prior=1)
    note = await signup_risk.check_signup_anomaly(session)
    assert note is not None and "8 signups" in note and "/admin" in note


@pytest.mark.asyncio
async def test_anomaly_quiet_on_normal_growth(session):
    # 4 in 24h vs ~2/day trailing: above average but under min AND factor.
    await _seed_events(session, last_24h=4, per_day_prior=2)
    assert await signup_risk.check_signup_anomaly(session) is None


@pytest.mark.asyncio
async def test_anomaly_min_floor_spares_young_list(session):
    # A young list's first organic burst (3 signups, zero history) stays quiet.
    await _seed_events(session, last_24h=config.SIGNUP_ANOMALY_MIN - 1, per_day_prior=0)
    assert await signup_risk.check_signup_anomaly(session) is None
