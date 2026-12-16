"""Observability + data-capture: /health, subscriber-event log, signup
attribution, the Mailgun deliverability webhook, and the /admin analytics.

Async tests drive the app via httpx ASGITransport (which does NOT run the
lifespan), so the app reuses the in-memory engine the `engine` fixture set up —
letting us seed DB state and read it back through the real handlers. HTTP-flow
tests use the sync TestClient (`client`) + the admin token to read aggregates.
"""

import hashlib
import hmac
import time
from datetime import date, datetime, timedelta, timezone

from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from ai_news import antispam, config, db
from ai_news.events import record_subscriber_event


def _tok():
    """A valid anti-spam token — every signup POST requires one (see antispam.py)."""
    return {"form_ts": antispam.new_challenge()[1]}
from ai_news.models import (
    Issue,
    IssueStatus,
    Subscriber,
    SubscriberEvent,
    SubscriberEventType,
    SubscriberList,
    SubscriberStatus,
)
from server.admin import _email_pseudonym
from server.review_routes import _apply_delivery_event
from server.routes import _attribution, _do_unsubscribe
from server.schemas import SubscribeRequest


def _utc(days_ago: float) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days_ago)


async def _get(path: str):
    from server.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.get(path)


async def _head(path: str):
    from server.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.head(path)


async def test_probe_targets_answer_head_not_405(engine):
    """A HEAD-probing uptime monitor must not read a 405 from a healthy
    service (the sibling products' access logs showed exactly that): / and
    /health (and /robots.txt) answer HEAD with headers only, GET unchanged."""
    for path, ctype in (("/health", "application/json"), ("/", "text/html"),
                        ("/robots.txt", "text/plain")):
        r = await _head(path)
        assert r.status_code == 200, path
        assert r.content == b"", path
        assert r.headers["content-type"].startswith(ctype), path
    assert (await _get("/health")).json()["status"] == "ok"


# --- /health ----------------------------------------------------------------


async def test_health_ok_reports_db_check(engine):
    r = await _get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service"] == "ai_news"
    assert body["checks"]["database"] == "ok"
    # No sent issue yet → no last_issue block.
    assert "last_issue" not in body


async def test_health_reports_deployed_version_when_published(engine, monkeypatch, tmp_path):
    """mono-deploy publishes the deployed commit to a world-readable file
    (the read-only monitor user can't read the repo checkout — it lives next
    to .env); /health surfaces it as ``version``. No file (dev, tests) → the
    field is omitted, never an error."""
    vf = tmp_path / "version"
    vf.write_text("d2505dbdabcd\n")
    monkeypatch.setattr(config, "VERSION_FILE", str(vf), raising=False)
    body = (await _get("/health")).json()
    assert body["version"] == "d2505dbdabcd"

    monkeypatch.setattr(config, "VERSION_FILE", str(tmp_path / "absent"), raising=False)
    body = (await _get("/health")).json()
    assert "version" not in body


async def test_health_reports_last_issue_and_staleness(engine, monkeypatch):
    monkeypatch.setattr(config, "HEALTH_MAX_ISSUE_AGE_HOURS", 26, raising=False)
    async with db.session_scope() as s:
        s.add(Issue(run_date=date(2026, 6, 1), status=IssueStatus.SENT,
                    subject="x", item_count=1, recipient_count=2, sent_at=_utc(3)))
    # 3 days old > 26h → stale.
    body = (await _get("/health")).json()
    assert body["last_issue"]["stale"] is True
    assert body["last_issue"]["age_hours"] > 26


async def test_health_fresh_issue_not_stale(engine, monkeypatch):
    monkeypatch.setattr(config, "HEALTH_MAX_ISSUE_AGE_HOURS", 26, raising=False)
    async with db.session_scope() as s:
        s.add(Issue(run_date=date(2026, 6, 1), status=IssueStatus.SENT,
                    subject="x", item_count=1, recipient_count=2, sent_at=_utc(0.1)))
    body = (await _get("/health")).json()
    assert body["last_issue"]["stale"] is False


async def test_health_null_sent_at_row_does_not_shadow_latest(engine, monkeypatch):
    """A SENT row with sent_at=NULL must be filtered out of the latest-send
    query: Postgres sorts NULLs FIRST on DESC, so without the isnot(None) guard
    such a row would shadow the real newest send and blank the staleness check."""
    monkeypatch.setattr(config, "HEALTH_MAX_ISSUE_AGE_HOURS", 26, raising=False)
    async with db.session_scope() as s:
        s.add(Issue(run_date=date(2026, 6, 2), status=IssueStatus.SENT,
                    subject="ghost", item_count=1, sent_at=None))
        s.add(Issue(run_date=date(2026, 6, 1), status=IssueStatus.SENT,
                    subject="real", item_count=1, recipient_count=2, sent_at=_utc(0.1)))
    body = (await _get("/health")).json()
    assert body["last_issue"]["run_date"] == "2026-06-01"
    assert body["last_issue"]["stale"] is False


async def test_health_503_when_db_down(engine):
    await db.dispose_db()  # factory gone → the SELECT 1 path fails
    r = await _get("/health")
    assert r.status_code == 503
    assert r.json()["checks"]["database"] == "down"


# --- attribution ------------------------------------------------------------


class _FakeReq:
    def __init__(self, headers=None):
        self.headers = headers or {}


def test_attribution_prefers_body_utm():
    body = SubscribeRequest(email="a@b.com", utm_source="newsletter", utm_medium="email")
    source, meta = _attribution(body, _FakeReq())
    assert source == "newsletter"
    assert meta["utm"] == {"utm_source": "newsletter", "utm_medium": "email"}


def test_attribution_falls_back_to_referer_header():
    req = _FakeReq({"referer": "https://x.com/p?utm_source=twitter&utm_campaign=launch"})
    source, meta = _attribution(SubscribeRequest(email="a@b.com"), req)
    assert source == "twitter"
    assert meta["utm"]["utm_campaign"] == "launch"
    assert meta["referrer"].startswith("https://x.com/")


def test_attribution_defaults_to_web():
    source, meta = _attribution(SubscribeRequest(email="a@b.com"), _FakeReq())
    assert source == "web"
    assert meta == {}


# --- event recording --------------------------------------------------------


async def _events(session, event=None):
    stmt = select(SubscriberEvent)
    if event is not None:
        stmt = stmt.where(SubscriberEvent.event == str(event))
    return (await session.execute(stmt)).scalars().all()


async def test_record_subscriber_event_writes_row(session):
    sub = Subscriber(email="a@b.com", email_normalized="a@b.com",
                     status=SubscriberStatus.ACTIVE)
    session.add(sub)
    await session.flush()
    await record_subscriber_event(
        session, subscriber=sub, event=SubscriberEventType.SUBSCRIBED,
        source="web", meta={"utm": {"utm_source": "x"}},
    )
    await session.flush()
    rows = await _events(session, SubscriberEventType.SUBSCRIBED)
    assert len(rows) == 1
    assert rows[0].subscriber_id == sub.id
    assert rows[0].meta["utm"]["utm_source"] == "x"


async def test_do_unsubscribe_records_event(session):
    sub = Subscriber(email="a@b.com", email_normalized="a@b.com",
                     status=SubscriberStatus.ACTIVE, unsubscribe_token="tok123")
    session.add(sub)
    await session.flush()
    # Returns the affected row (so the caller can name the list in its copy).
    assert await _do_unsubscribe("tok123", session, source="one-click") is sub
    assert sub.status == SubscriberStatus.UNSUBSCRIBED
    rows = await _events(session, SubscriberEventType.UNSUBSCRIBED)
    assert len(rows) == 1 and rows[0].source == "one-click"
    # Idempotent: a second call doesn't double-record.
    await _do_unsubscribe("tok123", session)
    assert len(await _events(session, SubscriberEventType.UNSUBSCRIBED)) == 1


# --- Mailgun deliverability events ------------------------------------------


async def _active_sub(session, email="x@y.com"):
    sub = Subscriber(email=email, email_normalized=email,
                     status=SubscriberStatus.ACTIVE)
    session.add(sub)
    await session.flush()
    return sub


async def test_hard_bounce_suppresses_and_records(session):
    sub = await _active_sub(session)
    await _apply_delivery_event(session, event="failed", recipient="x@y.com",
                                severity="permanent", reason="mailbox not found")
    assert sub.status == SubscriberStatus.UNSUBSCRIBED
    rows = await _events(session, SubscriberEventType.BOUNCED)
    assert len(rows) == 1 and rows[0].meta["severity"] == "permanent"


async def test_complaint_suppresses_and_records(session):
    sub = await _active_sub(session)
    await _apply_delivery_event(session, event="complained", recipient="x@y.com")
    assert sub.status == SubscriberStatus.UNSUBSCRIBED
    assert len(await _events(session, SubscriberEventType.COMPLAINED)) == 1


async def test_soft_bounce_does_not_suppress(session):
    sub = await _active_sub(session)
    await _apply_delivery_event(session, event="failed", recipient="x@y.com",
                                severity="temporary", reason="mailbox full")
    assert sub.status == SubscriberStatus.ACTIVE
    assert await _events(session) == []


async def _expire(session, recipient="x@y.com", **kw):
    """Mailgun's event for a message it stopped retrying, as prod received it
    on 2026-11-13: failed + permanent, reason "old", delivery-status code 602."""
    kw.setdefault("reason", "old")
    kw.setdefault("smtp_status", {"code": 602})
    await _apply_delivery_event(
        session, event="failed", recipient=recipient, severity="permanent", **kw)


async def _backdate(session, days_ago: float, event=SubscriberEventType.DELIVERY_EXPIRED):
    """Move the newest event of a kind into the past (the log stamps now())."""
    row = max(await _events(session, event), key=lambda r: r.created_at)
    row.created_at = _utc(days_ago)
    await session.flush()


async def test_expired_delivery_keeps_the_reader(session):
    """Mailgun's retries running out is not a hard bounce: nothing refused the
    address. Readers were once unsubscribed by it (#949)."""
    sub = await _active_sub(session)
    await _expire(session)
    assert sub.status == SubscriberStatus.ACTIVE and sub.unsubscribed_at is None
    assert await _events(session, SubscriberEventType.BOUNCED) == []
    (row,) = await _events(session, SubscriberEventType.DELIVERY_EXPIRED)
    assert row.subscriber_id == sub.id and row.source == "mailgun"
    assert row.meta == {
        "reason": "old", "severity": "permanent", "code": 602, "lists": ["digest"],
    }  # the row names the subscriber, so the address is not copied into meta


async def test_expired_delivery_is_read_from_either_field(session):
    """The reason label or Mailgun's code alone is enough; a real refusal with
    neither still suppresses."""
    a = await _active_sub(session, "a@y.com")
    b = await _active_sub(session, "b@y.com")
    c = await _active_sub(session, "c@y.com")
    await _expire(session, "a@y.com", reason="Old", smtp_status={})
    await _expire(session, "b@y.com", reason="", smtp_status={"code": 602})
    await _expire(session, "c@y.com", reason="bounce", smtp_status={"code": 550})
    assert a.status == SubscriberStatus.ACTIVE
    assert b.status == SubscriberStatus.ACTIVE
    assert c.status == SubscriberStatus.UNSUBSCRIBED


async def test_expired_deliveries_on_enough_days_suppress(session, monkeypatch):
    """An address whose mail expires day after day is unreachable: on the
    configured day it is suppressed like a bounce, and the event says why."""
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_SUPPRESS_DAYS", 3)
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_WINDOW_DAYS", 7)
    sub = await _active_sub(session)
    for days_ago in (2, 1):
        await _expire(session)
        await _backdate(session, days_ago)
    assert sub.status == SubscriberStatus.ACTIVE
    await _expire(session)  # the third distinct day
    assert sub.status == SubscriberStatus.UNSUBSCRIBED
    (bounce,) = await _events(session, SubscriberEventType.BOUNCED)
    assert bounce.meta["expired_days"] == 3 and bounce.meta["code"] == 602
    assert len(await _events(session, SubscriberEventType.DELIVERY_EXPIRED)) == 2


async def test_expired_deliveries_count_days_not_messages(session, monkeypatch):
    """An address on both lists gets two messages a day: one bad day is one."""
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_SUPPRESS_DAYS", 2)
    sub = await _active_sub(session)
    for _ in range(3):
        await _expire(session)
    assert sub.status == SubscriberStatus.ACTIVE
    assert len(await _events(session, SubscriberEventType.DELIVERY_EXPIRED)) == 3


async def test_expired_delivery_count_ignores_old_and_interrupted_runs(session, monkeypatch):
    """Only expiries inside the window count, and only back to the address's
    last event of another kind (here a reconfirming click)."""
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_SUPPRESS_DAYS", 2)
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_WINDOW_DAYS", 7)
    sub = await _active_sub(session)
    await _expire(session)
    await _backdate(session, 8)  # outside the window
    await _expire(session)
    assert sub.status == SubscriberStatus.ACTIVE
    await _backdate(session, 3)
    await record_subscriber_event(
        session, subscriber=sub, event=SubscriberEventType.RECONFIRMED, source="email-confirm")
    await session.flush()
    await _backdate(session, 2, SubscriberEventType.RECONFIRMED)
    await _expire(session)  # one expiry since the click
    assert sub.status == SubscriberStatus.ACTIVE


async def test_expired_delivery_window_is_calendar_days(session, monkeypatch):
    """The window is N UTC dates ending today and opens at midnight: the last
    second of the date before it is outside, the first second of its first
    date is inside. A rolling now-minus-N-days cutoff reached into an (N+1)th
    date, so "5 days in 7" was 5 in up to 8."""
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_SUPPRESS_DAYS", 2)
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_WINDOW_DAYS", 3)
    sub = await _active_sub(session)
    today = datetime.now(timezone.utc).date()
    opens = datetime.combine(
        today - timedelta(days=2), datetime.min.time(), tzinfo=timezone.utc)
    await _expire(session)
    (first,) = await _events(session, SubscriberEventType.DELIVERY_EXPIRED)
    first.created_at = opens - timedelta(seconds=1)
    await session.flush()
    await _expire(session)  # the fourth date back is not in a 3-day window
    assert sub.status == SubscriberStatus.ACTIVE
    first.created_at = opens + timedelta(seconds=1)
    await session.flush()
    await _expire(session)  # the window's first date and today: two days
    assert sub.status == SubscriberStatus.UNSUBSCRIBED
    (bounce,) = await _events(session, SubscriberEventType.BOUNCED)
    assert bounce.meta["expired_days"] == 2


async def test_expired_deliveries_on_both_lists_are_one_address(session, monkeypatch):
    """An address on the digest and the raw feed: the day's two expired
    messages are one day, both memberships are kept, and the day that reaches
    the threshold suppresses both with one bounce."""
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_SUPPRESS_DAYS", 2)
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_WINDOW_DAYS", 7)
    digest = await _active_sub(session)
    raw = Subscriber(email="x@y.com", email_normalized="x@y.com",
                     status=SubscriberStatus.ACTIVE, list_key=SubscriberList.RAW)
    session.add(raw)
    await session.flush()
    await _expire(session)  # the digest
    await _expire(session)  # the raw feed, the same morning
    assert digest.status == raw.status == SubscriberStatus.ACTIVE
    rows = await _events(session, SubscriberEventType.DELIVERY_EXPIRED)
    assert [r.subscriber_id for r in rows] == [digest.id, digest.id]
    assert all(r.meta["lists"] == ["digest", "raw"] for r in rows)
    for r in rows:
        r.created_at = _utc(1)
    await session.flush()
    await _expire(session)  # the second day
    assert digest.status == raw.status == SubscriberStatus.UNSUBSCRIBED
    (bounce,) = await _events(session, SubscriberEventType.BOUNCED)
    assert bounce.meta["expired_days"] == 2
    assert bounce.meta["lists"] == ["digest", "raw"]


async def test_unmatched_expired_delivery_is_not_a_bounce(session):
    """A note or test send to a non-subscriber that expired: recorded with the
    address in meta (there is no row to name it), and nobody counted as lost."""
    await _expire(session, "ghost@nowhere.com")
    assert await _events(session, SubscriberEventType.BOUNCED) == []
    (row,) = await _events(session, SubscriberEventType.DELIVERY_EXPIRED)
    assert row.subscriber_id is None and row.meta["email"] == "ghost@nowhere.com"


async def test_delivered_is_noop(session):
    sub = await _active_sub(session)
    await _apply_delivery_event(session, event="delivered", recipient="x@y.com")
    assert sub.status == SubscriberStatus.ACTIVE
    assert await _events(session) == []


async def test_unmatched_bounce_still_recorded(session):
    await _apply_delivery_event(session, event="complained", recipient="ghost@nowhere.com")
    rows = await _events(session, SubscriberEventType.COMPLAINED)
    assert len(rows) == 1 and rows[0].subscriber_id is None
    assert rows[0].meta["email"] == "ghost@nowhere.com"


# --- HTTP flow + /admin/api/analytics ---------------------------------------


def _hdr(token="secret"):
    return {"X-Admin-Token": token}


_SIGNING_KEY = "whk-test"


def _mg_event(event: str, recipient: str, **extra) -> dict:
    """A validly-signed Mailgun event payload (the webhook is fail-closed without
    a signing key, so HTTP-level tests must sign — see _SIGNING_KEY)."""
    ts = str(int(time.time()))
    tok = "tok"
    sig = hmac.new(_SIGNING_KEY.encode(), f"{ts}{tok}".encode(), hashlib.sha256).hexdigest()
    return {
        "signature": {"timestamp": ts, "token": tok, "signature": sig},
        "event-data": {"event": event, "recipient": recipient, **extra},
    }


def test_signup_attribution_flows_to_analytics(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    r = client.post("/subscribe", json={**_tok(), "email": "a@b.example.net", "utm_source": "newsletter"})
    assert r.json()["ok"] is True

    a = client.get("/admin/api/analytics", headers=_hdr()).json()
    assert a["active_subscribers"] == 1
    assert a["totals"]["subscribed"] == 1
    assert a["totals"]["gained"] == 1
    sources = {s["source"]: s["count"] for s in a["signups_by_source"]}
    assert sources.get("newsletter") == 1
    assert len(a["series"]) == a["window_days"]


def test_churn_shows_in_analytics(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", _SIGNING_KEY)
    client.post("/subscribe", json={**_tok(), "email": "a@b.example.net"})
    # A spam complaint is a churn event (and auto-suppresses the subscriber).
    r = client.post("/webhooks/mailgun/events", json=_mg_event("complained", "a@b.example.net"))
    assert r.status_code == 200
    a = client.get("/admin/api/analytics", headers=_hdr()).json()
    assert a["active_subscribers"] == 0
    assert a["deliverability"]["complained"] == 1
    assert a["totals"]["lost"] == 1
    assert a["totals"]["net"] == 0  # +1 signup, -1 complaint


def test_mailgun_webhook_hard_bounce_suppresses(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", _SIGNING_KEY)
    client.post("/subscribe", json={**_tok(), "email": "bounce@b.example.net"})
    r = client.post("/webhooks/mailgun/events", json=_mg_event(
        "failed", "bounce@b.example.net", severity="permanent", reason="no such user"))
    assert r.status_code == 200
    a = client.get("/admin/api/analytics", headers=_hdr()).json()
    assert a["active_subscribers"] == 0
    assert a["deliverability"]["bounced"] == 1


def test_mailgun_webhook_expired_delivery_is_listed_not_lost(client, monkeypatch):
    """The whole path, from Mailgun's payload: the reader stays active, the
    week's totals lose nobody, and the churn endpoint and report list the
    expiry beside the departures without the address."""
    from scripts.churn_report import render_report

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", _SIGNING_KEY)
    client.post("/subscribe", json={**_tok(), "email": "slow@hotmail.com"})
    r = client.post("/webhooks/mailgun/events", json=_mg_event(
        "failed", "slow@hotmail.com", severity="permanent", reason="old",
        **{"delivery-status": {"code": 602, "message": "Too old"}}))
    assert r.status_code == 200
    a = client.get("/admin/api/analytics", headers=_hdr()).json()
    assert a["active_subscribers"] == 1
    assert a["totals"]["lost"] == 0 and a["deliverability"]["bounced"] == 0
    c = client.get("/admin/api/churn", headers=_hdr()).json()
    assert c["departed"] == [] and c["summary"]["departed"] == 0
    (row,) = c["delivery_expired"]
    assert row["id"] == _email_pseudonym("slow@hotmail.com")
    assert row["list"] == "digest" and row["still_active"] is True
    assert row["email_domain"] == "hotmail.com"
    assert "email" not in set(_walk(c)) and "slow" not in str(c)
    text = render_report(c, a)
    assert (f"Expired deliveries: 1 — {row['id']} ×1 (hotmail.com) "
            "(Mailgun's retries ran out; reader kept, not a departure)") in text
    assert "No departures in the window." in text
    # A week with none, or an older server's payload with no such key: no
    # line at all (a weekly "Expired deliveries: 0" is noise in the issue).
    older = {k: v for k, v in c.items() if k != "delivery_expired"}
    assert "Expired deliveries" not in render_report(older, a)
    assert "Expired deliveries" not in render_report({**c, "delivery_expired": []}, a)


def test_churn_reason_names_a_run_of_expired_deliveries(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", _SIGNING_KEY)
    monkeypatch.setattr(config, "DELIVERY_EXPIRED_SUPPRESS_DAYS", 1)
    client.post("/subscribe", json={**_tok(), "email": "gone@b.example.net"})
    client.post("/webhooks/mailgun/events", json=_mg_event(
        "failed", "gone@b.example.net", severity="permanent", reason="old",
        **{"delivery-status": {"code": 602}}))
    c = client.get("/admin/api/churn", headers=_hdr()).json()
    (row,) = c["departed"]
    assert row["event"] == "bounced"
    assert row["reason"] == "permanent: old: SMTP 602: expired on 1 days"
    assert c["delivery_expired"] == []


def test_mailgun_webhook_failclosed_without_signing_key(client, monkeypatch):
    # No signing key → the destructive webhook acknowledges but does NOT suppress.
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "")
    client.post("/subscribe", json={**_tok(), "email": "safe@b.example.net"})
    r = client.post("/webhooks/mailgun/events", json=_mg_event("complained", "safe@b.example.net"))
    assert r.status_code == 200
    a = client.get("/admin/api/analytics", headers=_hdr()).json()
    assert a["active_subscribers"] == 1  # untouched
    assert a["deliverability"]["complained"] == 0


def test_analytics_totals_reconcile_with_series(client, monkeypatch):
    # The off-by-one fix: sum of the daily series net == headline totals net.
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    for e in ("a@b.example.net", "c@d.example.net", "e@f.example.net"):
        client.post("/subscribe", json={**_tok(), "email": e})
    a = client.get("/admin/api/analytics", headers=_hdr()).json()
    assert sum(d["net"] for d in a["series"]) == a["totals"]["net"] == 3


def test_analytics_requires_admin_token(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    assert client.get("/admin/api/analytics").status_code == 401


# --- /admin/api/churn + scripts/churn_report.py -----------------------------


def _unsub_token(tmp_path, email: str) -> str:
    """The unsubscribe token of a signup made through `client` — read straight
    from its temp SQLite file (no endpoint exposes tokens, by design)."""
    import sqlite3

    with sqlite3.connect(tmp_path / "test.db") as conn:
        row = conn.execute(
            "SELECT unsubscribe_token FROM subscribers WHERE email = ?", (email,)
        ).fetchone()
    assert row, f"no subscriber row for {email}"
    return row[0]


def _walk(obj):
    """Every dict key in a JSON payload, recursively."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def test_churn_unsubscribe_row_is_pseudonymous_with_signup_utm(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    client.post("/subscribe", json={**_tok(), "email": "leaver@gmail.com",
                                     "utm_source": "newsletter", "utm_medium": "email"})
    r = client.post("/unsubscribe", params={"token": _unsub_token(tmp_path, "leaver@gmail.com")})
    assert r.status_code == 200

    c = client.get("/admin/api/churn", headers=_hdr()).json()
    assert c["window_days"] == 7
    assert c["active_subscribers"] == 0
    assert len(c["departed"]) == 1
    row = c["departed"][0]
    assert row["event"] == "unsubscribed"
    assert row["source"] == "web"
    assert row["list"] == "digest"
    assert row["signup_source"] == "newsletter"
    assert row["signup_utm"] == {"utm_source": "newsletter", "utm_medium": "email"}
    assert row["reason"] is None
    assert row["tenure_days"] >= 0
    # Both are ISO timestamps (SQLite's server-side created_at is second-
    # precision, so the two can straddle a second boundary — hence the >= 0).
    assert row["signed_up_at"].endswith("+00:00") and row["left_at"].endswith("+00:00")
    # Stable pseudonym, never the address: 8 hex chars of a keyed HMAC of the
    # normalized address — NOT a bare sha256 prefix, which a reader of the
    # report could recompute for a guessed address.
    assert len(row["id"]) == 8 and int(row["id"], 16) >= 0
    assert row["id"] == _email_pseudonym("leaver@gmail.com")
    assert row["id"] != hashlib.sha256(b"leaver@gmail.com").hexdigest()[:8]
    assert "email" not in set(_walk(c))
    assert "leaver" not in r.text and "leaver@gmail.com" not in str(c)


def test_churn_complaint_carries_reason_and_severity(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", _SIGNING_KEY)
    client.post("/subscribe", json={**_tok(), "email": "cranky@b.example.net"})
    r = client.post("/webhooks/mailgun/events", json=_mg_event(
        "complained", "cranky@b.example.net", severity="permanent", reason="spam button"))
    assert r.status_code == 200
    c = client.get("/admin/api/churn", headers=_hdr()).json()
    (row,) = c["departed"]
    assert row["event"] == "complained"
    assert row["source"] == "mailgun"
    assert row["reason"] == "permanent: spam button"
    assert row["signup_utm"] == {}
    assert "email" not in set(_walk(c))  # the webhook meta holds the address


def test_churn_unmatched_bounce_is_pseudonymised_from_meta(client, monkeypatch):
    """A hard bounce for an address we never had a row for is still recorded
    (subscriber_id NULL, address only in event.meta) — the one branch where a
    regression would put a raw address into a public issue."""
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", _SIGNING_KEY)
    r = client.post("/webhooks/mailgun/events", json=_mg_event(
        "failed", "Ghost@Example.org", severity="permanent", reason="no such user"))
    assert r.status_code == 200
    c = client.get("/admin/api/churn", headers=_hdr()).json()
    (row,) = c["departed"]
    assert row["event"] == "bounced"
    assert row["list"] is None and row["tenure_days"] is None and row["signed_up_at"] is None
    assert row["reason"] == "permanent: no such user"
    assert row["email_domain"] == "other"
    # Pseudonym is of the NORMALISED address (stable across weeks + casing)
    assert row["id"] == _email_pseudonym("ghost@example.org")
    body = str(c).lower()
    assert "ghost" not in body and "example.org" not in body
    assert "email" not in set(_walk(c))


def test_churn_buckets_email_domains(client, monkeypatch, tmp_path):
    """Public mailbox providers pass through; anything else (an employer, a
    department) would identify the person, so it's bucketed as "other"."""
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    for email in ("p@gmail.com", "q@b.example.net"):
        client.post("/subscribe", json={**_tok(), "email": email})
        client.post("/unsubscribe", params={"token": _unsub_token(tmp_path, email)})
    c = client.get("/admin/api/churn", headers=_hdr()).json()
    domains = {r["id"]: r["email_domain"] for r in c["departed"]}
    assert domains[_email_pseudonym("p@gmail.com")] == "gmail.com"
    assert domains[_email_pseudonym("q@b.example.net")] == "other"
    assert "b.example.net" not in str(c)


def test_churn_summary_reconciles_with_departed(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", _SIGNING_KEY)
    for email in ("u1@gmail.com", "u2@b.example.net", "stay@b.example.net", "bounce@b.example.net"):
        client.post("/subscribe", json={**_tok(), "email": email})
    for email in ("u1@gmail.com", "u2@b.example.net"):
        client.post("/unsubscribe", params={"token": _unsub_token(tmp_path, email)})
    client.post("/webhooks/mailgun/events", json=_mg_event(
        "failed", "bounce@b.example.net", severity="permanent", reason="no such user"))

    c = client.get("/admin/api/churn", headers=_hdr()).json()
    s = c["summary"]
    n = len(c["departed"])
    assert n == 3 == s["departed"]
    assert sum(s["by_event"].values()) == n
    assert s["by_event"] == {"unsubscribed": 2, "bounced": 1, "complained": 0}
    assert sum(s["by_list"].values()) == n and s["by_list"] == {"digest": 3}
    assert sum(s["by_source"].values()) == n and s["by_source"] == {"web": 2, "mailgun": 1}
    assert sum(s["tenure_buckets"].values()) == n
    assert s["tenure_buckets"]["<1d"] == 3
    assert s["median_tenure_days"] == 0
    assert s["resubscribed_in_window"] == 0
    assert s["active_subscribers"] == c["active_subscribers"] == 1
    # Newest first.
    lefts = [r["left_at"] for r in c["departed"]]
    assert lefts == sorted(lefts, reverse=True)
    # Reconciles with the analytics totals for the same window.
    a = client.get("/admin/api/analytics", headers=_hdr(), params={"days": 7}).json()
    assert a["totals"]["lost"] == n


def test_churn_requires_admin_token(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    assert client.get("/admin/api/churn").status_code == 401
    assert client.get("/admin/api/churn", headers=_hdr("nope")).status_code == 401
    assert client.get("/admin/api/churn", headers=_hdr()).status_code == 200


def test_churn_report_renders_without_http():
    from scripts.churn_report import render_report

    churn = {
        "window_days": 2,
        "active_subscribers": 41,
        "departed": [{
            "id": "deadbeef", "event": "unsubscribed", "source": "one-click",
            "list": "digest", "signed_up_at": "2026-08-01T00:00:00+00:00",
            "left_at": "2026-09-07T10:00:00+00:00", "tenure_days": 37,
            "signup_source": "newsletter", "signup_utm": {"utm_source": "newsletter"},
            "reason": None, "email_domain": "gmail.com",
        }],
        "summary": {
            "departed": 1,
            "by_event": {"unsubscribed": 1, "bounced": 0, "complained": 0},
            "by_list": {"digest": 1}, "by_source": {"one-click": 1},
            "tenure_buckets": {"<1d": 0, "1-7d": 0, "8-30d": 0, "31-90d": 1, ">90d": 0},
            "median_tenure_days": 37, "resubscribed_in_window": 0,
            "active_subscribers": 41,
        },
    }
    day = {"subscribed": 0, "resubscribed": 0, "unsubscribed": 0, "bounced": 0, "complained": 0}
    analytics = {
        "window_days": 2, "active_subscribers": 41,
        "totals": {**day, "subscribed": 2, "unsubscribed": 1, "gained": 2, "lost": 1, "net": 1},
        "series": [
            {"date": "2026-09-06", **day, "subscribed": 2, "net": 2},
            {"date": "2026-09-07", **day, "unsubscribed": 1, "net": -1},
        ],
        "signups_by_source": [{"source": "web", "count": 1}, {"source": "newsletter", "count": 1}],
    }
    text = render_report(churn, analytics)
    assert "- gained by source: web 1, newsletter 1" in text
    # An older payload without the key still renders.
    assert "- gained by source: none" in render_report(
        churn, {k: v for k, v in analytics.items() if k != "signups_by_source"})
    # A source is a visitor's utm_source: it can't close the issue's code fence,
    # break the line, or forge an extra "source count" entry with a comma.
    # Sources that sanitize to the same key are summed.
    hostile = render_report(churn, {**analytics, "signups_by_source": [
        {"source": "```\n## pwned", "count": 1},
        {"source": "x 99, web", "count": 1},
        {"source": "web", "count": 2},
        {"source": "web\n", "count": 3},
    ]})
    line = next(ln for ln in hostile.splitlines() if ln.startswith("- gained by source:"))
    assert line == "- gained by source: ''' ## pwned 1, x 99; web 1, web 5"
    assert "```" not in hostile and "\n## pwned" not in hostile
    assert "last 2 days (to 2026-09-07 UTC)" in text
    assert "Active digest subscribers: 41" in text
    assert "+2 gained / -1 lost / net +1" in text
    assert "prior window: n/a" in text
    assert "| deadbeef | 2026-09-07 | unsubscribed | digest | one-click | 37d | newsletter | utm_source=newsletter | - | gmail.com |" in text
    assert "31-90d 1" in text and "median 37d" in text
    assert "2026-09-06  2  0\n2026-09-07  0  1\n" in text

    # A 2N-day series: its first N points are the prior window.
    wide = {"series": [
        {"date": "2026-09-04", **day, "subscribed": 3},
        {"date": "2026-09-05", **day, "bounced": 1},
        *analytics["series"],
    ]}
    assert "prior window: +3 / -1 / net +2" in render_report(churn, analytics, wide)
    # Deterministic.
    assert render_report(churn, analytics, wide) == render_report(churn, analytics, wide)
    # Every departure here had a subscriber row → no "Unmatched" call-out.
    assert "Unmatched:" not in text


def test_churn_report_calls_out_unmatched_departures():
    """A bounce for an address with no subscriber row (an author note or a
    test send) renders with no list/tenure and is counted in "lost" — the
    report must say so, or it reads as a reader leaving (2026-09-11)."""
    from scripts.churn_report import render_report

    matched = {
        "id": "deadbeef", "event": "unsubscribed", "source": "web", "list": "digest",
        "signed_up_at": "2026-07-23T00:00:00+00:00", "left_at": "2026-09-10T10:00:00+00:00",
        "tenure_days": 49, "signup_source": "web", "signup_utm": {}, "reason": None,
        "email_domain": "gmail.com",
    }
    unmatched = {
        "id": "f24d2694", "event": "bounced", "source": "mailgun", "list": None,
        "signed_up_at": None, "left_at": "2026-09-07T10:00:00+00:00", "tenure_days": None,
        "signup_source": None, "signup_utm": {}, "reason": "permanent: bounce",
        "email_domain": "other",
    }
    churn = {
        "window_days": 7, "active_subscribers": 120, "departed": [matched, unmatched],
        "summary": {
            "departed": 2, "by_event": {"unsubscribed": 1, "bounced": 1, "complained": 0},
            "by_list": {"digest": 1, "unknown": 1}, "by_source": {"web": 1, "mailgun": 1},
            "tenure_buckets": {"<1d": 0, "1-7d": 0, "8-30d": 0, "31-90d": 1, ">90d": 0},
            "median_tenure_days": 49, "resubscribed_in_window": 0, "active_subscribers": 120,
        },
    }
    day = {"subscribed": 0, "resubscribed": 0, "unsubscribed": 0, "bounced": 0, "complained": 0}
    series = [{"date": f"2026-09-{d:02d}", **day} for d in range(4, 11)]
    series[0].update(subscribed=3)
    series[3].update(subscribed=4, bounced=1)
    series[6].update(unsubscribed=1)
    analytics = {"window_days": 7, "active_subscribers": 120,
                 "totals": {"gained": 7, "lost": 2, "net": 5}, "series": series}
    text = render_report(churn, analytics)
    assert "last 7 days (to 2026-09-10 UTC)" in text
    headline = "Departures: 2 (unsubscribed 1, bounced 1, complained 0); resubscribed: 0\n"
    unmatched_line = "Unmatched: 1 of 2 (bounced 1) — no subscriber row for these addresses"
    assert headline in text
    assert unmatched_line in text
    assert "not list churn" in text
    # The call-out sits right under the Departures headline, above the table.
    assert text.index(headline) < text.index(unmatched_line) < text.index("## Departures")
    # The table row itself is unchanged: list/tenure/signup read as "-".
    assert "| f24d2694 | 2026-09-07 | bounced | - | mailgun | - | - | - | permanent: bounce | other |" in text
    # The headline still reconciles with analytics' lost total.
    assert "-2 lost" in text
    assert "2026-09-07  4  1\n" in text

    # The event names come from the unmatched rows, not a fixed label: a
    # Mailgun-side `unsubscribed` for an unknown address (recorded with no
    # subscriber by review_routes._apply_delivery_event) must not read as a
    # bounce.
    ghost_unsub = {**unmatched, "id": "0badf00d", "event": "unsubscribed", "reason": None,
                   "left_at": "2026-09-08T10:00:00+00:00"}
    churn2 = {**churn, "departed": [matched, ghost_unsub, unmatched],
              "summary": {**churn["summary"], "departed": 3,
                          "by_event": {"unsubscribed": 2, "bounced": 1, "complained": 0},
                          "by_list": {"digest": 1, "unknown": 2}}}
    text2 = render_report(churn2, analytics)
    assert "Unmatched: 2 of 3 (unsubscribed 1, bounced 1) — " in text2
    assert "bounced/complained" not in text2


def test_churn_report_prefers_the_read_only_token(monkeypatch):
    """The script takes the read-only admin token first (the one CI and
    sessions should hold), the full one second, and neither is a clean exit 2."""
    import pytest

    from scripts import churn_report

    seen = []

    class _Stop(Exception):
        pass

    class _Client:
        def __init__(self, *, headers, **kw):
            seen.append(headers["X-Admin-Token"])
            raise _Stop

    monkeypatch.setattr(churn_report.httpx, "Client", _Client)
    monkeypatch.delenv("AINEWS_ADMIN_READ_TOKEN", raising=False)
    monkeypatch.delenv("AINEWS_ADMIN_TOKEN", raising=False)
    assert churn_report.main([]) == 2
    monkeypatch.setenv("AINEWS_ADMIN_TOKEN", "full-one")
    monkeypatch.setenv("AINEWS_ADMIN_READ_TOKEN", " read-one ")
    with pytest.raises(_Stop):
        churn_report.main([])
    monkeypatch.setenv("AINEWS_ADMIN_READ_TOKEN", "")
    with pytest.raises(_Stop):
        churn_report.main([])
    assert seen == ["read-one", "full-one"]
