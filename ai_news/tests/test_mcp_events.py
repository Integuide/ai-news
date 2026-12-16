"""MCP Events (ai_news/mcp_events.py): the edition.published subscription
lifecycle and the delivery dispatcher, over SQLite with a mock webhook
transport (conftest's ``webhook_capture``)."""

import base64
import hashlib
import hmac
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import select

from ai_news import config, mcp_events
from ai_news.mcp_events import EventError
from ai_news.models import Issue, IssueStatus, Item, ItemStatus, McpEventSubscription

T0 = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
SECRET = "whsec_" + base64.b64encode(b"s" * 32).decode()
SECRET2 = "whsec_" + base64.b64encode(b"t" * 32).decode()
URL = "https://receiver.example.com/mcp-events/callback_123"


@pytest.fixture
def clock(monkeypatch):
    """Pin mcp_events' notion of now; ``clock.now`` is settable."""
    class Clock:
        now = T0

    c = Clock()
    monkeypatch.setattr(mcp_events, "_now", lambda: c.now)
    return c


def _params(url=URL, secret=SECRET, arguments=None, **extra):
    return {
        "name": "edition.published",
        "arguments": arguments if arguments is not None else {},
        "delivery": {"mode": "webhook", "url": url, "secret": secret},
        "cursor": None,
        **extra,
    }


async def _subs(session):
    return (await session.execute(select(McpEventSubscription))).scalars().all()


async def _edition(session, *, sent_at, run_date=None, titles=("Story A", "Story B"),
                   blurb="Why it matters.", status=IssueStatus.SENT):
    issue = Issue(
        run_date=run_date or sent_at.date(), status=status,
        subject="Digest: " + ", ".join(titles), sent_at=sent_at, item_count=len(titles),
    )
    session.add(issue)
    await session.flush()
    for pos, title in enumerate(titles):
        session.add(Item(
            url=f"https://src.example/{issue.id}/{pos}", title=title, blurb=blurb,
            relevance_score=80, categories={}, status=ItemStatus.INCLUDED,
            issue_id=issue.id, position=pos,
        ))
    await session.flush()
    return issue


def _signed_by(request, secret) -> bool:
    key = base64.b64decode(secret.removeprefix("whsec_"))
    signed = (f"{request.headers['webhook-id']}.{request.headers['webhook-timestamp']}.".encode()
              + request.content)
    want = "v1," + base64.b64encode(hmac.new(key, signed, hashlib.sha256).digest()).decode()
    return want in request.headers["webhook-signature"].split(" ")


# --- catalogue + arguments ----------------------------------------------------------


def test_list_events_describes_edition_published():
    events = mcp_events.list_events()["events"]
    assert [e["name"] for e in events] == ["edition.published"]
    e = events[0]
    assert e["delivery"] == ["webhook"]
    assert set(e["inputSchema"]["properties"]) == {"topic"}
    assert set(e["payloadSchema"]["required"]) == {"edition_date", "title", "url", "stories"}


def test_blank_topic_is_the_same_subscription_as_none():
    assert mcp_events.canonical_arguments("edition.published", {"topic": "  "}) == {}
    assert mcp_events.canonical_arguments("edition.published", None) == {}
    assert mcp_events.canonical_arguments("edition.published", {"topic": " export   controls "}) == {
        "topic": "export controls"}


@pytest.mark.parametrize("name,args,code", [
    ("edition.deleted", {}, mcp_events.INVALID_PARAMS),
    ("edition.published", {"colour": "red"}, mcp_events.INVALID_PARAMS),
    ("edition.published", {"topic": 7}, mcp_events.INVALID_PARAMS),
    ("edition.published", {"topic": "x" * 201}, mcp_events.INVALID_PARAMS),
    ("edition.published", {"topic": "after:2026-01-01"}, mcp_events.INVALID_PARAMS),
    ("edition.published", ["topic"], mcp_events.INVALID_PARAMS),
])
def test_bad_arguments_are_refused(name, args, code):
    with pytest.raises(EventError) as exc:
        mcp_events.canonical_arguments(name, args)
    assert exc.value.code == code


def test_subscription_key_is_deterministic_and_order_free():
    a = mcp_events.subscription_key("edition.published", {"topic": "x"}, URL)
    assert a == mcp_events.subscription_key("edition.published", {"topic": "x"}, URL)
    assert a != mcp_events.subscription_key("edition.published", {}, URL)
    assert a != mcp_events.subscription_key("edition.published", {"topic": "x"}, URL + "2")
    assert a.startswith("sub_")


# --- subscribe ---------------------------------------------------------------------------


async def test_subscribe_verifies_the_callback_then_stores_it(session, webhook_capture, clock):
    result = await mcp_events.subscribe(session, _params())
    key = mcp_events.subscription_key("edition.published", {}, URL)
    assert result == {
        "id": key,
        "refreshBefore": (T0 + timedelta(seconds=config.MCP_EVENTS_DEFAULT_TTL_S)).isoformat().replace("+00:00", "Z"),
        "cursor": None,
        "truncated": False,
    }
    [req] = webhook_capture.verifications
    assert req.headers["x-mcp-subscription-id"] == key
    assert req.headers["webhook-id"].startswith("msg_verification_")
    assert _signed_by(req, SECRET)
    [row] = await _subs(session)
    assert row.callback_url == URL and row.secret == SECRET and row.arguments == {}


@pytest.mark.parametrize("respond,reason", [
    (lambda req: httpx.Response(200, json={"challenge": "wrong"}), "challenge_failed"),
    (lambda req: httpx.Response(200, text="ok"), "challenge_failed"),
    (lambda req: httpx.Response(500), "http_error"),
])
async def test_subscribe_refuses_a_callback_that_fails_the_challenge(
    session, webhook_capture, clock, respond, reason,
):
    webhook_capture.respond = respond
    with pytest.raises(EventError) as exc:
        await mcp_events.subscribe(session, _params())
    assert exc.value.code == mcp_events.CALLBACK_ENDPOINT_ERROR
    assert exc.value.data["reason"] == reason
    assert await _subs(session) == []


@pytest.mark.parametrize("params,code,reason", [
    (_params(secret="not-a-secret"), mcp_events.INVALID_PARAMS, "invalid_secret"),
    (_params(url="http://receiver.example.com/cb"), mcp_events.CALLBACK_ENDPOINT_ERROR, "insecure_url"),
    (_params(url="https://127.0.0.1/cb"), mcp_events.CALLBACK_ENDPOINT_ERROR, "invalid_url"),
    (_params(url="https://localhost/cb"), mcp_events.CALLBACK_ENDPOINT_ERROR, "blocked_address"),
    # urlsplit passes it and httpx won't build it: a refusal, not an unhandled error.
    (_params(url="https://receiver.example.com/cb\x01"), mcp_events.CALLBACK_ENDPOINT_ERROR, "invalid_url"),
    ({**_params(), "delivery": {"mode": "poll"}}, mcp_events.INVALID_PARAMS, "unsupported_delivery"),
])
async def test_subscribe_refuses_bad_delivery(session, webhook_capture, clock, params, code, reason):
    with pytest.raises(EventError) as exc:
        await mcp_events.subscribe(session, params)
    assert exc.value.code == code
    assert (exc.value.data or {}).get("reason") == reason
    assert webhook_capture.requests == []


async def test_subscribe_refuses_a_callback_that_resolves_private(session, webhook_capture, public_dns, clock):
    public_dns["receiver.example.com"] = ["10.0.0.9"]
    with pytest.raises(EventError) as exc:
        await mcp_events.subscribe(session, _params())
    assert exc.value.data["reason"] == "blocked_address"
    assert webhook_capture.requests == []


async def test_refresh_with_the_same_secret_skips_the_challenge(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params())
    clock.now = T0 + timedelta(days=3)
    result = await mcp_events.subscribe(session, _params())
    assert len(webhook_capture.verifications) == 1
    [row] = await _subs(session)
    assert result["refreshBefore"].startswith((clock.now + timedelta(days=7)).date().isoformat())
    assert mcp_events.to_utc(row.expires_at) == clock.now + timedelta(seconds=config.MCP_EVENTS_DEFAULT_TTL_S)


async def test_a_new_secret_is_always_reverified_and_rotated(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params())
    clock.now = T0 + timedelta(hours=1)
    await mcp_events.subscribe(session, _params(secret=SECRET2))
    assert len(webhook_capture.verifications) == 2
    assert _signed_by(webhook_capture.verifications[1], SECRET2)
    [row] = await _subs(session)
    assert row.secret == SECRET2 and row.previous_secret == SECRET


async def test_a_secret_swap_the_callback_does_not_confirm_changes_nothing(session, webhook_capture, clock):
    # Without auth, knowing a callback URL must not let anyone re-key it.
    await mcp_events.subscribe(session, _params())
    webhook_capture.respond = lambda req: httpx.Response(401)
    with pytest.raises(EventError):
        await mcp_events.subscribe(session, _params(secret=SECRET2))
    [row] = await _subs(session)
    assert row.secret == SECRET


async def test_reverification_after_the_cache_window(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params(ttlMs=30 * 24 * 3600 * 1000))
    clock.now = T0 + timedelta(seconds=config.MCP_EVENTS_VERIFY_CACHE_S + 60)
    await mcp_events.subscribe(session, _params())
    assert len(webhook_capture.verifications) == 2


@pytest.mark.parametrize("ttl_ms,granted_s", [
    (1000, config.MCP_EVENTS_MIN_TTL_S),
    (10**12, config.MCP_EVENTS_MAX_TTL_S),
    (2 * 24 * 3600 * 1000, 2 * 24 * 3600),
    (None, config.MCP_EVENTS_DEFAULT_TTL_S),   # "no expiry" is not granted
])
async def test_ttl_is_clamped_and_never_unbounded(session, webhook_capture, clock, ttl_ms, granted_s):
    result = await mcp_events.subscribe(session, _params(ttlMs=ttl_ms))
    want = T0 + timedelta(seconds=granted_s)
    assert result["refreshBefore"] == want.isoformat().replace("+00:00", "Z")


async def test_capacity_cap_refuses_new_subscriptions_not_refreshes(session, webhook_capture, clock, monkeypatch):
    monkeypatch.setattr(config, "MCP_EVENTS_MAX_SUBSCRIPTIONS", 1)
    await mcp_events.subscribe(session, _params())
    with pytest.raises(EventError) as exc:
        await mcp_events.subscribe(session, _params(url=URL + "_other"))
    assert exc.value.code == mcp_events.CAPACITY_ERROR
    await mcp_events.subscribe(session, _params())  # the existing one still refreshes


async def test_verification_is_rate_limited_per_host(session, webhook_capture, clock, monkeypatch):
    monkeypatch.setattr(config, "MCP_EVENTS_VERIFY_PER_SITE_PER_MIN", 2)
    await mcp_events.subscribe(session, _params(url=URL + "1"))
    await mcp_events.subscribe(session, _params(url=URL + "2"))
    with pytest.raises(EventError) as exc:
        await mcp_events.subscribe(session, _params(url=URL + "3"))
    assert exc.value.data["reason"] == "rate_limited"


async def test_verifications_in_flight_are_capped_across_sites(webhook_capture, monkeypatch):
    """The per-site bucket leaves the total open: a caller rotating sites
    could hold a socket per challenge. Over the ceiling, refuse — don't queue."""
    import asyncio

    from ai_news import webhooks

    monkeypatch.setattr(config, "MCP_EVENTS_VERIFY_MAX_IN_FLIGHT", 1)
    release = asyncio.Event()

    async def slow_echo(url, payload, **kw):
        await release.wait()
        return webhooks.DeliveryResult(200, webhooks.serialize({"challenge": payload["challenge"]}))

    monkeypatch.setattr(webhooks, "post_signed", slow_echo)
    first = asyncio.create_task(mcp_events.verify_callback(URL, SECRET, "sub_1"))
    await asyncio.sleep(0)
    with pytest.raises(EventError) as exc:
        await mcp_events.verify_callback("https://other.example.org/cb", SECRET, "sub_2")
    assert exc.value.data["reason"] == "rate_limited"
    release.set()
    await first
    # The slot is released on success and on failure alike.
    await mcp_events.verify_callback("https://other.example.org/cb", SECRET, "sub_2")

    async def refused(url, payload, **kw):
        raise webhooks.CallbackRefused("blocked_address", "nope")

    monkeypatch.setattr(webhooks, "post_signed", refused)
    with pytest.raises(EventError):
        await mcp_events.verify_callback(URL, SECRET, "sub_3")
    assert mcp_events._verify_in_flight == 0


async def test_capacity_is_rechecked_after_the_challenge(session, webhook_capture, clock, monkeypatch):
    """Concurrent first-time subscribes all pass the pre-challenge check; the
    one that lands second must still meet the cap."""
    monkeypatch.setattr(config, "MCP_EVENTS_MAX_SUBSCRIPTIONS", 1)
    real_verify = mcp_events.verify_callback

    async def verify(url, secret, key):
        await real_verify(url, secret, key)
        session.add(McpEventSubscription(   # a rival subscribe completes meanwhile
            subscription_key="sub_rival", event_name="edition.published", arguments={},
            callback_url=URL + "_rival", callback_site="example.com", secret=SECRET,
            created_at=T0, refreshed_at=T0, expires_at=T0 + timedelta(days=1),
            verified_at=T0, delivered_through=T0, attempts=0, failed_editions=0,
        ))
        await session.flush()

    monkeypatch.setattr(mcp_events, "verify_callback", verify)
    with pytest.raises(EventError) as exc:
        await mcp_events.subscribe(session, _params())
    assert exc.value.code == mcp_events.CAPACITY_ERROR
    assert [s.subscription_key for s in await _subs(session)] == ["sub_rival"]


async def test_an_expired_subscription_resubscribes_as_new(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params(ttlMs=3600 * 1000))
    clock.now = T0 + timedelta(hours=2)
    await mcp_events.subscribe(session, _params())
    assert len(webhook_capture.verifications) == 2
    [row] = await _subs(session)
    assert mcp_events.to_utc(row.created_at) == clock.now


async def test_unsubscribe_deletes_and_is_idempotent(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params(arguments={"topic": "robotics"}))
    await mcp_events.subscribe(session, _params())
    params = {"name": "edition.published", "arguments": {"topic": "robotics"},
              "delivery": {"mode": "webhook", "url": URL}}
    assert await mcp_events.unsubscribe(session, params) == {}
    assert await mcp_events.unsubscribe(session, params) == {}
    [row] = await _subs(session)
    assert row.arguments == {}


# --- delivery ---------------------------------------------------------------------------


async def test_an_edition_published_after_subscribing_is_delivered_once(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params())
    await _edition(session, sent_at=T0 - timedelta(hours=1), titles=("Old news",))
    issue = await _edition(session, sent_at=T0 + timedelta(hours=1), titles=("Big launch", "Policy move"))
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=1, minutes=1))
    assert stats.delivered == 1
    [event] = webhook_capture.events
    assert event["name"] == "edition.published"
    assert event["eventId"].startswith("evt_")
    assert event["cursor"] is None
    data = event["data"]
    assert data["edition_date"] == issue.run_date.isoformat()
    assert data["title"] == "Big launch, Policy move"
    assert data["url"].endswith(f"/archive/{issue.id}")
    assert [s["title"] for s in data["stories"]] == ["Big launch", "Policy move"]
    assert "topic" not in data
    req = webhook_capture.requests[-1]
    assert req.headers["webhook-id"] == event["eventId"]
    assert _signed_by(req, SECRET)
    # The watermark moved: the next pass has nothing to send.
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=2))
    assert stats.delivered == 0 and len(webhook_capture.events) == 1


async def test_unsent_and_floor_hidden_editions_are_never_announced(session, webhook_capture, clock, monkeypatch):
    await mcp_events.subscribe(session, _params())
    await _edition(session, sent_at=T0 + timedelta(hours=1), status=IssueStatus.IN_REVIEW)
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 12, 1))
    # Its own day: one live edition per run_date (ux_issues_live_run_date).
    await _edition(session, sent_at=T0 + timedelta(hours=2), run_date=date(2026, 10, 2))
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=3))
    assert stats.delivered == 0 and webhook_capture.events == []


async def test_a_topic_subscription_hears_only_matching_editions(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params(arguments={"topic": "robotics"}))
    await _edition(session, sent_at=T0 + timedelta(hours=1), titles=("A chip story",))
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=2))
    assert stats.skipped == 1 and webhook_capture.events == []
    await _edition(session, sent_at=T0 + timedelta(days=1), titles=("Humanoid robot ships",))
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(days=1, hours=1))
    assert stats.delivered == 1
    data = webhook_capture.events[0]["data"]
    assert data["topic"] == "robotics"
    # The synonym table maps robotics → robot/humanoid; the match says where —
    # the headline that hit, with the story's body as its snippet.
    assert data["matches"] and any("Humanoid" in m.get("heading", "") for m in data["matches"])
    assert all(m["snippet"] != m.get("heading") for m in data["matches"])


async def test_a_failed_delivery_backs_off_then_succeeds(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params())
    await _edition(session, sent_at=T0 + timedelta(hours=1))
    webhook_capture.respond = lambda req: httpx.Response(503)
    t = T0 + timedelta(hours=1, minutes=1)
    stats = await mcp_events.dispatch_once(session, now=t)
    assert stats.failed == 1
    [row] = await _subs(session)
    assert row.attempts == 1 and row.last_status == "503"
    assert mcp_events.to_utc(row.next_attempt_at) == t + timedelta(seconds=mcp_events.RETRY_DELAYS_S[0])
    # Not due yet: no call.
    calls = len(webhook_capture.requests)
    await mcp_events.dispatch_once(session, now=t + timedelta(seconds=30))
    assert len(webhook_capture.requests) == calls
    # Due, and the receiver is back.
    webhook_capture.respond = webhook_capture.echo
    stats = await mcp_events.dispatch_once(session, now=t + timedelta(seconds=61))
    assert stats.delivered == 1
    [row] = await _subs(session)
    assert row.attempts == 0 and row.next_attempt_at is None and row.failed_editions == 0
    # Retries keep the event id (receivers dedupe on it).
    ids = {r.headers["webhook-id"] for r in webhook_capture.requests if b"verification" not in r.content}
    assert len(ids) == 1


async def test_an_undeliverable_edition_is_given_up_and_a_dead_callback_removed(
    session, webhook_capture, clock, monkeypatch,
):
    monkeypatch.setattr(config, "MCP_EVENTS_MAX_FAILED_EDITIONS", 2)
    await mcp_events.subscribe(session, _params())
    webhook_capture.respond = lambda req: httpx.Response(500)
    t = T0
    for day in (1, 2):
        await _edition(session, sent_at=T0 + timedelta(days=day))
        t = T0 + timedelta(days=day, minutes=1)
        for _ in range(len(mcp_events.RETRY_DELAYS_S) + 1):
            await mcp_events.dispatch_once(session, now=t)
            t += timedelta(hours=4)
        if day == 1:
            [row] = await _subs(session)
            assert row.failed_editions == 1 and row.attempts == 0
    assert await _subs(session) == []


async def test_410_removes_the_subscription_and_413_is_not_retried(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params())
    await mcp_events.subscribe(session, _params(url=URL + "_b"))
    await _edition(session, sent_at=T0 + timedelta(hours=1))
    webhook_capture.respond = lambda req: httpx.Response(410 if req.url.path.endswith("_123") else 413)
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=2))
    assert stats.removed == 1
    [row] = await _subs(session)
    assert row.callback_url.endswith("_b")
    assert row.attempts == 0 and row.next_attempt_at is None and row.last_status == "413"


async def test_expired_subscriptions_are_swept(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params(ttlMs=3600 * 1000))
    await _edition(session, sent_at=T0 + timedelta(minutes=30))
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=2))
    assert stats.removed == 1 and webhook_capture.events == []


async def test_old_editions_are_never_replayed(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params(ttlMs=30 * 24 * 3600 * 1000))
    await _edition(session, sent_at=T0 + timedelta(hours=1))
    stats = await mcp_events.dispatch_once(session, now=T0 + mcp_events.EVENT_MAX_AGE + timedelta(hours=2))
    assert stats.delivered == 0


async def test_missed_editions_arrive_in_order(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params())
    await _edition(session, sent_at=T0 + timedelta(hours=1), titles=("First",))
    await _edition(session, sent_at=T0 + timedelta(hours=20), titles=("Second",),
                   run_date=date(2026, 10, 2))
    now = T0 + timedelta(hours=21)
    await mcp_events.dispatch_once(session, now=now)
    await mcp_events.dispatch_once(session, now=now + timedelta(minutes=1))
    assert [e["data"]["stories"][0]["title"] for e in webhook_capture.events] == ["First", "Second"]


async def test_a_rotated_secret_cosigns_for_a_short_window(session, webhook_capture, clock):
    await mcp_events.subscribe(session, _params())
    await mcp_events.subscribe(session, _params(secret=SECRET2))
    await _edition(session, sent_at=T0 + timedelta(minutes=1))
    await mcp_events.dispatch_once(session, now=T0 + timedelta(minutes=2))
    req = webhook_capture.requests[-1]
    assert _signed_by(req, SECRET2) and _signed_by(req, SECRET)
    await _edition(session, sent_at=T0 + timedelta(hours=2), run_date=date(2026, 10, 2))
    await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=2, minutes=1))
    req = webhook_capture.requests[-1]
    assert _signed_by(req, SECRET2) and not _signed_by(req, SECRET)


async def test_the_dispatcher_logs_a_repeated_failure_once_in_full(monkeypatch, caplog):
    """A persistent failure (a missing migration, a DB outage) is one
    traceback, then one line a pass — not a traceback a minute."""
    import asyncio
    import contextlib
    import logging

    stop = asyncio.Event()
    passes = []

    async def boom(session):
        passes.append(1)
        if len(passes) == 3:
            stop.set()
        raise RuntimeError('relation "ai_news.mcp_event_subscriptions" does not exist')

    @contextlib.asynccontextmanager
    async def fake_scope():
        yield None

    import ai_news.db as dbmod
    monkeypatch.setattr(dbmod, "session_scope", fake_scope)
    monkeypatch.setattr(mcp_events, "dispatch_once", boom)
    monkeypatch.setattr(config, "MCP_EVENTS_POLL_S", 0)
    with caplog.at_level(logging.ERROR, logger="ai_news.mcp_events"):
        await asyncio.wait_for(mcp_events.run_dispatcher(stop), timeout=5)
    records = [r for r in caplog.records if r.name == "ai_news.mcp_events"]
    assert len(passes) == 3
    assert [bool(r.exc_info) for r in records] == [True, False, False]
    assert "failed again" in records[1].getMessage()


async def test_a_concurrent_subscribe_for_the_same_key_refreshes_instead_of_failing(
    session, webhook_capture, clock, monkeypatch,
):
    """A client retry can overlap our (slow) challenge; whichever insert
    lands second must refresh the winner's row, not 500 on the unique key."""
    real_verify = mcp_events.verify_callback

    async def verify_while_another_request_inserts(url, secret, key):
        await real_verify(url, secret, key)
        session.add(McpEventSubscription(
            subscription_key=key, event_name="edition.published", arguments={},
            callback_url=url, callback_site="example.com", secret=secret, created_at=T0, refreshed_at=T0,
            expires_at=T0 + timedelta(days=1), verified_at=T0, delivered_through=T0,
            attempts=0, failed_editions=0,
        ))
        await session.flush()

    monkeypatch.setattr(mcp_events, "verify_callback", verify_while_another_request_inserts)
    result = await mcp_events.subscribe(session, _params(ttlMs=3 * 24 * 3600 * 1000))
    [row] = await _subs(session)
    assert row.subscription_key == result["id"]
    assert mcp_events.to_utc(row.expires_at) == T0 + timedelta(days=3)



async def test_one_site_cannot_crowd_out_another(session, webhook_capture, clock, monkeypatch):
    """The capacity ceiling is per callback SITE (~registrable domain): an
    echoing receiver can fill its own allowance — subdomains and query
    strings included — but another site still subscribes."""
    monkeypatch.setattr(config, "MCP_EVENTS_MAX_SUBSCRIPTIONS_PER_SITE", 2)
    await mcp_events.subscribe(session, _params(url="https://a.evil.example/cb?n=1"))
    await mcp_events.subscribe(session, _params(url="https://b.evil.example/cb?n=2"))
    with pytest.raises(EventError) as exc:
        await mcp_events.subscribe(session, _params(url="https://c.evil.example/cb?n=3"))
    assert exc.value.code == mcp_events.CAPACITY_ERROR
    await mcp_events.subscribe(session, _params())   # receiver.example.com: its own allowance
    assert {r.callback_site for r in await _subs(session)} == {"evil.example", "example.com"}


async def test_the_callback_site_allowlist(session, webhook_capture, clock, monkeypatch):
    await mcp_events.subscribe(session, _params(url="https://hooks.other.example/cb"))
    monkeypatch.setattr(config, "MCP_EVENTS_CALLBACK_SITES", frozenset({"example.com"}))
    with pytest.raises(EventError) as exc:
        await mcp_events.subscribe(session, _params(url="https://hooks.another.example/cb"))
    assert exc.value.data["reason"] == "site_not_allowed"
    await mcp_events.subscribe(session, _params())
    # Setting the allowlist retires existing subscriptions elsewhere on the next pass.
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(minutes=1))
    assert stats.removed == 1
    assert [r.callback_site for r in await _subs(session)] == ["example.com"]


async def test_an_unsubscribe_during_a_pass_does_not_undo_the_others(
    tmp_path, webhook_capture, clock, monkeypatch,
):
    """Results are written by id, one commit each: a subscription another
    request deletes while its POST is in flight is simply gone — the pass
    doesn't roll back (and re-send) everyone else's delivery. Two real
    sessions on a file DB, as in production (an HTTP request vs the loop)."""
    from ai_news import db

    await db.dispose_db()
    db.init_db(f"sqlite+aiosqlite:///{tmp_path / 'race.db'}")
    await db.create_all()
    try:
        factory = db.get_session_factory()
        async with factory() as s:
            await mcp_events.subscribe(s, _params())
            await mcp_events.subscribe(s, _params(url=URL + "_gone"))
            await _edition(s, sent_at=T0 + timedelta(hours=1))
            await s.commit()
        real_deliver = mcp_events._deliver

        async def deliver_while_another_request_unsubscribes(sub, payload, now):
            if sub.callback_url.endswith("_gone"):
                async with factory() as request_session:
                    await mcp_events.unsubscribe(request_session, {
                        "name": "edition.published", "arguments": {},
                        "delivery": {"mode": "webhook", "url": sub.callback_url}})
                    await request_session.commit()
            return await real_deliver(sub, payload, now)

        monkeypatch.setattr(mcp_events, "_deliver", deliver_while_another_request_unsubscribes)
        async with factory() as s:
            stats = await mcp_events.dispatch_once(s, now=T0 + timedelta(hours=2))
        assert stats.delivered == 2
        async with factory() as s:
            [row] = await _subs(s)
        assert row.callback_url == URL
        assert mcp_events.to_utc(row.delivered_through) == T0 + timedelta(hours=1)
    finally:
        await db.dispose_db()


def test_callback_site_groups_subdomains_and_country_suffixes():
    from ai_news import webhooks

    assert webhooks.callback_site("a.b.receiver.example.com") == "example.com"
    assert webhooks.callback_site("hooks.example.co.uk") == "example.co.uk"
    assert webhooks.callback_site("hooks.example.com.au") == "example.com.au"
    assert webhooks.callback_site("example.io") == "example.io"


async def test_subscribe_holds_no_transaction_during_the_challenge(session, webhook_capture, clock, monkeypatch):
    """A challenge can take seconds; a pooled DB connection held that long
    by every pending subscribe would starve the rest of the site."""
    seen = []
    real_verify = mcp_events.verify_callback

    async def verify(url, secret, key):
        seen.append(session.in_transaction())
        await real_verify(url, secret, key)

    monkeypatch.setattr(mcp_events, "verify_callback", verify)
    await mcp_events.subscribe(session, _params())
    await mcp_events.subscribe(session, _params(secret=SECRET2))   # a re-key verifies too
    assert seen == [False, False]


async def test_an_insert_race_after_the_challenge_refreshes_the_winner(session, webhook_capture, clock, monkeypatch):
    """The other request can also insert between our post-challenge re-read
    and our insert: the unique key catches it and we refresh that row."""
    real_find = mcp_events._find
    calls = []

    async def find(sess, key):
        calls.append(key)
        if len(calls) == 2:   # the re-read after the challenge: the rival lands now
            sess.add(McpEventSubscription(
                subscription_key=key, event_name="edition.published", arguments={},
                callback_url=URL, callback_site="example.com", secret=SECRET, created_at=T0,
                refreshed_at=T0, expires_at=T0 + timedelta(days=1), verified_at=T0,
                delivered_through=T0, attempts=0, failed_editions=0,
            ))
            await sess.flush()
            return None
        return await real_find(sess, key)

    monkeypatch.setattr(mcp_events, "_find", find)
    await mcp_events.subscribe(session, _params(ttlMs=3 * 24 * 3600 * 1000))
    [row] = await _subs(session)
    assert mcp_events.to_utc(row.expires_at) == T0 + timedelta(days=3)


async def test_the_pass_deadline_times_out_in_flight_posts_and_defers_queued_ones(
    session, webhook_capture, clock, monkeypatch,
):
    """A site of slow receivers can't hold the dispatcher (and so tomorrow's
    edition) for everyone: at the deadline its in-flight POST counts as a
    timeout, its queued ones wait for the next pass, and other sites'
    deliveries are recorded as they land."""
    import asyncio

    monkeypatch.setattr(config, "MCP_EVENTS_PASS_DEADLINE_S", 0.3)
    monkeypatch.setattr(config, "MCP_EVENTS_SITE_CONCURRENCY", 1)
    await mcp_events.subscribe(session, _params(url="https://a.slow.example/cb"))
    await mcp_events.subscribe(session, _params(url="https://b.slow.example/cb"))
    await mcp_events.subscribe(session, _params())
    await _edition(session, sent_at=T0 + timedelta(hours=1))
    real_deliver = mcp_events._deliver

    async def deliver(sub, payload, now):
        if sub.callback_site == "slow.example":
            await asyncio.sleep(30)
        return await real_deliver(sub, payload, now)

    monkeypatch.setattr(mcp_events, "_deliver", deliver)
    stats = await asyncio.wait_for(
        mcp_events.dispatch_once(session, now=T0 + timedelta(hours=2)), timeout=5)
    assert stats.delivered == 1 and stats.failed == 1
    rows = {r.callback_url: r for r in await _subs(session)}
    assert rows[URL].last_status == "200"
    slow = [rows["https://a.slow.example/cb"], rows["https://b.slow.example/cb"]]
    assert sorted((r.attempts, r.last_status) for r in slow) == [(0, None), (1, "timeout")]


async def test_one_delivery_raising_does_not_sink_the_pass(session, webhook_capture, clock, monkeypatch):
    await mcp_events.subscribe(session, _params())
    await mcp_events.subscribe(session, _params(url=URL + "_buggy"))
    await _edition(session, sent_at=T0 + timedelta(hours=1))
    real_deliver = mcp_events._deliver

    async def deliver(sub, payload, now):
        if sub.callback_url.endswith("_buggy"):
            raise RuntimeError("boom")
        return await real_deliver(sub, payload, now)

    monkeypatch.setattr(mcp_events, "_deliver", deliver)
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=2))
    assert stats.delivered == 1 and stats.failed == 1
    rows = {r.callback_url: r for r in await _subs(session)}
    assert rows[URL + "_buggy"].attempts == 1 and rows[URL + "_buggy"].last_status == "error"


async def _a_retry_outlived_by_an_outage(session, webhook_capture):
    """Edition 1 fails once, then the dispatcher is down ~2 days: edition 1 is
    past EVENT_MAX_AGE when the next pass runs, and edition 2 is due."""
    await mcp_events.subscribe(session, _params(ttlMs=30 * 24 * 3600 * 1000))
    first = await _edition(session, sent_at=T0 + timedelta(hours=1), titles=("First",))
    webhook_capture.respond = lambda req: httpx.Response(503)
    await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=1, minutes=1))
    [row] = await _subs(session)
    assert row.attempts == 1
    second = await _edition(session, sent_at=T0 + timedelta(hours=50), titles=("Second",))
    return first, second


async def test_a_back_off_does_not_outlive_its_edition(session, webhook_capture, clock):
    """OPS-3 (2026-11-07 audit): the retry state belongs to the edition it was
    retrying. When that edition aged out mid-retry, the next one inherited its
    attempts (fewer retries of its own) and the lost one never counted toward
    MCP_EVENTS_MAX_FAILED_EDITIONS. Now the aged edition is given up first."""
    first, second = await _a_retry_outlived_by_an_outage(session, webhook_capture)
    now = T0 + timedelta(hours=51)
    stats = await mcp_events.dispatch_once(session, now=now)
    assert stats.failed == 1   # edition 2's own first failure
    [row] = await _subs(session)
    assert row.failed_editions == 1           # edition 1, given up
    assert row.attempts == 1                  # edition 2's back-off starts afresh
    assert mcp_events.to_utc(row.next_attempt_at) == now + timedelta(seconds=mcp_events.RETRY_DELAYS_S[0])
    assert [e["data"]["stories"][0]["title"] for e in webhook_capture.events] == ["First", "Second"]

    webhook_capture.respond = webhook_capture.echo
    stats = await mcp_events.dispatch_once(session, now=now + timedelta(minutes=2))
    assert stats.delivered == 1
    [row] = await _subs(session)
    assert mcp_events.to_utc(row.delivered_through) == mcp_events.to_utc(second.sent_at)
    assert (row.attempts, row.failed_editions) == (0, 0)


async def test_an_edition_lost_to_an_outage_counts_toward_removal(
    session, webhook_capture, clock, monkeypatch,
):
    monkeypatch.setattr(config, "MCP_EVENTS_MAX_FAILED_EDITIONS", 1)
    await _a_retry_outlived_by_an_outage(session, webhook_capture)
    webhook_capture.respond = webhook_capture.echo
    stats = await mcp_events.dispatch_once(session, now=T0 + timedelta(hours=51))
    assert stats.removed == 1 and stats.delivered == 0
    assert await _subs(session) == []



async def test_an_aged_edition_never_tried_is_passed_over_not_blamed(
    session, webhook_capture, clock,
):
    """OPS-3 review: an edition that aged out while the dispatcher was down,
    and that no delivery ever tried, is passed over silently; the back-off a
    fresh edition then earns stays that edition's, and nothing counts as a
    failed edition."""
    await mcp_events.subscribe(session, _params(ttlMs=30 * 24 * 3600 * 1000))
    await _edition(session, sent_at=T0 + timedelta(hours=1), titles=("Aged",))
    await _edition(session, sent_at=T0 + timedelta(hours=49), titles=("Fresh",))
    webhook_capture.respond = lambda req: httpx.Response(503)
    now = T0 + timedelta(hours=50)
    await mcp_events.dispatch_once(session, now=now)
    [row] = await _subs(session)
    assert (row.attempts, row.failed_editions) == (1, 0)
    await mcp_events.dispatch_once(session, now=now + timedelta(minutes=2))
    [row] = await _subs(session)
    assert (row.attempts, row.failed_editions) == (2, 0)
    assert {e["data"]["stories"][0]["title"] for e in webhook_capture.events} == {"Fresh"}

async def test_a_refresh_whose_row_is_deleted_under_it_subscribes_afresh(
    session, webhook_capture, clock, monkeypatch,
):
    """OPS-8 (2026-11-07 audit): a same-secret refresh read its row, then the
    expiry sweep or an unsubscribe deleted it before the refresh wrote — the
    ORM flush raised StaleDataError (an internal error). Now the refresh is a
    Core UPDATE; finding nothing, the request is answered as a new
    subscription: challenged again, and stored."""
    from sqlalchemy import delete

    await mcp_events.subscribe(session, _params())
    assert len(webhook_capture.verifications) == 1
    real_find = mcp_events._find
    calls = []

    async def find_then_lose_it(sess, key):
        row = await real_find(sess, key)
        calls.append(key)
        if len(calls) == 1 and row is not None:
            await sess.execute(
                delete(McpEventSubscription).where(McpEventSubscription.id == row.id)
                .execution_options(synchronize_session=False)
            )
        return row

    monkeypatch.setattr(mcp_events, "_find", find_then_lose_it)
    clock.now = T0 + timedelta(hours=1)
    result = await mcp_events.subscribe(session, _params(ttlMs=3 * 24 * 3600 * 1000))
    assert len(webhook_capture.verifications) == 2       # the new row was challenged
    [row] = await _subs(session)
    assert row.subscription_key == result["id"]
    assert mcp_events.to_utc(row.expires_at) == T0 + timedelta(hours=1, days=3)
    assert mcp_events.to_utc(row.verified_at) == T0 + timedelta(hours=1)


async def test_a_refresh_updates_the_row_in_place(session, webhook_capture, clock):
    """The Core refresh keeps what the ORM path did: the expiry moves, a same
    secret skips the challenge, and the in-session object reads the new values."""
    await mcp_events.subscribe(session, _params())
    [before] = await _subs(session)
    clock.now = T0 + timedelta(hours=2)
    await mcp_events.subscribe(session, _params(ttlMs=2 * 24 * 3600 * 1000))
    [row] = await _subs(session)
    assert row.id == before.id and len(webhook_capture.verifications) == 1
    assert mcp_events.to_utc(row.expires_at) == T0 + timedelta(hours=2, days=2)
    assert mcp_events.to_utc(row.refreshed_at) == T0 + timedelta(hours=2)
    assert mcp_events.to_utc(row.verified_at) == T0
