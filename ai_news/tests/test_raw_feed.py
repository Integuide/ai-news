"""Tests for the raw feed — the unfiltered second mailing list.

Covers the selection query (floor / watermark / lookback), the send (per-list
recipients, idempotent stamping, failure honesty), the renders (escaping +
scheme allowlist), the run_daily hook's gating, per-list signup/unsubscribe,
the digest broadcast staying digest-only, and the public /api/raw endpoint.
"""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from ai_news import antispam, config, db
from ai_news.models import (
    Item,
    ItemStatus,
    Subscriber,
    SubscriberList,
    SubscriberStatus,
)
from ai_news.raw_feed import (
    RawFeedDeliveryError,
    eligible_items,
    render_raw_feed_html,
    render_raw_feed_text,
    send_raw_feed,
)


def _tok():
    """A valid anti-spam token — every signup POST requires one (see antispam.py)."""
    return {"form_ts": antispam.new_challenge()[1]}

# The real clock, not a hardcoded date: the /api/raw route computes its cutoff
# from datetime.now() internally (no ``now=`` injection point), so items built
# from a frozen NOW age out of its window as wall-clock time passes — the
# original hardcoded 2026-07-03 started failing the moment UTC crossed
# 2026-07-04. Everything below uses offsets from NOW, and the pipeline tests
# inject ``now=NOW`` explicitly, so a moving NOW stays deterministic.
NOW = datetime.now(timezone.utc)


def _item(url, *, score=50, status=ItemStatus.SCORED, fetched=None, sent=None,
          title="An AI story", summary="What happened.",
          lighter=False, quick=False):
    return Item(
        url=url, title=title, summary=summary, status=status,
        relevance_score=score, categories={},
        fetched_at=fetched or NOW - timedelta(hours=1),
        raw_feed_sent_at=sent,
        lighter_side=lighter, quick_take=quick,
    )


def _sub(email, *, list_key=SubscriberList.RAW, status=SubscriberStatus.ACTIVE):
    return Subscriber(
        email=email, email_normalized=email, status=status, list_key=str(list_key),
    )


class _FakeMailgun:
    def __init__(self, fail=False):
        self.sent = []
        self.fail = fail

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        if self.fail:
            raise RuntimeError("mailgun down")
        self.sent.append({"to": to, "subject": subject, "text": text, "html": html,
                          "headers": headers})
        return {"id": "fake"}


# --- selection ----------------------------------------------------------------


async def test_eligible_items_floor_watermark_lookback(session):
    session.add(_item("https://e/keep", score=config.RAW_FEED_MIN_SCORE))
    # Below the digest bar but AI-related → the raw feed's whole point.
    session.add(_item("https://e/dropped", score=20, status=ItemStatus.DROPPED))
    session.add(_item("https://e/below-floor", score=config.RAW_FEED_MIN_SCORE - 1))
    session.add(_item("https://e/already-sent", sent=NOW - timedelta(days=1)))
    session.add(_item(
        "https://e/too-old",
        fetched=NOW - timedelta(hours=config.RAW_FEED_LOOKBACK_HOURS + 1),
    ))
    # NEW = unscored (relevance NULL) — never eligible.
    session.add(Item(url="https://e/new", title="t", status=ItemStatus.NEW,
                     categories={}, fetched_at=NOW))
    await session.flush()

    urls = {it.url for it in await eligible_items(session, now=NOW)}
    assert urls == {"https://e/keep", "https://e/dropped"}


async def test_eligible_items_flagged_ride_below_floor(session):
    """Scorer-flagged Quick-Take items ship regardless of score — the scorer
    deliberately kept them alive below the digest bar, and "everything the
    pipeline kept" is the raw list's promise. An unscored flagged item stays
    out (NEW items never ship; belt-and-suspenders — today only the scorer
    sets the flag), and the legacy lighter_side flag no longer rides."""
    session.add(_item("https://e/take", score=config.RAW_FEED_MIN_SCORE - 10,
                      quick=True))
    session.add(_item("https://e/plain-low", score=config.RAW_FEED_MIN_SCORE - 10))
    # A pre-drop row still carrying the legacy flag: no longer selected.
    session.add(_item("https://e/fun", score=config.RAW_FEED_MIN_SCORE - 10,
                      lighter=True))
    session.add(Item(url="https://e/unscored-flag", title="t", status=ItemStatus.NEW,
                     categories={}, fetched_at=NOW, quick_take=True))
    await session.flush()

    urls = {it.url for it in await eligible_items(session, now=NOW)}
    assert urls == {"https://e/take"}


async def test_eligible_items_ordered_most_relevant_first(session):
    session.add(_item("https://e/low", score=20))
    session.add(_item("https://e/high", score=90))
    await session.flush()
    items = await eligible_items(session, now=NOW)
    assert [it.url for it in items] == ["https://e/high", "https://e/low"]


# --- send -----------------------------------------------------------------


async def test_send_raw_feed_sends_and_stamps(session):
    session.add(_item("https://e/1"))
    session.add(_item("https://e/2"))
    session.add(_sub("raw@x.com"))
    session.add(_sub("digest-only@x.com", list_key=SubscriberList.DIGEST))
    session.add(_sub("gone@x.com", status=SubscriberStatus.UNSUBSCRIBED))
    await session.flush()

    fake = _FakeMailgun()
    summary = await send_raw_feed(session, client=fake, now=NOW)
    assert summary == {"items": 2, "sent_to": 1}
    # Raw-list actives only — never the digest list, never the unsubscribed.
    assert [m["to"] for m in fake.sent] == ["raw@x.com"]
    # Idempotence stamp: a second call has nothing left to send.
    assert all(it.raw_feed_sent_at is not None
               for it in (await session.execute(select(Item))).scalars())
    again = await send_raw_feed(session, client=fake, now=NOW)
    assert again == {"items": 0, "sent_to": 0}
    assert len(fake.sent) == 1


async def test_send_raw_feed_no_subscribers_stamps_nothing(session):
    session.add(_item("https://e/1"))
    await session.flush()
    fake = _FakeMailgun()
    summary = await send_raw_feed(session, client=fake, now=NOW)
    assert summary == {"items": 1, "sent_to": 0}
    assert fake.sent == []
    # Unstamped: the first subscriber's first send still carries this item
    # (within the lookback window).
    assert (await eligible_items(session, now=NOW)) != []


async def test_send_raw_feed_total_failure_raises_and_stamps_nothing(session):
    session.add(_item("https://e/1"))
    session.add(_sub("raw@x.com"))
    await session.flush()
    with pytest.raises(RawFeedDeliveryError):
        await send_raw_feed(session, client=_FakeMailgun(fail=True), now=NOW)
    assert (await eligible_items(session, now=NOW)) != []  # retryable


async def test_send_raw_feed_invalid_address_suppressed_valid_kept(session):
    """The raw list runs the same undeliverable-address self-heal as the
    digest broadcast: a send failure for a syntactically invalid address
    suppresses that subscriber; a failure for a valid one is left alone."""

    class _RejectsInvalid:
        is_configured = True

        async def send(self, to, *a, **kw):
            return None if ".." in to else {"id": "ok"}

    session.add(_item("https://e/1"))
    session.add(_sub("bad..dots@gmail.com"))
    session.add(_sub("fine@x.com"))
    await session.flush()
    summary = await send_raw_feed(session, client=_RejectsInvalid(), now=NOW)
    assert summary["sent_to"] == 1

    subs = {s.email: s for s in (await session.execute(select(Subscriber))).scalars()}
    assert subs["bad..dots@gmail.com"].status == SubscriberStatus.UNSUBSCRIBED
    assert subs["fine@x.com"].status == SubscriberStatus.ACTIVE


async def test_send_raw_feed_all_invalid_returns_so_suppressions_commit(session):
    """When EVERY raw-list recipient is a now-suppressed invalid address,
    the send must RETURN rather than raise: run.py wraps this send in a
    SAVEPOINT it rolls back on error, so a raise would discard the
    suppressions and re-run the Send-failed loop daily forever — the exact
    incident the self-heal was written for. Items stay unstamped (nothing
    was delivered), matching the no-subscribers case."""

    class _RejectsInvalid:
        is_configured = True

        async def send(self, to, *a, **kw):
            return None if ".." in to else {"id": "ok"}

    session.add(_item("https://e/1"))
    session.add(_sub("bad..dots@gmail.com"))
    await session.flush()
    summary = await send_raw_feed(session, client=_RejectsInvalid(), now=NOW)
    assert summary["sent_to"] == 0

    sub = (await session.execute(select(Subscriber))).scalar_one()
    assert sub.status == SubscriberStatus.UNSUBSCRIBED
    assert (await eligible_items(session, now=NOW)) != []  # unstamped


async def test_send_raw_feed_carries_unsubscribe(session, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example.com")
    session.add(_item("https://e/1"))
    session.add(_sub("raw@x.com"))
    await session.flush()
    fake = _FakeMailgun()
    await send_raw_feed(session, client=fake, now=NOW)
    msg = fake.sent[0]
    assert "https://news.example.com/unsubscribe?token=" in msg["text"]
    assert msg["headers"]["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click"
    assert msg["headers"]["List-Unsubscribe"].startswith("<https://")


# --- rendering ----------------------------------------------------------------


def test_render_text_lists_every_item_with_url():
    items = [
        _item("https://e/1", title="First story", summary="Alpha beta."),
        _item("https://e/2", title="Second story", summary=""),
    ]
    text = render_raw_feed_text(items, "https://u/unsub?token=t")
    assert "1. First story" in text
    assert "2. Second story" in text
    assert "https://e/1" in text and "https://e/2" in text
    assert "Alpha beta." in text
    assert "Unsubscribe from the raw feed: https://u/unsub?token=t" in text
    # No internal machinery in reader-facing copy.
    assert "relevance" not in text.lower()


def test_render_html_links_and_escapes():
    items = [_item("https://e/1", title="Story <b>bold</b> & co",
                   summary="Sum <i>x</i>")]
    html = render_raw_feed_html(items, "https://u/unsub?token=t")
    assert '<a href="https://e/1"' in html
    assert "Story &lt;b&gt;bold&lt;/b&gt; &amp; co" in html
    assert "Sum &lt;i&gt;x&lt;/i&gt;" in html
    assert "Unsubscribe from the raw feed" in html


def test_render_html_scheme_allowlist():
    """A stored javascript:/data: URL never becomes an href — inert text only."""
    items = [_item("javascript:alert(1)", title="Evil")]
    html = render_raw_feed_html(items)
    assert "javascript:" not in html
    assert "<span>Evil</span>" in html


def test_render_text_truncates_long_summaries():
    long = "word " * 200
    text = render_raw_feed_text([_item("https://e/1", summary=long)])
    line = next(l for l in text.splitlines() if l.strip().startswith("word"))
    assert len(line) < 300
    assert line.rstrip().endswith("…")


# --- run_daily hook -------------------------------------------------------------


@pytest.fixture(autouse=True)
def _stub_llm(monkeypatch):
    from ai_news.llm.provider import reset_provider

    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", None)
    # The run_daily hook builds MailgunClient() itself — null the env creds (a
    # real sandbox key may sit in .env) so it logs instead of hitting the API.
    monkeypatch.delenv("MAILGUN_API_KEY", raising=False)
    monkeypatch.delenv("MAILGUN_DOMAIN", raising=False)
    reset_provider()
    yield
    reset_provider()


async def _run_daily_setup(session, monkeypatch):
    from ai_news.sources.base import RawItem, SourceAdapter, register_adapter
    from ai_news.models import Source, SourceCursor

    class _FA(SourceAdapter):
        type = "fake-raw"

        async def fetch_new(self, source, since):
            return [RawItem(url="http://x/a", title="Frontier model dangerous capability eval",
                            summary="agentic deception")]

    register_adapter(_FA())

    async def _noop_seed(_s):
        return 0

    monkeypatch.setattr("ai_news.pipeline.run.ensure_sources_seeded", _noop_seed)
    src = Source(key="fake-raw-1", name="Fake", type="fake-raw", url="http://x")
    session.add(src)
    await session.flush()
    session.add(SourceCursor(source_id=src.id))
    await session.flush()


async def test_run_daily_send_broadcasts_raw_feed(session, monkeypatch):
    await _run_daily_setup(session, monkeypatch)
    session.add(_sub("raw@x.com"))
    await session.flush()
    from ai_news.pipeline.run import run_daily

    summary = await run_daily(session, send=True)
    # MailgunClient is unconfigured in tests → log-only, still counts a send.
    assert summary.raw_feed == {"items": 1, "sent_to": 1}
    stamped = [it for it in (await session.execute(select(Item))).scalars()
               if it.raw_feed_sent_at is not None]
    assert stamped


async def test_run_daily_dry_run_never_sends_raw_feed(session, monkeypatch):
    await _run_daily_setup(session, monkeypatch)
    session.add(_sub("raw@x.com"))
    await session.flush()
    from ai_news.pipeline.run import run_daily

    summary = await run_daily(session, dry_run=True)
    assert summary.raw_feed is None


async def test_run_daily_test_send_never_broadcasts_raw_feed(session, monkeypatch):
    """The ops-panel 'send a test to me' (recipient_override) must not reach
    raw-list subscribers."""
    await _run_daily_setup(session, monkeypatch)
    session.add(_sub("raw@x.com"))
    await session.flush()
    from ai_news.pipeline.run import run_daily

    summary = await run_daily(
        session, send=True, recipient_override="me@x.com", mark_sent=False
    )
    assert summary.raw_feed is None


async def test_run_daily_raw_feed_failure_never_aborts_the_run(session, monkeypatch):
    await _run_daily_setup(session, monkeypatch)
    session.add(_sub("raw@x.com"))
    await session.flush()

    async def _boom(_session):
        raise RuntimeError("raw feed exploded")

    monkeypatch.setattr("ai_news.raw_feed.send_raw_feed", _boom)
    from ai_news.pipeline.run import run_daily

    summary = await run_daily(session, send=True)  # must not raise
    assert summary.raw_feed is None
    assert summary.issue_item_count >= 1  # the digest run completed


# --- digest broadcast stays digest-only ----------------------------------------


async def test_send_issue_skips_raw_list(session):
    from datetime import date
    from ai_news import digest
    from ai_news.models import Issue, IssueStatus

    issue = Issue(run_date=date(2026, 7, 3), status=IssueStatus.ASSEMBLED, subject="s")
    session.add(issue)
    await session.flush()
    it = _item("https://e/1")
    it.issue_id = issue.id
    it.status = ItemStatus.INCLUDED
    session.add(it)
    session.add(_sub("digest@x.com", list_key=SubscriberList.DIGEST))
    session.add(_sub("raw@x.com"))
    await session.flush()

    fake = _FakeMailgun()
    sent = await digest.send_issue(session, issue, client=fake)
    assert sent == 1
    assert [m["to"] for m in fake.sent] == ["digest@x.com"]


# --- per-list signup / unsubscribe (the web routes) -----------------------------


def test_subscribe_raw_and_digest_coexist(client):
    r = client.post("/subscribe", json={**_tok(), "email": "both@example.net"})
    assert r.json()["ok"] is True
    r = client.post("/subscribe", json={**_tok(), "email": "both@example.net", "list": "raw"})
    assert r.json()["ok"] is True
    assert "raw feed" in r.json()["message"]
    # Idempotent per list.
    r = client.post("/subscribe", json={**_tok(), "email": "both@example.net", "list": "raw"})
    assert "already subscribed to the raw feed" in r.json()["message"]


def test_signup_for_one_list_after_leaving_the_other_needs_a_click(client):
    """SUB-1 (2026-11-07 audit): a complaint suppresses the rows that exist,
    so a later raw-feed signup for the complainer's address used to go ACTIVE
    at once — typed in by anyone — and the next digest-form resubmit cleared
    Mailgun's complaint suppression too. It now confirms by email."""
    import sqlite3

    client.post("/subscribe", json={**_tok(), "email": "left@example.net"})
    con = sqlite3.connect(_client_db_path(client))
    con.execute("UPDATE subscribers SET status='unsubscribed' WHERE list_key='digest'")
    con.commit()
    con.close()

    r = client.post("/subscribe", json={**_tok(), "email": "left@example.net", "list": "raw"})
    assert r.json()["ok"] is True
    assert "confirmation link" in r.json()["message"]
    con = sqlite3.connect(_client_db_path(client))
    row = con.execute(
        "SELECT status, confirmed_at, confirm_token FROM subscribers WHERE list_key='raw'"
    ).fetchone()
    events = con.execute(
        "SELECT event FROM subscriber_events ORDER BY created_at"
    ).fetchall()
    con.close()
    assert row[0] == "unsubscribed" and row[1] is None and row[2]
    assert [e[0] for e in events] == ["subscribed"]  # the digest signup only


def test_subscribe_unknown_list_is_422(client):
    r = client.post("/subscribe", json={**_tok(), "email": "a@example.net", "list": "everything"})
    assert r.status_code == 422


def test_unsubscribe_raw_keeps_digest(client):
    import sqlite3

    client.post("/subscribe", json={**_tok(), "email": "both@example.net"})
    client.post("/subscribe", json={**_tok(), "email": "both@example.net", "list": "raw"})

    # Fetch the raw row's token straight from the DB file the client runs on.
    con = sqlite3.connect(_client_db_path(client))
    row = con.execute(
        "SELECT unsubscribe_token FROM subscribers WHERE list_key='raw'"
    ).fetchone()
    con.close()
    assert row

    page = client.get(f"/unsubscribe?token={row[0]}")
    assert "raw feed" in page.text
    r = client.post(f"/unsubscribe?token={row[0]}")
    assert "raw-feed emails" in r.text

    con = sqlite3.connect(_client_db_path(client))
    rows = dict(con.execute("SELECT list_key, status FROM subscribers").fetchall())
    con.close()
    assert rows == {"raw": "unsubscribed", "digest": "active"}


def _client_db_path(client):
    # Mirrors tests/test_routes.py: the client fixture points DATABASE_URL at a
    # temp sqlite file; recover the path for direct inspection.
    return config.DATABASE_URL.split("///", 1)[1]


# --- Mailgun suppression is address-wide across lists ---------------------------


async def test_bounce_suppresses_every_list_membership(session):
    from server.review_routes import _apply_delivery_event
    from ai_news.models import SubscriberEvent

    session.add(_sub("both@x.com", list_key=SubscriberList.DIGEST))
    session.add(_sub("both@x.com", list_key=SubscriberList.RAW))
    await session.flush()

    await _apply_delivery_event(
        session, event="failed", recipient="both@x.com", severity="permanent"
    )
    subs = (await session.execute(select(Subscriber))).scalars().all()
    assert all(s.status == SubscriberStatus.UNSUBSCRIBED for s in subs)
    events = (await session.execute(select(SubscriberEvent))).scalars().all()
    assert len(events) == 1  # one event per address, not per membership
    assert sorted(events[0].meta["lists"]) == ["digest", "raw"]


# --- /api/raw --------------------------------------------------------------------


async def test_api_raw_returns_recent_ai_items(session):
    from server import rawfeed_routes

    session.add(_item("https://e/fresh", score=55, summary="Fresh news."))
    session.add(_item("https://e/below-floor", score=config.RAW_FEED_MIN_SCORE - 1))
    old = _item("https://e/old")
    old.fetched_at = datetime.now(timezone.utc) - timedelta(hours=30)
    session.add(old)
    await session.flush()

    resp = await rawfeed_routes.raw_items(hours=24, session=session)
    assert resp.window_hours == 24
    urls = [i.url for i in resp.items]
    assert "https://e/fresh" in urls
    assert "https://e/below-floor" not in urls
    assert "https://e/old" not in urls
    item = next(i for i in resp.items if i.url == "https://e/fresh")
    assert item.relevance_score == 55
    assert item.summary == "Fresh news."


async def test_api_raw_carries_flags_and_flagged_below_floor(session):
    """The API mirrors the email selection (shared relatedness clause): a
    sub-floor flagged item appears, and every item carries the scorer's
    quick_take boolean so consumers can filter or route."""
    from server import rawfeed_routes

    session.add(_item("https://e/take", score=config.RAW_FEED_MIN_SCORE - 10,
                      quick=True))
    session.add(_item("https://e/plain", score=55))
    await session.flush()

    resp = await rawfeed_routes.raw_items(hours=24, session=session)
    by_url = {i.url: i for i in resp.items}
    assert by_url["https://e/take"].quick_take is True
    assert by_url["https://e/plain"].quick_take is False
    # Deprecated field, kept always-False so external consumers reading
    # item["lighter_side"] don't KeyError (the section retired 2026-08-08).
    assert by_url["https://e/plain"].lighter_side is False


async def test_api_raw_clamps_window(session):
    from server import rawfeed_routes

    resp = await rawfeed_routes.raw_items(hours=99999, session=session)
    assert resp.window_hours == 7 * 24


async def test_api_raw_truncates_summaries_and_caps_items(session):
    """A public anonymous endpoint must bound its payload: summaries come back
    as the email's one-line snippet (never a full article body) and the item
    count respects ``limit``."""
    from server import rawfeed_routes

    session.add(_item("https://e/long", summary="word " * 300))
    session.add(_item("https://e/short", summary="Short."))
    await session.flush()

    resp = await rawfeed_routes.raw_items(hours=24, session=session)
    long_item = next(i for i in resp.items if i.url == "https://e/long")
    assert len(long_item.summary) < 300
    assert long_item.summary.endswith("…")

    capped = await rawfeed_routes.raw_items(hours=24, limit=1, session=session)
    assert capped.count == 1
    # An out-of-range limit clamps rather than erroring.
    assert (await rawfeed_routes.raw_items(hours=24, limit=0, session=session)).count == 1


async def test_api_raw_reports_the_total_and_pages_with_offset(session):
    """A week outgrew the per-response cap (537 items in 48h, 2026-10-18), so a
    capped response must say so, and offset must reach the rest. Same fetch
    time on purpose: paging needs a total order."""
    from server import rawfeed_routes

    for n in range(5):
        session.add(_item(f"https://e/p{n}", score=50))
    await session.flush()

    first = await rawfeed_routes.raw_items(hours=24, limit=2, session=session)
    assert (first.total, first.offset, first.count) == (5, 0, 2)
    urls = [i.url for i in first.items]
    for offset in (2, 4):
        page = await rawfeed_routes.raw_items(hours=24, limit=2, offset=offset, session=session)
        assert page.total == 5 and page.offset == offset
        urls += [i.url for i in page.items]
    assert sorted(urls) == sorted(f"https://e/p{n}" for n in range(5))
    assert (await rawfeed_routes.raw_items(hours=24, offset=-3, session=session)).offset == 0
    # Past the end, however far (a public query string): empty, not a DB overflow.
    past = await rawfeed_routes.raw_items(hours=24, offset=10**20, session=session)
    assert (past.total, past.offset, past.count) == (5, 5, 0)


def test_api_raw_pages_over_http(client):
    """The tests above call the handler directly; this one goes through the
    query-string parsing and the response_model (total/offset are new and
    required)."""
    async def add():
        async with db.session_scope() as s:
            for n in range(3):
                s.add(_item(f"https://e/h{n}", score=50))
    asyncio.run(add())

    r = client.get("/api/raw", params={"hours": 24, "limit": 2, "offset": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["total"], body["offset"], body["count"]) == (3, 2, 1)
    assert len(body["items"]) == 1
    past = client.get("/api/raw?offset=100000000000000000000").json()
    assert (past["total"], past["offset"], past["count"]) == (3, 3, 0)



def test_display_title_drops_tco_links_and_read_more_tails():
    from ai_news.raw_feed import display_title

    def t(title):
        return display_title(Item(title=title, url="https://e/x"))

    assert t("https://t.co/AbC Now with dates https://t.co/xY") == "Now with dates"
    assert t("Vision paper 2.0 -2026年10月6日 もっと読む") == "Vision paper 2.0 -2026年10月6日"
    assert t("A post Read more →") == "A post"
    assert t("Why You Should Read More") == "Why You Should Read More"   # a real title
    assert t("https://t.co/onlyalink") == "https://t.co/onlyalink"   # nothing left: keep it
    assert t("Plain") == "Plain"


def test_summary_snippet_drops_the_arxiv_preamble():
    from ai_news.raw_feed import _summary_snippet

    it = Item(title="p", url="https://e/p",
              summary="arXiv:2610.04083v1 Announce Type: replace-cross Abstract: Memory poisoning.")
    assert _summary_snippet(it) == "Memory poisoning."
