"""Tests for the Hacker News adapter: Algolia parsing, URL fallback, the points
floor + per-run cap, the recency window (+ the accrual-grace widening), and
graceful degradation."""

import json
import re
from datetime import datetime, timedelta, timezone

from ai_news import config
from ai_news.sources import get_adapter, has_adapter
from ai_news.sources.base import registered_types
from ai_news.sources.hackernews import HackerNewsAdapter, parse_search

# A fixed creation instant for the fixtures (epoch seconds, UTC).
_T = int(datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc).timestamp())

SAMPLE = json.dumps(
    {
        "hits": [
            {
                "objectID": "111",
                "title": "New frontier model beats every benchmark",
                "url": "https://lab.example/post",
                "points": 420,
                "num_comments": 137,
                "created_at_i": _T,
                "created_at": "2026-06-15T12:00:00.000Z",
            },
            {
                # Text post (Ask HN): no external url -> link the HN thread,
                # body becomes the summary.
                "objectID": "222",
                "title": "Ask HN: how are you using local LLMs?",
                "url": None,
                "story_text": "I&#x27;ve been running models locally and ...",
                "points": 150,
                "num_comments": 60,
                "created_at_i": _T - 3600,
            },
            {
                # Malformed hits below must be skipped, not crash the parse.
                "objectID": "333",
                "title": "",  # titleless -> skipped
                "url": "https://x.example",
                "points": 999,
            },
            "not-a-dict",
            {"title": "no id", "url": "https://y.example", "points": 10},
        ]
    }
).encode("utf-8")


class _Source:
    def __init__(self, key="hackernews", cfg=None):
        self.key = key
        self.url = "https://news.ycombinator.com/"
        self.config = cfg or {}


def test_registered():
    assert "hackernews" in registered_types()
    assert has_adapter("hackernews")
    assert get_adapter("hackernews").type == "hackernews"


def test_parse_basic_and_external_link():
    items = parse_search(SAMPLE, "hackernews")
    # Two valid stories; the titleless / non-dict / id-less hits are dropped.
    assert len(items) == 2
    first = items[0]
    assert first.title == "New frontier model beats every benchmark"
    assert first.url == "https://lab.example/post"  # external article wins
    assert first.external_id == "hn-111"
    assert first.source_key == "hackernews"
    assert first.raw == {"points": 420, "num_comments": 137}
    # The structured copy of the traction (→ Item.engagement, prompt signals).
    assert first.engagement == {"hn_points": 420, "hn_comments": 137}
    assert first.published_at == datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
    assert "420 points, 137 comments on Hacker News" in first.summary


def test_text_post_links_thread_and_uses_body_summary():
    items = parse_search(SAMPLE, "hackernews")
    ask = next(i for i in items if i.external_id == "hn-222")
    # No external url -> the discussion thread is the link.
    assert ask.url == "https://news.ycombinator.com/item?id=222"
    # story_text is HTML-unescaped into the summary, with the traction line.
    assert "running models locally" in ask.summary
    assert "150 points, 60 comments on Hacker News" in ask.summary


def test_external_article_credited_to_hosting_site():
    """An external link is credited to the site that hosts it, never to
    "Hacker News" (the aggregator we found it on) — a mapped outlet gets its
    pretty name, an unmapped host its bare domain (www./subdomains handled)."""
    payload = json.dumps(
        {
            "hits": [
                {"objectID": "1", "title": "a", "url": "https://www.bloomberg.com/news/x", "points": 200},
                {"objectID": "2", "title": "b", "url": "https://opinion.washingtonpost.com/y", "points": 200},
                {"objectID": "3", "title": "c", "url": "https://thezvi.wordpress.com/2026/z", "points": 200},
            ]
        }
    )
    labels = {i.external_id: i.source_label for i in parse_search(payload, "hackernews")}
    assert labels == {
        "hn-1": "Bloomberg",
        "hn-2": "The Washington Post",
        "hn-3": "thezvi.wordpress.com",
    }


def test_text_post_keeps_hacker_news_credit():
    """A thread-linked text post has no hosting site — source_label stays None
    so the item falls back to the feed name "Hacker News"."""
    items = parse_search(SAMPLE, "hackernews")
    ask = next(i for i in items if i.external_id == "hn-222")
    assert ask.source_label is None
    linked = next(i for i in items if i.external_id == "hn-111")
    assert linked.source_label == "lab.example"


def test_parse_garbage_returns_empty():
    assert parse_search(b"not json", "hackernews") == []
    assert parse_search(json.dumps({"nope": 1}), "hackernews") == []
    assert parse_search(json.dumps({"hits": "not-a-list"}), "hackernews") == []


def test_non_http_external_url_falls_back_to_thread():
    payload = json.dumps(
        {"hits": [{"objectID": "9", "title": "t", "url": "javascript:alert(1)", "points": 200}]}
    )
    items = parse_search(payload, "hackernews")
    assert items[0].url == "https://news.ycombinator.com/item?id=9"


async def test_fetch_applies_points_floor_in_query(monkeypatch):
    """The floor + recency window go into the Algolia numericFilters, so the API
    drops low-traction and already-seen stories server-side."""
    captured = {}

    async def fake_get(url, *, timeout, user_agent, **kw):
        captured["url"] = url

        class _R:
            content = SAMPLE

        return _R()

    monkeypatch.setattr("ai_news.sources.hackernews.get_with_retry", fake_get)
    since = datetime(2026, 6, 14, 0, 0, tzinfo=timezone.utc)
    items = await HackerNewsAdapter().fetch_new(_Source(cfg={"min_points": 75}), since)
    assert "points%3E%3D75" in captured["url"]  # points>=75 url-encoded
    assert f"created_at_i%3E{int(since.timestamp())}" in captured["url"]
    assert {i.external_id for i in items} == {"hn-111", "hn-222"}


async def test_fetch_widens_recent_cursor_by_accrual_grace(monkeypatch):
    """A cursor newer than the accrual grace must NOT bound the query: points
    accrue after creation, so the window always reaches ~2 days back or a
    late floor-crosser (created before the cursor, over the floor only now)
    would be excluded forever."""
    captured = {}

    async def fake_get(url, *, timeout, user_agent, **kw):
        captured["url"] = url

        class _R:
            content = SAMPLE

        return _R()

    monkeypatch.setattr("ai_news.sources.hackernews.get_with_retry", fake_get)
    before = datetime.now(timezone.utc)
    since = before - timedelta(hours=1)  # a fresh cursor from yesterday's run
    await HackerNewsAdapter().fetch_new(_Source(), since)
    sent = int(re.search(r"created_at_i%3E(\d+)", captured["url"]).group(1))
    # The query window starts ~48h back, not at the 1h-old cursor.
    assert sent <= int((before - timedelta(hours=47)).timestamp())
    assert sent >= int((before - timedelta(hours=49)).timestamp())


async def test_fetch_keeps_late_floor_crossers_and_caps_only_fresh(monkeypatch):
    """Stories created before the cursor (they crossed the points floor late)
    pass the client-side filter and are returned UNCAPPED — the adapter can't
    tell a re-read from a marginal late crosser, so a points-ranked cut of the
    grace zone would drop exactly the low-point crosser this re-read exists to
    catch (ingest's dedup discards the re-reads instead). Only the fresh
    (post-cursor) segment is capped."""
    now = datetime.now(timezone.utc)
    cursor = now - timedelta(hours=2)

    def hit(object_id, points, created):
        return {
            "objectID": object_id, "title": f"story {object_id}",
            "url": f"https://e/{object_id}", "points": points,
            "created_at_i": int(created.timestamp()),
        }

    payload = json.dumps({"hits": [
        # Grace zone (created before the cursor): yesterday's toppers (likely
        # already-ingested re-reads) outranking every fresh story on points...
        hit("g1", 700, now - timedelta(hours=30)),
        hit("g2", 500, now - timedelta(hours=28)),
        hit("g3", 400, now - timedelta(hours=26)),
        # ...and the MARGINAL late crosser: lowest points of the whole batch,
        # so any capped/points-ranked grace cut would drop it first.
        hit("g-marginal", 105, now - timedelta(hours=40)),
        # Fresh (created after the cursor).
        hit("f1", 150, now - timedelta(hours=1)),
        hit("f2", 120, now - timedelta(minutes=30)),
        hit("f3", 110, now - timedelta(minutes=10)),
    ]}).encode("utf-8")

    async def fake_get(url, *, timeout, user_agent, **kw):
        class _R:
            content = payload

        return _R()

    monkeypatch.setattr("ai_news.sources.hackernews.get_with_retry", fake_get)
    items = await HackerNewsAdapter().fetch_new(_Source(cfg={"max_items": 2}), cursor)
    ids = [i.external_id for i in items]
    # Fresh stories keep their full cap despite lower points; the whole grace
    # zone rides along — including the marginal crosser at the points tail.
    assert ids == ["hn-f1", "hn-f2", "hn-g1", "hn-g2", "hn-g3", "hn-g-marginal"]


async def test_fetch_caps_to_highest_voted(monkeypatch):
    """The per-run cap keeps the highest-voted stories, not just the newest."""
    hits = [
        {"objectID": str(i), "title": f"story {i}", "url": f"https://e/{i}",
         "points": i * 10, "num_comments": i, "created_at_i": _T - i}
        for i in range(1, 8)
    ]
    payload = json.dumps({"hits": hits}).encode("utf-8")

    async def fake_get(url, *, timeout, user_agent, **kw):
        class _R:
            content = payload

        return _R()

    monkeypatch.setattr("ai_news.sources.hackernews.get_with_retry", fake_get)
    items = await HackerNewsAdapter().fetch_new(_Source(cfg={"max_items": 3, "min_points": 0}), None)
    # Top 3 by points: 70, 60, 50 (objectIDs 7, 6, 5).
    assert [i.external_id for i in items] == ["hn-7", "hn-6", "hn-5"]


async def test_fetch_degrades_to_empty_on_error(monkeypatch):
    async def boom(url, *, timeout, user_agent, **kw):
        raise RuntimeError("network down")

    monkeypatch.setattr("ai_news.sources.hackernews.get_with_retry", boom)
    items = await HackerNewsAdapter().fetch_new(_Source(), None)
    assert items == []


async def test_fetch_degrades_to_empty_on_parse_error(monkeypatch):
    """The fetch succeeds but the parse stage raises — the adapter still honors
    its own "degrades to [] on any fetch/parse failure" contract (parse/filter/
    sort run inside the try, not only the network call)."""
    async def fake_get(url, *, timeout, user_agent, **kw):
        class _R:
            content = SAMPLE

        return _R()

    def explode(*a, **k):
        raise ValueError("malformed hit blew up parsing")

    monkeypatch.setattr("ai_news.sources.hackernews.get_with_retry", fake_get)
    monkeypatch.setattr("ai_news.sources.hackernews.parse_search", explode)
    items = await HackerNewsAdapter().fetch_new(_Source(), None)
    assert items == []


def test_config_defaults_sane():
    assert config.HACKERNEWS_MIN_POINTS >= 0
    assert config.HACKERNEWS_MAX_ITEMS >= 1
    assert config.HACKERNEWS_API_BASE.startswith("https://")


async def test_fetch_accepts_a_naive_cursor(monkeypatch):
    """A SQLite round-trip hands the cursor back naive; the adapter must treat
    it as UTC (not local time) when building the Algolia window, and must not
    crash on the compare — the ``to_utc`` rule every adapter follows."""
    captured = {}

    async def fake_get(url, *, timeout, user_agent, **kw):
        captured["url"] = url

        class _R:
            content = SAMPLE

        return _R()

    monkeypatch.setattr("ai_news.sources.hackernews.get_with_retry", fake_get)
    naive = datetime(2026, 6, 14, 0, 0)  # no tzinfo — as SQLite hands it back
    items = await HackerNewsAdapter().fetch_new(_Source(), naive)
    utc_ts = int(datetime(2026, 6, 14, 0, 0, tzinfo=timezone.utc).timestamp())
    assert f"created_at_i%3E{utc_ts}" in captured["url"]
    assert {i.external_id for i in items} == {"hn-111", "hn-222"}
