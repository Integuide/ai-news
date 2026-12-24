"""Tests for the source-adapter seam: registry, RSS parsing, web-search stub."""

from datetime import datetime, timezone

import pytest

from ai_news.sources import get_adapter, has_adapter
from ai_news.sources.base import RawItem, filter_since, registered_types, strip_html, to_utc
from ai_news.sources.rss import parse_feed

SAMPLE_RSS = b"""<?xml version="1.0"?>
<rss version="2.0"><channel><title>Feed</title>
<item><title>Frontier model scaling result</title><link>https://e.com/a</link>
<guid>guid-a</guid><pubDate>Sat, 31 May 2026 10:00:00 GMT</pubDate>
<description>&lt;p&gt;A &lt;b&gt;capability&lt;/b&gt; jump.&lt;/p&gt;</description></item>
<item><title>Old story</title><link>https://e.com/b</link>
<pubDate>Mon, 01 Jan 2024 10:00:00 GMT</pubDate><description>old</description></item>
<item><title>No link should be skipped</title><link></link></item>
</channel></rss>"""


def test_registry_has_core_adapters():
    assert "rss" in registered_types()
    assert "web_search" in registered_types()
    assert has_adapter("rss")
    assert not has_adapter("nope")


def test_get_adapter_unknown_raises():
    with pytest.raises(KeyError):
        get_adapter("does-not-exist")


def test_strip_html():
    assert strip_html("<p>Hello &amp; <b>world</b></p>") == "Hello & world"
    assert strip_html(None) == ""
    long = strip_html("<p>" + "word " * 500 + "</p>", max_len=50)
    assert long.endswith("…") and len(long) <= 60


def test_strip_html_tolerates_non_string():
    """A malformed feed/API field handing a non-string (number, list, dict) is
    treated as empty rather than crashing the calling adapter on the regex sub."""
    assert strip_html(123) == ""
    assert strip_html(["not", "a", "string"]) == ""
    assert strip_html({"k": "v"}) == ""


def test_parse_feed_basic():
    items = parse_feed(SAMPLE_RSS, "feed")
    # The empty-link item is dropped.
    assert len(items) == 2
    first = items[0]
    assert first.title == "Frontier model scaling result"
    assert first.url == "https://e.com/a"
    assert first.external_id == "guid-a"
    assert first.summary == "A capability jump."
    assert first.published_at == datetime(2026, 5, 31, 10, 0, tzinfo=timezone.utc)
    assert first.source_key == "feed"


def test_parse_feed_unescapes_entities():
    """MIRI's WordPress double-escapes entities (dc:creator carried literal
    &nbsp; between coauthor names) — author and title must come out
    entity-unescaped, an empty author None, and a literal angle-bracket token
    in a title must survive (no tag-stripping on titles)."""
    feed = b"""<?xml version="1.0"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/"><channel><title>F</title>
<item><title>Alignment&amp;nbsp;faking in the &lt;thinking&gt; block&amp;#%s;</title>
<link>https://e.com/a</link>
<dc:creator>Alana Friedman&amp;nbsp;and&amp;nbsp;Rob Bensinger</dc:creator></item>
<item><title>T2</title><link>https://e.com/b</link><dc:creator></dc:creator></item>
</channel></rss>""" % (b"9" * 5000)  # a character number html.unescape raises on
    items = parse_feed(feed, "feed")
    assert items[0].title == "Alignment faking in the <thinking> block\ufffd"
    assert items[0].author == "Alana Friedman and Rob Bensinger"
    assert items[1].author is None


def test_filter_since_keeps_new_and_undated():
    items = [
        RawItem(url="u1", title="new", published_at=datetime(2026, 5, 31, tzinfo=timezone.utc)),
        RawItem(url="u2", title="old", published_at=datetime(2024, 1, 1, tzinfo=timezone.utc)),
        RawItem(url="u3", title="undated", published_at=None),
    ]
    kept = filter_since(items, datetime(2026, 1, 1, tzinfo=timezone.utc))
    titles = {i.title for i in kept}
    assert titles == {"new", "undated"}


def test_filter_since_keeps_a_later_date_only_item_from_the_cursors_day():
    """ITEM-1 (2026-11-07 audit): the cursor advances to the newest item's
    value, and for a date-only source (scouts report YYYY-MM-DD; html rows
    carry bare dates) that is midnight of its day — so a strict ``>`` dropped
    every later post dated that same day, permanently. Date-only values now
    compare by date; full timestamps are unchanged."""
    day = datetime(2026, 11, 6, tzinfo=timezone.utc)
    items = [
        RawItem(url="same-day", title="same day", published_at=day),
        RawItem(url="day-before", title="day before", published_at=datetime(2026, 11, 5, tzinfo=timezone.utc)),
        RawItem(url="exact", title="exact instant", published_at=datetime(2026, 11, 6, 9, 30, tzinfo=timezone.utc)),
        RawItem(url="later", title="later instant", published_at=datetime(2026, 11, 6, 9, 31, tzinfo=timezone.utc)),
    ]
    assert {i.title for i in filter_since(items, day)} == {"same day", "exact instant", "later instant"}
    cursor = datetime(2026, 11, 6, 9, 30, tzinfo=timezone.utc)  # a timestamped cursor
    assert {i.title for i in filter_since(items, cursor)} == {"same day", "later instant"}


def test_filter_since_none_returns_all():
    items = [RawItem(url="u", title="t")]
    assert filter_since(items, None) == items


def test_filter_since_naive_cursor_does_not_crash():
    """A SQLite-roundtripped cursor is NAIVE; comparing it to an aware feed date
    used to raise 'can't compare offset-naive and offset-aware datetimes' and
    crash the adapter to []. Coercion via to_utc fixes it (regression)."""
    items = [
        RawItem(url="u1", title="new", published_at=datetime(2026, 5, 31, tzinfo=timezone.utc)),
        RawItem(url="u2", title="old", published_at=datetime(2024, 1, 1, tzinfo=timezone.utc)),
        RawItem(url="u3", title="undated", published_at=None),
    ]
    naive_since = datetime(2026, 1, 1)  # no tzinfo — as SQLite hands it back
    kept = filter_since(items, naive_since)
    assert {i.title for i in kept} == {"new", "undated"}


def test_to_utc_normalises_to_utc():
    from datetime import timedelta

    utc = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert to_utc(utc) == utc and to_utc(utc).tzinfo == timezone.utc  # aware-UTC → same instant
    assert to_utc(datetime(2026, 1, 1)).tzinfo == timezone.utc  # naive → assumed UTC
    # aware NON-UTC must be CONVERTED (not just stamped), so a later strftime('…Z')
    # is correct — the latent X-adapter window-skew the helper exists to prevent.
    plus10 = timezone(timedelta(hours=10))
    assert to_utc(datetime(2026, 1, 1, 10, 0, tzinfo=plus10)) == datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    assert to_utc(None) is None


async def test_rss_adapter_fetch_handles_network_error(monkeypatch):
    """A failing fetch returns [] rather than raising."""
    from ai_news.sources.rss import RSSAdapter

    class FakeSource:
        key = "bad"
        url = "http://127.0.0.1:0/definitely-not-listening"
        config = {}

    adapter = RSSAdapter()
    items = await adapter.fetch_new(FakeSource(), None)
    assert items == []


async def test_rss_adapter_fetch_handles_parse_error(monkeypatch):
    """The fetch succeeds but parsing raises — the adapter still returns []
    (its docstring promises parse failures are swallowed, so parse runs inside
    the try, not only the network call)."""
    from ai_news.sources import rss as rss_mod
    from ai_news.sources.rss import RSSAdapter

    class _R:
        content = SAMPLE_RSS

    async def fake_get(url, *, timeout, user_agent, **kw):
        return _R()

    def explode(*a, **k):
        raise ValueError("feedparser blew up")

    monkeypatch.setattr(rss_mod, "get_with_retry", fake_get)
    monkeypatch.setattr(rss_mod, "parse_feed", explode)

    class FakeSource:
        key = "feed"
        url = "https://example.com/feed.xml"
        config = {}

    items = await RSSAdapter().fetch_new(FakeSource(), None)
    assert items == []


async def test_a_messageless_fetch_failure_still_logs_what_failed(monkeypatch, caplog):
    """httpx timeouts often carry no message; the warning names the type then,
    or the journal reads "RSS fetch failed for msresearch (…): " and nothing
    more (check-logs 2026-10-30). A real message is logged unchanged."""
    import httpx

    from ai_news.sources import rss as rss_mod
    from ai_news.sources.base import exc_text
    from ai_news.sources.rss import RSSAdapter

    async def fake_get(url, *, timeout, user_agent, **kw):
        raise httpx.ReadTimeout("")

    monkeypatch.setattr(rss_mod, "get_with_retry", fake_get)

    class FakeSource:
        key = "msresearch"
        url = "https://example.com/feed/"
        config = {}

    with caplog.at_level("WARNING", logger="ai_news.sources.rss"):
        assert await RSSAdapter().fetch_new(FakeSource(), None) == []
    assert caplog.records[-1].getMessage().endswith("(https://example.com/feed/): ReadTimeout")
    assert exc_text(ValueError("feedparser blew up")) == "feedparser blew up"


async def test_html_adapter_fetch_handles_parse_error(monkeypatch):
    """Same contract for the html adapter: a parse failure after a successful
    fetch degrades to [] rather than crashing the run."""
    from ai_news.sources import html as html_mod
    from ai_news.sources.html import HTMLAdapter

    class _R:
        text = "<html><body>not what parse expects</body></html>"

    async def fake_get(url, *, timeout, user_agent, **kw):
        return _R()

    def explode(*a, **k):
        raise ValueError("parse_index blew up")

    monkeypatch.setattr(html_mod, "get_with_retry", fake_get)
    monkeypatch.setattr(html_mod, "parse_index", explode)

    class FakeSource:
        key = "epoch"
        url = "https://example.com/news"
        config = {}

    items = await HTMLAdapter().fetch_new(FakeSource(), None)
    assert items == []


async def test_web_search_adapter_stub_returns_empty(monkeypatch):
    """With the stub provider (no key), web search yields nothing."""
    from ai_news.llm.provider import reset_provider
    from ai_news.sources.web_search import WebSearchAdapter

    monkeypatch.setattr("ai_news.config.ANTHROPIC_API_KEY", None)
    reset_provider()

    class FakeSource:
        key = "web_search"
        url = None
        config = {"query": "x"}

    items = await WebSearchAdapter().fetch_new(FakeSource(), None)
    assert items == []
    reset_provider()


async def test_web_search_adapter_degrades_on_malformed_results(monkeypatch):
    """Malformed model output is sanitised, not propagated: non-dict entries are
    skipped and a non-datetime ``published_at`` is dropped to ``None`` (a string
    would otherwise poison ``RawItem.published_at`` and crash the ``ingest``
    ``published_at > newest_seen`` comparison, aborting the whole stage)."""
    from ai_news.sources.web_search import WebSearchAdapter

    class FakeProvider:
        async def search_web(self, query, since, *, max_uses=None, label=None):
            return [
                "not-a-dict",                                    # skipped
                None,                                            # skipped
                {"title": "", "url": "https://a"},               # skipped: empty title
                {"title": "no-url", "url": ""},                  # skipped: empty url
                {"title": "strdate", "url": "https://s", "summary": "s",
                 "published_at": "2026-06-01T00:00:00Z"},        # str date -> None
                {"title": "realdate", "url": "https://r",
                 "published_at": datetime(2026, 6, 2, tzinfo=timezone.utc)},  # kept
            ]

    monkeypatch.setattr("ai_news.llm.provider.get_provider", lambda: FakeProvider())

    class FakeSource:
        key = "web_search"
        url = None
        config = {"query": "x"}

    items = await WebSearchAdapter().fetch_new(FakeSource(), None)
    assert [i.url for i in items] == ["https://s", "https://r"]
    assert items[0].published_at is None  # string coerced away
    assert items[1].published_at == datetime(2026, 6, 2, tzinfo=timezone.utc)


async def test_web_search_messageless_failure_names_the_exception(monkeypatch, caplog):
    """The scout is the likeliest call to time out, and a timeout often carries
    no message: the warning names its type rather than ending at the colon
    (#861 review)."""
    import httpx

    from ai_news.sources.web_search import WebSearchAdapter

    class FakeProvider:
        async def search_web(self, query, since, *, max_uses=None, label=None):
            raise httpx.ReadTimeout("")

    monkeypatch.setattr("ai_news.llm.provider.get_provider", lambda: FakeProvider())

    class FakeSource:
        key = "web_search"
        url = None
        config = {"query": "x"}

    with caplog.at_level("WARNING", logger="ai_news.sources.web_search"):
        assert await WebSearchAdapter().fetch_new(FakeSource(), None) == []
    assert caplog.records[-1].getMessage() == "web_search failed: ReadTimeout"


async def test_web_search_adapter_carries_source_name_as_label(monkeypatch):
    """The model's per-result ``source_name`` becomes ``RawItem.source_label`` so
    a grouped scout's items can show the individual lab, not the scout's name."""
    from ai_news.sources.web_search import WebSearchAdapter

    class FakeProvider:
        async def search_web(self, query, since, *, max_uses=None, label=None):
            return [
                {"title": "Qwen3 released", "url": "https://q", "summary": "s",
                 "source_name": "Alibaba Qwen"},
                {"title": "no publisher", "url": "https://n", "summary": "s",
                 "source_name": None},
            ]

    monkeypatch.setattr("ai_news.llm.provider.get_provider", lambda: FakeProvider())

    class FakeSource:
        key = "china_labs"
        url = None
        config = {"query": "x"}

    items = await WebSearchAdapter().fetch_new(FakeSource(), None)
    assert items[0].source_label == "Alibaba Qwen"
    assert items[1].source_label is None


async def test_web_search_adapter_drops_provably_old_items(monkeypatch):
    """With a ``since`` window, results dated before it are dropped; undated ones
    are kept (the model isn't reliable about dates, and URL dedup catches repeats)."""
    from ai_news.sources.web_search import WebSearchAdapter

    class FakeProvider:
        async def search_web(self, query, since, *, max_uses=None, label=None):
            return [
                {"title": "fresh", "url": "https://fresh", "summary": "s",
                 "published_at": datetime(2026, 6, 8, tzinfo=timezone.utc)},   # after window
                {"title": "stale", "url": "https://stale", "summary": "s",
                 "published_at": datetime(2026, 6, 1, tzinfo=timezone.utc)},   # before window -> dropped
                {"title": "undated", "url": "https://undated", "summary": "s"},  # no date -> kept
            ]

    monkeypatch.setattr("ai_news.llm.provider.get_provider", lambda: FakeProvider())

    class FakeSource:
        key = "web_search"
        url = None
        config = {"query": "x"}

    since = datetime(2026, 6, 5, tzinfo=timezone.utc)
    items = await WebSearchAdapter().fetch_new(FakeSource(), since)
    assert [i.url for i in items] == ["https://fresh", "https://undated"]


async def test_web_search_adapter_filters_before_capping(monkeypatch):
    """The cap is applied AFTER the since-filter: stale items the model put ahead
    of fresh ones must not consume cap slots and starve the fresh items."""
    from ai_news import config
    from ai_news.sources.web_search import WebSearchAdapter

    stale = datetime(2026, 6, 1, tzinfo=timezone.utc)
    fresh = datetime(2026, 6, 8, tzinfo=timezone.utc)

    class FakeProvider:
        async def search_web(self, query, since, *, max_uses=None, label=None):
            # Two stale items first, then two fresh ones.
            return [
                {"title": "old1", "url": "https://old1", "published_at": stale},
                {"title": "old2", "url": "https://old2", "published_at": stale},
                {"title": "new1", "url": "https://new1", "published_at": fresh},
                {"title": "new2", "url": "https://new2", "published_at": fresh},
            ]

    monkeypatch.setattr("ai_news.llm.provider.get_provider", lambda: FakeProvider())
    monkeypatch.setattr(config, "WEB_SEARCH_MAX_RESULTS", 2)

    class FakeSource:
        key = "web_search"
        url = None
        config = {"query": "x"}

    since = datetime(2026, 6, 5, tzinfo=timezone.utc)
    items = await WebSearchAdapter().fetch_new(FakeSource(), since)
    # Filter-then-cap keeps both fresh items; cap-then-filter would have left none.
    assert [i.url for i in items] == ["https://new1", "https://new2"]


async def test_web_search_adapter_passes_per_row_max_uses(monkeypatch):
    """Scoped seed rows carry config["max_uses"] (a narrow scout needs 1-2
    searches); the adapter must hand it to the provider, and omit it (None →
    global default) for rows without one — the per-run cost dial. The source
    key rides along as ``label`` so the provider's anomaly notes can name
    WHICH scout's coverage went thin."""
    from ai_news.sources.web_search import WebSearchAdapter

    seen: list = []

    class FakeProvider:
        async def search_web(self, query, since, *, max_uses=None, label=None):
            seen.append((max_uses, label))
            return []

    monkeypatch.setattr("ai_news.llm.provider.get_provider", lambda: FakeProvider())

    class Scoped:
        key = "xai"
        url = "https://x.ai/news"
        config = {"query": "xAI news", "max_uses": 2}

    class General:
        key = "web_search"
        url = None
        config = {"query": "general"}

    await WebSearchAdapter().fetch_new(Scoped(), None)
    await WebSearchAdapter().fetch_new(General(), None)
    assert seen == [(2, "xai"), (None, "web_search")]


async def test_web_search_adapter_zero_max_uses_skips_search(monkeypatch):
    """config["max_uses"] = 0 means 'don't search this row at all' — the falsy
    zero must not fall through to the full default budget."""
    from ai_news.sources.web_search import WebSearchAdapter

    calls: list = []

    class FakeProvider:
        async def search_web(self, query, since, *, max_uses=None, label=None):
            calls.append(max_uses)
            return [{"url": "https://x", "title": "t", "summary": "", "published_at": None}]

    monkeypatch.setattr("ai_news.llm.provider.get_provider", lambda: FakeProvider())

    class ZeroBudget:
        key = "muted"
        url = None
        config = {"query": "muted org", "max_uses": 0}

    items = await WebSearchAdapter().fetch_new(ZeroBudget(), None)
    assert items == []
    assert calls == []  # the provider was never asked to search


# --- seeding reconciliation ---------------------------------------------------


async def test_ensure_sources_seeded_reconciles_drifted_rows(session):
    """Seeding is not insert-only: a re-routed source (type/url/config changed in
    the spec) must take effect on an already-provisioned DB. `enabled` is the
    operator's kill-switch and survives; retired keys are force-disabled."""
    from sqlalchemy import select as sa_select

    from ai_news.models import Source
    from ai_news.sources.seed import RETIRED_SOURCE_KEYS, ensure_sources_seeded

    inserted = await ensure_sources_seeded(session)
    assert inserted > 0

    # Simulate the pre-PR deployed state: epoch was a (dead) RSS row, the
    # operator disabled lesswrong, and the retired risingtide row still exists.
    epoch = (await session.execute(
        sa_select(Source).where(Source.key == "epoch"))).scalars().one()
    epoch.type = "rss"
    epoch.url = "https://epoch.ai/rss.xml"
    epoch.config = {}
    lw = (await session.execute(
        sa_select(Source).where(Source.key == "lesswrong"))).scalars().one()
    lw.enabled = False
    session.add(Source(key="risingtide", name="Rising Tide (X)", type="rss",
                       url="https://helentoner.substack.com/feed", enabled=True))
    await session.flush()

    assert "risingtide" in RETIRED_SOURCE_KEYS  # the case this PR creates
    assert await ensure_sources_seeded(session) == 0  # nothing new to insert

    epoch = (await session.execute(
        sa_select(Source).where(Source.key == "epoch"))).scalars().one()
    assert epoch.type == "html"
    assert epoch.url == "https://epoch.ai/gradient-updates"
    assert epoch.config.get("link_pattern")
    # operator kill-switch survives the reconcile
    lw = (await session.execute(
        sa_select(Source).where(Source.key == "lesswrong"))).scalars().one()
    assert lw.enabled is False
    # retired key force-disabled
    rt = (await session.execute(
        sa_select(Source).where(Source.key == "risingtide"))).scalars().one()
    assert rt.enabled is False


# --- get_with_retry (the shared RSS/html fetch helper) ------------------------


def _retry_client_factory(script):
    """A fake httpx.AsyncClient whose successive get() calls run ``script`` —
    each entry is an Exception to raise or a response object to return."""
    calls = []

    class _Resp:
        status_code = 200
        text = "ok"

        def raise_for_status(self):
            pass

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            calls.append(url)
            step = script[min(len(calls) - 1, len(script) - 1)]
            if isinstance(step, Exception):
                raise step
            return _Resp()

    return _Client, calls


def _status_error(code):
    import httpx

    req = httpx.Request("GET", "https://x")
    return httpx.HTTPStatusError(
        f"{code}", request=req, response=httpx.Response(code, request=req)
    )


async def test_get_with_retry_recovers_from_one_transient_failure(monkeypatch):
    """The reason this helper exists: a single connection reset must not cost
    the whole source-day (observed live on anthropic_news)."""
    import httpx

    from ai_news.sources.base import get_with_retry

    client, calls = _retry_client_factory([httpx.ConnectError("reset"), "ok"])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    resp = await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
    assert resp.text == "ok"
    assert len(calls) == 2  # failed once, retried once


async def test_get_with_retry_raises_after_all_attempts(monkeypatch):
    import httpx

    import pytest

    from ai_news.sources.base import get_with_retry

    client, calls = _retry_client_factory([httpx.ConnectError("down")])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    with pytest.raises(httpx.ConnectError):
        await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
    assert len(calls) == 2  # both attempts spent


async def test_get_with_retry_does_not_retry_definitive_4xx(monkeypatch):
    """A 404/403 won't change in two seconds — fail fast so a permanently-broken
    source doesn't tax every run. 5xx and 429 stay retryable."""
    import httpx

    import pytest

    from ai_news.sources.base import get_with_retry

    client, calls = _retry_client_factory([_status_error(404)])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    with pytest.raises(httpx.HTTPStatusError):
        await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
    assert len(calls) == 1  # no retry on a definitive client error

    client, calls = _retry_client_factory([_status_error(503), "ok"])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    resp = await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
    assert resp.text == "ok" and len(calls) == 2  # 5xx retried

    client, calls = _retry_client_factory([_status_error(429), "ok"])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    resp = await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
    assert resp.text == "ok" and len(calls) == 2  # rate-limit retried


def _browser_tls(monkeypatch, result):
    """Turn the 403 fallback on and stand in for the curl_cffi fetch."""
    from ai_news import config

    calls = []

    async def fake(url, *, timeout, params=None):
        calls.append(url)
        return result

    monkeypatch.setattr(config, "BROWSER_TLS_FALLBACK", True)
    monkeypatch.setattr("ai_news.sources.base._browser_tls_get", fake)
    return calls


async def test_get_with_retry_reads_a_403_over_browser_tls(monkeypatch):
    """Substack's Cloudflare, WordPress.com and ai21 403 httpx on its TLS
    handshake whatever the UA; the Chrome-handshake retry reads them, and the
    caller gets an ordinary httpx.Response with no failure noted."""
    import httpx

    from ai_news.anomalies import drain_anomalies
    from ai_news.sources.base import get_with_retry

    feed = httpx.Response(200, content=b"<rss/>",
                          request=httpx.Request("GET", "https://a.substack.com/feed"))
    tls_calls = _browser_tls(monkeypatch, feed)
    client, calls = _retry_client_factory([_status_error(403)])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    resp = await get_with_retry("https://a.substack.com/feed", timeout=1, user_agent="t",
                                retry_wait=0)
    assert resp.content == b"<rss/>"
    assert len(calls) == 1 and tls_calls == ["https://a.substack.com/feed"]
    assert drain_anomalies() == []


async def test_get_with_retry_keeps_the_403_when_browser_tls_fails_too(monkeypatch):
    """Still walled (or curl itself failed): the original 403 is the terminal
    failure, noted once, exactly as before the fallback existed."""
    import httpx
    import pytest

    from ai_news.anomalies import drain_anomalies
    from ai_news.sources.base import get_with_retry

    walled = httpx.Response(403, request=httpx.Request("GET", "https://x"))
    for result in (walled, None):
        tls_calls = _browser_tls(monkeypatch, result)
        client, calls = _retry_client_factory([_status_error(403)])
        monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
        assert exc.value.response.status_code == 403
        assert len(calls) == 1 and len(tls_calls) == 1
        assert [n["message"] for n in drain_anomalies()] == ["GET x failed: HTTP 403"]


async def test_get_with_retry_browser_tls_only_for_a_403_and_only_when_on(monkeypatch):
    import httpx
    import pytest

    from ai_news import config
    from ai_news.sources.base import get_with_retry

    ok = httpx.Response(200, request=httpx.Request("GET", "https://x"))
    tls_calls = _browser_tls(monkeypatch, ok)
    client, _ = _retry_client_factory([_status_error(404)])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    with pytest.raises(httpx.HTTPStatusError):
        await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
    assert tls_calls == []  # a 404 is gone, not walled

    monkeypatch.setattr(config, "BROWSER_TLS_FALLBACK", False)
    client, _ = _retry_client_factory([_status_error(403)])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    with pytest.raises(httpx.HTTPStatusError):
        await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
    assert tls_calls == []  # the kill-switch restores httpx-only


async def test_browser_tls_get_hands_back_a_decoded_httpx_response(monkeypatch):
    """curl has already decompressed the body: the encoding headers must not
    survive into the httpx.Response, or httpx would gunzip plain bytes. The
    final (post-redirect) URL becomes the response URL, which the html adapter
    resolves relative links against."""
    import httpx
    from curl_cffi.requests import Headers

    from ai_news.sources import base

    seen = {}

    class _Resp:
        status_code = 200
        headers = Headers([("Content-Type", "application/rss+xml"),
                           ("Content-Encoding", "gzip"), ("Content-Length", "3")])
        content = b"<rss>caf\xc3\xa9</rss>"
        url = "https://final.example/feed/"

    class _Session:
        def __init__(self, **kw):
            seen["init"] = kw

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kw):
            seen["get"] = (url, kw)
            return _Resp()

    monkeypatch.setattr("curl_cffi.requests.AsyncSession", _Session)
    resp = await base._browser_tls_get("https://x/feed", timeout=5)
    assert isinstance(resp, httpx.Response)
    assert resp.content == b"<rss>caf\xc3\xa9</rss>" and resp.text == "<rss>café</rss>"
    assert "content-encoding" not in resp.headers
    assert resp.headers["content-type"] == "application/rss+xml"
    assert str(resp.url) == "https://final.example/feed/"
    assert seen["init"]["impersonate"] == "chrome"
    # An honest bot UA: WordPress.com walled the stale "Chrome/124" UA even
    # over Chrome's handshake.
    assert seen["get"][1]["headers"] == {"User-Agent": base._BROWSER_TLS_UA}

    class _Boom(_Session):
        async def get(self, url, **kw):
            raise RuntimeError("curl: (35) TLS connect error")

    monkeypatch.setattr("curl_cffi.requests.AsyncSession", _Boom)
    assert await base._browser_tls_get("https://x/feed", timeout=5) is None


async def test_missing_curl_cffi_leaves_the_403_standing(monkeypatch):
    """A box that skipped the requirements install must fail exactly as before
    the retry existed: one attempt, the 403 noted — not an ImportError that
    retry_transient would retry and note as a different failure."""
    import sys

    import httpx
    import pytest

    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.sources.base import get_with_retry

    monkeypatch.setattr(config, "BROWSER_TLS_FALLBACK", True)
    monkeypatch.setitem(sys.modules, "curl_cffi.requests", None)  # import → ImportError
    client, calls = _retry_client_factory([_status_error(403)])
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", client)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await get_with_retry("https://x", timeout=1, user_agent="t", retry_wait=0)
    assert exc.value.response.status_code == 403 and len(calls) == 1
    assert [n["message"] for n in drain_anomalies()] == ["GET x failed: HTTP 403"]


def test_seed_has_good_ancestors_html_row():
    """Good Ancestors is seeded as an html scrape of its monthly newsletter index."""
    from ai_news.models import SourceType
    from ai_news.sources.seed import CATEGORY_SUBSTACKS, SEED_SOURCES

    ga = next((s for s in SEED_SOURCES if s["key"] == "good_ancestors"), None)
    assert ga is not None, "good_ancestors missing from the seed"
    assert str(ga["type"]) == str(SourceType.HTML)
    assert ga["url"] == "https://www.goodancestors.org.au/newsletter"
    assert ga["category"] == CATEGORY_SUBSTACKS
    assert ga["config"].get("link_pattern")


def test_good_ancestors_link_pattern_matches_monthly_issues():
    """The pattern captures /newsletter/YYYY-MM (and combined /YYYY-MM-MM), but
    not the index page or nav slugs."""
    import re

    from ai_news.sources.seed import SEED_SOURCES

    ga = next(s for s in SEED_SOURCES if s["key"] == "good_ancestors")
    pat = re.compile(ga["config"]["link_pattern"])
    assert pat.search("/newsletter/2026-06")
    assert pat.search("/newsletter/2025-10-11")  # a combined-month issue
    assert not pat.search("/newsletter")
    assert not pat.search("/newsletter/subscribe")


def test_transluce_link_pattern_matches_posts_not_nav():
    """/research is the post index again (selection audit 2026-12-04: /news,
    the index since the ~2026-07-30 redesign, became a press page). Posts
    live at root-level slugs and at /investigations/blog/<slug> (verified
    against the served no-JS HTML), and the nav slugs stay excluded."""
    import re

    from ai_news.sources.seed import SEED_SOURCES

    tl = next(s for s in SEED_SOURCES if s["key"] == "transluce")
    assert tl["url"] == "https://transluce.org/research"
    pat = re.compile(tl["config"]["link_pattern"])
    # Real post slugs from the live /research index.
    assert pat.search("/pathological-behaviors")
    assert pat.search("/embedded-assessment-pilot-with-openai")
    assert pat.search("/2025-fundraiser")  # digit-leading slugs are posts too
    assert pat.search("/investigations/blog/public-benchmark-runs")
    for nav in ("/donate", "/news", "/research", "/docent", "/about", "/press",
                "/investigations", "/governance",
                "/independence-and-transparency-policy",
                "/responsible-disclosure-policy",
                # Section and product pages, never posts.
                "/research/evaluations", "/docent/blog", "/docent/changelog",
                "/investigations/blog"):
        assert not pat.search(nav), nav


def test_generalist_link_pattern_matches_posts_not_section_tabs():
    """Posts live at /blog/<slug> (slugs can carry dots — /blog/gen-1.5); the
    blog's section tabs (/blog/research etc.) are index pages, not posts."""
    import re

    from ai_news.sources.seed import SEED_SOURCES

    gen = next(s for s in SEED_SOURCES if s["key"] == "generalist")
    pat = re.compile(gen["config"]["link_pattern"])
    assert pat.search("/blog/gen-1.5")
    assert pat.search("/blog/research-agents")  # tab-prefixed slug is a post
    for tab in ("/blog/research", "/blog/ideas", "/blog/stories", "/blog/company"):
        assert not pat.search(tab)
    assert not pat.search("/blog")


def test_cerebras_and_guidelight_link_patterns_match_posts():
    """The two other 2026-08-21 rows: plain /blog/<slug> posts (dots allowed),
    never the index page or a nested path."""
    import re

    from ai_news.sources.seed import SEED_SOURCES

    for key in ("cerebras", "guidelight"):
        row = next(s for s in SEED_SOURCES if s["key"] == key)
        pat = re.compile(row["config"]["link_pattern"])
        assert pat.search("/blog/some-post-1.2"), key
        assert not pat.search("/blog"), key
        assert not pat.search("/blog/some-post/nested"), key


def test_us_caisi_row_polls_the_renamed_caissi_feed():
    """NIST renamed CAISI → CAISSI; the old caisi-research-blog/rss.xml 404s
    (prod, every run from 2026-09-30) and doesn't redirect like the page does.
    Same key — ensure_sources_seeded reconciles the URL onto the existing row."""
    from ai_news.sources.seed import SEED_SOURCES

    # The key is the identity the deploy reconcile matches on — renaming it
    # would orphan the prod row (and its cursor) instead of updating it.
    row = next(s for s in SEED_SOURCES if s["key"] == "aisi_us_caisi")
    assert row["url"] == "https://www.nist.gov/blogs/caissi-research-blog/rss.xml"
    assert not [s["key"] for s in SEED_SOURCES if "caisi-research-blog" in (s["url"] or "")]


def test_eu_ai_office_row_reads_the_host_feed_again():
    """digital-strategy.ec.europa.eu 403'd datacenter egress at CloudFront from
    2026-10-21 to 10-26, so aisi_eu was a scout for a week; the feed reads again
    (check-logs 2026-10-30), and the feed is the cheaper, fuller read. Same key,
    reader link unchanged — the AI Office page, not the site-wide feed."""
    from ai_news.sources.seed import SEED_SOURCES

    row = next(s for s in SEED_SOURCES if s["key"] == "aisi_eu")
    assert row["type"] == "rss"
    assert row["config"] == {"feed_url": "https://digital-strategy.ec.europa.eu/en/rss.xml"}
    assert row["url"].endswith("/policies/ai-office")


def test_transformer_circuits_row_reads_the_sites_atom_feed():
    """Anthropic's interpretability team publishes on its own site, which none
    of the other Anthropic rows list, and its Atom feed is the one path that
    answers (probed 2026-12-04). The reader link stays the site; the entries
    carry relative-looking paths as full URLs and a date each."""
    from ai_news.sources.seed import SEED_SOURCES

    row = next(s for s in SEED_SOURCES if s["key"] == "transformer_circuits")
    assert row["type"] == "rss"
    assert row["url"] == "https://transformer-circuits.pub/"
    assert row["config"] == {"feed_url": "https://transformer-circuits.pub/feed.xml"}
    assert row["org"] == "anthropic"

    feed = """<?xml version='1.0' encoding='utf-8'?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Transformer Circuits Thread</title>
  <link href="https://transformer-circuits.pub/feed.xml" rel="self" />
  <entry>
    <title>An example update</title>
    <link href="https://transformer-circuits.pub/2026/example-update/index.html" />
    <id>https://transformer-circuits.pub/2026/example-update/index.html</id>
    <updated>2026-12-03T00:00:00+00:00</updated>
    <summary>What the team is working on.</summary>
  </entry>
</feed>"""
    (item,) = parse_feed(feed, source_key="transformer_circuits")
    assert item.url == "https://transformer-circuits.pub/2026/example-update/index.html"
    assert item.title == "An example update"
    assert item.published_at == datetime(2026, 12, 3, tzinfo=timezone.utc)


def test_benjamintodd_row_reads_the_blogs_own_feed():
    """A Substack on its own domain: /feed answers the adapter directly, where
    a raw *.substack.com feed needs the browser-TLS retry (probed 2026-12-11:
    200, 20 dated entries). The essay is the source; the author's X posts
    point at it."""
    from ai_news.sources.seed import CATEGORY_SUBSTACKS, SEED_SOURCES

    row = next(s for s in SEED_SOURCES if s["key"] == "benjamintodd")
    assert row["type"] == "rss"
    assert row["url"] == "https://benjamintodd.org"
    assert row["config"] == {"feed_url": "https://benjamintodd.org/feed"}
    assert row["category"] == CATEGORY_SUBSTACKS

    feed = """<?xml version="1.0" encoding="UTF-8"?>
<rss xmlns:dc="http://purl.org/dc/elements/1.1/" version="2.0">
  <channel>
    <title>Benjamin Todd</title>
    <link>https://benjamintodd.org</link>
    <item>
      <title><![CDATA[An example essay]]></title>
      <description><![CDATA[What the measurements show.]]></description>
      <link>https://benjamintodd.org/p/an-example-essay</link>
      <guid isPermaLink="false">https://benjamintodd.org/p/an-example-essay</guid>
      <pubDate>Mon, 07 Dec 2026 22:31:56 GMT</pubDate>
    </item>
  </channel>
</rss>"""
    (entry,) = parse_feed(feed)
    assert entry.url == "https://benjamintodd.org/p/an-example-essay"
    assert entry.title == "An example essay"
    assert entry.published_at == datetime(2026, 12, 7, 22, 31, 56, tzinfo=timezone.utc)


def test_lawfare_row_is_a_scoped_scout():
    """lawfaremedia.org 403s datacenter egress across the whole host (the
    droplet on 10 of 14 runs 10-24..11-06, and a GitHub runner on every URL,
    browser-TLS retry included), so the html topic-page row became a scoped
    web_search scout (check-logs 2026-11-06). Same key, so the deploy reconcile
    updates the prod row in place. Same reader link and category, so /sources
    still lists it under the media outlets."""
    from ai_news.sources.seed import CATEGORY_SUBSTACKS, SEED_SOURCES

    row = next(s for s in SEED_SOURCES if s["key"] == "lawfare")
    assert row["type"] == "web_search"
    assert "lawfaremedia.org" in row["config"]["query"]
    # AI-first, not a bare cyber / national-security beat: most of Lawfare's
    # output is non-AI, and a scout's results all go to the scorer.
    assert "AI law, policy" in row["config"]["query"]
    assert "including AI in cybersecurity" in row["config"]["query"]
    assert "index_url" not in row["config"] and "link_pattern" not in row["config"]
    assert row["url"] == "https://www.lawfaremedia.org/"
    assert row["category"] == CATEGORY_SUBSTACKS


def test_chinatalk_still_seeded():
    """ChinaTalk was already a source — guard against an accidental removal."""
    from ai_news.sources.seed import SEED_SOURCES

    ct = next((s for s in SEED_SOURCES if s["key"] == "chinatalk"), None)
    assert ct is not None and ct["url"] == "https://www.chinatalk.media/feed"


# --- retry_transient (the core the three retry wrappers share) ---------------


async def test_retry_transient_reports_the_terminal_failure_once():
    """``on_terminal`` fires exactly once — with the definitive 4xx, or with
    the last failure once attempts are exhausted — and never on success."""
    import httpx
    import pytest

    from ai_news.sources.base import retry_transient

    seen: list[Exception] = []
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow")
        return "ok"

    assert await retry_transient(flaky, retry_wait=0, on_terminal=seen.append) == "ok"
    assert calls["n"] == 2 and seen == []

    async def down():
        raise httpx.ConnectError("down")

    with pytest.raises(httpx.ConnectError):
        await retry_transient(down, retry_wait=0, on_terminal=seen.append)
    assert len(seen) == 1 and isinstance(seen[0], httpx.ConnectError)

    async def gone():
        raise _status_error(404)

    seen.clear()
    with pytest.raises(httpx.HTTPStatusError):
        await retry_transient(gone, attempts=3, retry_wait=0, on_terminal=seen.append)
    assert len(seen) == 1  # definitive: reported once, no second attempt

    # A caller's own ValueError (a malformed-but-200 answer) is retryable too.
    calls["n"] = 0

    async def malformed_then_fine():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("GraphQL reported errors")
        return {"data": 1}

    assert await retry_transient(malformed_then_fine, retry_wait=0) == {"data": 1}


async def test_get_with_retry_passes_query_params_only_when_given(monkeypatch):
    """``params`` (the Manifold client's search filters) reaches the client
    call; without it the call shape is unchanged for the existing callers."""
    from ai_news.sources.base import get_with_retry

    calls = []

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            pass

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kw):
            calls.append((url, kw))
            return _Resp()

    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", _Client)
    await get_with_retry("https://x/a", timeout=1, user_agent="t")
    await get_with_retry("https://x/b", timeout=1, user_agent="t", params={"q": 1})
    assert calls == [("https://x/a", {}), ("https://x/b", {"params": {"q": 1}})]


def test_selection_audit_2026_11_07_source_calls():
    """#898's calls: hf_papers keeps only the day's most-upvoted papers (the
    index lists them in upvote order), and the Australian scout reaches
    parliament and ministers, not just the agencies."""
    from ai_news.sources.seed import SEED_SOURCES, SourceType

    hf = next(s for s in SEED_SOURCES if s["key"] == "hf_papers")
    assert hf["type"] == SourceType.HTML
    assert hf["config"]["limit"] == 10

    au = next(s for s in SEED_SOURCES if s["key"] == "australia_ai")
    assert au["type"] == SourceType.WEB_SEARCH
    query = au["config"]["query"]
    assert "parliament" in query and "ministers'" in query
    assert "Australian AI Safety Institute" in query  # the agencies stay in
