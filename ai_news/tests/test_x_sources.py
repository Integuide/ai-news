"""Tests for the X / Twitter adapter (official API, app-only Bearer).

All offline: no network. The fetch/resolve tests inject an ``httpx.MockTransport``
so we exercise the real request-building + pagination + parsing without hitting X.
The hermetic fixture nulls ``X_API_BEARER_TOKEN``; tests that need it set it back.
"""

from datetime import datetime, timezone

import httpx
import pytest

from ai_news import config
from ai_news.models import Source, SourceCursor, SourceType
from ai_news.sources import get_adapter, has_adapter
from ai_news.sources.base import filter_since, registered_types
from ai_news.sources.x import (
    StatusContext,
    XAdapter,
    _parse_created_at,
    classify_kind,
    fetch_status_contexts,
    parse_status_url,
    parse_tweets,
    resolve_user_ids,
)
from ai_news.sources.x_seed import (
    X_ACCOUNTS,
    X_ACCOUNTS_DISABLED,
    X_ORG_ACCOUNTS,
    X_RETIRED_SOURCE_KEYS,
    _source_key,
    ensure_x_sources_seeded,
)
from ai_news.sources.x_stats import cost_report, record_x_ingest_stats

SAMPLE_TIMELINE = {
    "data": [
        {
            "id": "1800000000000000002",
            "text": "New eval results on agentic coding.\n\nDetails in the thread →",
            "created_at": "2026-06-07T10:00:00.000Z",
            "lang": "en",
            "public_metrics": {"like_count": 1200, "retweet_count": 340,
                               "reply_count": 55, "impression_count": "junk"},
        },
        {
            "id": "1800000000000000001",
            "text": "An older post from two days ago",
            "created_at": "2026-06-05T09:00:00.000Z",
        },
        {"id": "", "text": "no id — dropped"},
    ],
    "meta": {"result_count": 2},
}

SAMPLE_USER_LOOKUP = {"data": {"id": "44196397", "username": "foo", "name": "Foo"}}
SAMPLE_BATCH_LOOKUP = {
    "data": [
        {"id": "111", "username": "ESYudkowsky", "name": "Eliezer Yudkowsky"},
        {"id": "222", "username": "karpathy", "name": "Andrej Karpathy"},
    ]
}


class FakeSource:
    """Minimal stand-in for the Source ORM object the adapter reads."""

    def __init__(self, **config_kw):
        self.key = "x_foo"
        self.config = config_kw


def _inject_transport(monkeypatch, handler):
    """Make the adapter's httpx.AsyncClient route through a MockTransport."""
    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real(*args, **kwargs)

    monkeypatch.setattr("ai_news.sources.x.httpx.AsyncClient", factory)


# --- registry ---------------------------------------------------------------


def test_registry_has_x_adapter():
    assert "x" in registered_types()
    assert has_adapter("x")
    assert get_adapter("x").type == "x"


# --- pure parsing -----------------------------------------------------------


def test_parse_created_at():
    assert _parse_created_at("2026-06-07T10:00:00.000Z") == datetime(
        2026, 6, 7, 10, 0, tzinfo=timezone.utc
    )
    assert _parse_created_at("2026-06-07T10:00:00Z").tzinfo == timezone.utc
    assert _parse_created_at(None) is None
    assert _parse_created_at("not-a-date") is None


def test_parse_tweets_basic():
    items = parse_tweets(SAMPLE_TIMELINE, "foo")
    # The id-less tweet is dropped.
    assert len(items) == 2
    first = items[0]
    assert first.url == "https://x.com/foo/status/1800000000000000002"
    assert first.external_id == "1800000000000000002"
    assert first.author == "@foo"
    assert first.source_key == "x:foo"
    # Title is a one-lined, truncated form; summary keeps the full text.
    assert "\n" not in first.title
    assert first.summary.startswith("New eval results")
    assert first.published_at == datetime(2026, 6, 7, 10, 0, tzinfo=timezone.utc)
    # public_metrics → engagement (the headline pair only); a tweet without
    # metrics carries None.
    assert first.engagement == {"x_likes": 1200, "x_reposts": 340}
    assert items[1].engagement is None


def test_parse_tweets_prefers_note_tweet_full_text():
    """A long post's full body lives in ``note_tweet`` (now requested by the
    timeline fetch too) — ``summary`` must carry it, not the API's 280-char
    truncation, since a Quick-Take card quotes ``summary`` verbatim (the
    2026-08-07 mid-sentence card cuts)."""
    full = "word " * 80 + "the end."
    payload = {"data": [{
        "id": "7", "text": "word word word… https://t.co/abc",
        "note_tweet": {"text": full},
        "created_at": "2026-08-07T10:00:00Z",
    }]}
    (item,) = parse_tweets(payload, "foo")
    assert item.summary == full.strip()
    assert item.title.startswith("word")


def test_parse_tweets_decodes_html_entities():
    """The v2 API escapes ``&``/``<``/``>`` in every text field; a Quick-Take
    card quotes the words verbatim, so decode once at the door (2026-09-22:
    readers saw ``r &gt; 1`` and ``&amp;amp;`` in the cards)."""
    payload = {"data": [{
        "id": "8", "text": "r &gt; 1 &amp; Davidson &amp; Houlden &lt;3",
        "created_at": "2026-09-22T10:00:00Z",
    }]}
    (item,) = parse_tweets(payload, "foo")
    assert item.summary == "r > 1 & Davidson & Houlden <3"
    assert item.title == "r > 1 & Davidson & Houlden <3"
    # Exactly those three, in one pass: a legacy semicolon-less name that
    # ``html.unescape`` would read (``&not`` → ¬) stays the author's own
    # characters, and an escaped ``&amp;lt;`` is the literal ``&lt;`` the
    # author typed (#677 review).
    payload = {"data": [{
        "id": "9", "text": "Claude &not GPT &amp;lt; &copy 2026 &#39;q&#39;",
        "created_at": "2026-09-22T10:00:00Z",
    }]}
    (item,) = parse_tweets(payload, "foo")
    assert item.summary == "Claude &not GPT &lt; &copy 2026 &#39;q&#39;"


def test_parse_tweets_empty_payload():
    assert parse_tweets({}, "foo") == []
    assert parse_tweets({"data": []}, "foo") == []


def test_parse_tweets_truncates_long_title():
    long = {"data": [{"id": "9", "text": "word " * 100, "created_at": "2026-06-07T10:00:00Z"}]}
    (item,) = parse_tweets(long, "foo")
    assert item.title.endswith("…") and len(item.title) <= 201
    assert item.summary == ("word " * 100).strip() or item.summary.startswith("word")


def test_filter_since_keeps_new_and_undated():
    items = parse_tweets(SAMPLE_TIMELINE, "foo")
    kept = filter_since(items, datetime(2026, 6, 6, tzinfo=timezone.utc))
    # Only the 06-07 tweet survives; the 06-05 one is dropped.
    assert [i.external_id for i in kept] == ["1800000000000000002"]
    assert filter_since(items, None) == items


def test_filter_since_naive_cursor_does_not_crash():
    """Aware tweet dates vs a NAIVE (SQLite-roundtripped) cursor must not raise —
    same regression as the RSS adapter."""
    items = parse_tweets(SAMPLE_TIMELINE, "foo")
    kept = filter_since(items, datetime(2026, 6, 6))  # naive
    assert [i.external_id for i in kept] == ["1800000000000000002"]


# --- adapter fetch path -----------------------------------------------------


async def test_x_adapter_no_token_returns_empty():
    """With no Bearer token configured the adapter no-ops (hermetic default)."""
    adapter = XAdapter()
    assert await adapter.fetch_new(FakeSource(handle="foo", user_id="123"), None) == []


async def test_x_adapter_no_handle_returns_empty(monkeypatch):
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    adapter = XAdapter()
    assert await adapter.fetch_new(FakeSource(user_id="123"), None) == []


async def test_x_adapter_fetch_with_cached_id(monkeypatch):
    """Happy path: cached user_id → one timeline call → parsed + since-filtered."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        assert request.headers["Authorization"] == "Bearer test-token"
        return httpx.Response(200, json=SAMPLE_TIMELINE)

    _inject_transport(monkeypatch, handler)
    adapter = XAdapter()
    src = FakeSource(handle="foo", user_id="44196397")
    items = await adapter.fetch_new(src, datetime(2026, 6, 6, tzinfo=timezone.utc))

    assert seen["path"] == "/2/users/44196397/tweets"
    assert seen["params"]["exclude"] == "retweets"  # default: keep replies + quotes
    assert "start_time" in seen["params"]  # window bound was sent
    # since-filter drops the 06-05 tweet.
    assert [i.external_id for i in items] == ["1800000000000000002"]


async def test_x_adapter_resolves_handle_when_uncached(monkeypatch):
    """No cached id → adapter resolves via /users/by/username, then reads timeline."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if "/users/by/username/" in request.url.path:
            return httpx.Response(200, json=SAMPLE_USER_LOOKUP)
        return httpx.Response(200, json=SAMPLE_TIMELINE)

    _inject_transport(monkeypatch, handler)
    items = await XAdapter().fetch_new(FakeSource(handle="foo"), None)
    assert "/2/users/by/username/foo" in calls
    assert "/2/users/44196397/tweets" in calls  # used the resolved id
    assert len(items) == 2  # since=None → no filtering


async def test_x_adapter_degrades_on_http_error(monkeypatch):
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"title": "Too Many Requests"})

    _inject_transport(monkeypatch, handler)
    items = await XAdapter().fetch_new(FakeSource(handle="foo", user_id="123"), None)
    assert items == []  # never raises


async def test_x_adapter_custom_exclude(monkeypatch):
    """An empty config['exclude'] keeps replies (omits the exclude param)."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json={"data": [], "meta": {}})

    _inject_transport(monkeypatch, handler)
    await XAdapter().fetch_new(FakeSource(handle="foo", user_id="1", exclude=""), None)
    assert "exclude" not in seen["params"]


async def test_x_adapter_paginates_then_stops(monkeypatch):
    """Follows meta.next_token across pages and terminates when it's gone."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    monkeypatch.setattr(config, "X_MAX_TWEETS_PER_ACCOUNT", 200, raising=False)  # > one page
    tokens_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        tok = dict(request.url.params).get("pagination_token")
        tokens_seen.append(tok)
        if tok is None:
            return httpx.Response(200, json={
                "data": [{"id": "1", "text": "a", "created_at": "2026-06-07T10:00:00Z"},
                         {"id": "2", "text": "b", "created_at": "2026-06-07T09:00:00Z"}],
                "meta": {"next_token": "PAGE2"}})
        return httpx.Response(200, json={
            "data": [{"id": "3", "text": "c", "created_at": "2026-06-07T08:00:00Z"}],
            "meta": {}})  # no next_token → stop

    _inject_transport(monkeypatch, handler)
    items = await XAdapter().fetch_new(FakeSource(handle="foo", user_id="1"), None)
    assert [i.external_id for i in items] == ["1", "2", "3"]
    assert tokens_seen == [None, "PAGE2"]  # page 1, then followed the cursor, then stopped


async def test_x_adapter_resolve_fails_no_timeline_call(monkeypatch):
    """An unresolvable handle returns [] without ever hitting the timeline endpoint."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if "/users/by/username/" in request.url.path:
            return httpx.Response(404, json={"errors": [{"detail": "Not Found"}]})
        return httpx.Response(200, json=SAMPLE_TIMELINE)  # must not be reached

    _inject_transport(monkeypatch, handler)
    items = await XAdapter().fetch_new(FakeSource(handle="ghost"), None)  # no cached user_id
    assert items == []
    assert all("/tweets" not in p for p in paths)


# --- transient-failure retry -------------------------------------------------


async def test_x_adapter_retries_429_then_succeeds(monkeypatch):
    """A burst 429 must not zero the account for the day — one retry covers it."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    monkeypatch.setattr("ai_news.sources.x._RETRY_WAIT", 0)
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.path)
        if len(attempts) == 1:
            return httpx.Response(429, json={"title": "Too Many Requests"})
        return httpx.Response(200, json=SAMPLE_TIMELINE)

    _inject_transport(monkeypatch, handler)
    items = await XAdapter().fetch_new(FakeSource(handle="foo", user_id="123"), None)
    assert len(attempts) == 2  # 429 → retried once → success
    assert len(items) == 2


async def test_x_adapter_definitive_4xx_does_not_retry(monkeypatch):
    """A 401 (bad token) is definitive — retrying won't help, so exactly one call."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "bad-token", raising=False)
    monkeypatch.setattr("ai_news.sources.x._RETRY_WAIT", 0)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(401, json={"title": "Unauthorized"})

    _inject_transport(monkeypatch, handler)
    items = await XAdapter().fetch_new(FakeSource(handle="foo", user_id="123"), None)
    assert items == []  # still degrades, never raises
    assert len(calls) == 1


# --- status URL parsing (tips enrichment) -------------------------------------


def test_parse_status_url_variants():
    assert parse_status_url("https://x.com/karpathy/status/123") == ("karpathy", "123")
    assert parse_status_url("https://twitter.com/AnthropicAI/status/9?s=20") == (
        "AnthropicAI", "9",
    )
    assert parse_status_url("https://mobile.x.com/foo/statuses/55") == ("foo", "55")
    # Share links carry a route word, not a handle.
    assert parse_status_url("https://x.com/i/web/status/777") == (None, "777")
    assert parse_status_url("https://x.com/i/status/778") == (None, "778")
    # Non-status URLs → None.
    assert parse_status_url("https://x.com/karpathy") is None
    assert parse_status_url("https://example.com/status/123") is None
    assert parse_status_url("") is None


# --- single-status lookup (tips enrichment) -----------------------------------

SAMPLE_STATUS_LOOKUP = {
    "data": [
        {
            "id": "123",
            "text": "We are releasing a new interpretability paper.",
            "created_at": "2026-07-06T10:00:00.000Z",
            "author_id": "42",
            "conversation_id": "123",
            "public_metrics": {"like_count": 900, "retweet_count": 210, "reply_count": 55},
        }
    ],
    "includes": {"users": [{"id": "42", "username": "researcher", "name": "Res Earcher"}]},
}

SAMPLE_THREAD = {
    "data": [
        {"id": "125", "text": "Third: the weights are open.", "created_at": "2026-07-06T10:02:00Z"},
        {"id": "124", "text": "Second: here is the method &amp; data.", "created_at": "2026-07-06T10:01:00Z"},
        {"id": "123", "text": "the root itself — excluded", "created_at": "2026-07-06T10:00:00Z"},
    ]
}


async def test_fetch_status_contexts_no_token_returns_empty():
    assert await fetch_status_contexts(["https://x.com/a/status/1"]) == {}


async def test_fetch_status_contexts_happy_path_with_thread(monkeypatch):
    """Root tweet + author self-thread resolve; both URL aliases map to the block."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/2/tweets":
            seen["lookup_params"] = dict(request.url.params)
            return httpx.Response(200, json=SAMPLE_STATUS_LOOKUP)
        if request.url.path == "/2/tweets/search/recent":
            seen["thread_query"] = dict(request.url.params)["query"]
            return httpx.Response(200, json=SAMPLE_THREAD)
        raise AssertionError(f"unexpected path {request.url.path}")

    _inject_transport(monkeypatch, handler)
    urls = [
        "https://x.com/researcher/status/123",
        "https://twitter.com/researcher/status/123",  # same tweet, other host
        "https://example.com/not-a-tweet",  # ignored
    ]
    out = await fetch_status_contexts(urls)

    assert seen["lookup_params"]["ids"] == "123"
    assert "expansions" in seen["lookup_params"]
    assert seen["thread_query"] == "conversation_id:123 from:researcher"
    # Both aliases resolved to the same block; the non-status URL is absent.
    assert set(out) == set(urls[:2])
    block = out["https://x.com/researcher/status/123"]
    assert "@researcher (Res Earcher)" in block
    assert "new interpretability paper" in block
    assert "900 likes" in block
    # Thread is ordered oldest-first and excludes the root tweet.
    # Thread text is entity-decoded like the root (2026-09-22).
    assert block.index("Second: here is the method & data.") < block.index("Third: the weights are open.")
    assert "&amp;" not in block
    assert "the root itself" not in block


async def test_a_looked_up_post_is_storable(monkeypatch):
    """Its words are stored straight from the lookup, never through RawItem."""
    import json

    from ai_news.sources.x import fetch_statuses

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    answers = {
        "/2/tweets": {
            "data": [{"id": "123", "author_id": "7", "conversation_id": "123", "text": "A\0 post\ud800."}],
            "includes": {"users": [{"id": "7", "username": "researcher", "name": "Ann\0 Example"}]},
        },
        "/2/tweets/search/recent": {"data": [{"id": "124", "text": "And\0 more."}]},
    }
    _inject_transport(
        monkeypatch, lambda r: httpx.Response(200, content=json.dumps(answers[r.url.path])))
    url = "https://x.com/researcher/status/123"
    ctx = (await fetch_statuses([url]))[url]
    assert ctx.own_text() == "A post.\n\nAnd more."
    assert ctx.name == "Ann Example"


async def test_fetch_status_contexts_thread_403_degrades_to_root_only(monkeypatch):
    """A tier without tweets/search/recent still resolves root tweets, and the
    403 disables further thread attempts instead of repeating per tweet."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    monkeypatch.setattr("ai_news.sources.x._RETRY_WAIT", 0)
    search_calls = []

    two_tweets = {
        "data": [
            {"id": "1", "text": "first tweet", "author_id": "42", "conversation_id": "1"},
            {"id": "2", "text": "second tweet", "author_id": "42", "conversation_id": "2"},
        ],
        "includes": {"users": [{"id": "42", "username": "researcher", "name": ""}]},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/2/tweets":
            return httpx.Response(200, json=two_tweets)
        search_calls.append(request.url.path)
        return httpx.Response(403, json={"title": "Forbidden"})

    _inject_transport(monkeypatch, handler)
    out = await fetch_status_contexts(
        ["https://x.com/researcher/status/1", "https://x.com/researcher/status/2"]
    )
    assert len(out) == 2
    assert "first tweet" in out["https://x.com/researcher/status/1"]
    assert len(search_calls) == 1  # 403 is definitive: no retry, no second attempt


async def test_fetch_status_contexts_api_error_returns_empty(monkeypatch):
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    monkeypatch.setattr("ai_news.sources.x._RETRY_WAIT", 0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"title": "oops"})

    _inject_transport(monkeypatch, handler)
    assert await fetch_status_contexts(["https://x.com/a/status/1"]) == {}


async def test_fetch_status_contexts_caps_distinct_tweets(monkeypatch):
    """max_tweets bounds the paid lookup batch (billing is per post returned)."""
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["ids"] = dict(request.url.params)["ids"]
        return httpx.Response(200, json={"data": [], "includes": {}})

    _inject_transport(monkeypatch, handler)
    urls = [f"https://x.com/u/status/{i}" for i in range(30)]
    await fetch_status_contexts(urls, max_tweets=10)
    assert len(seen["ids"].split(",")) == 10


# --- batch resolution -------------------------------------------------------


async def test_resolve_user_ids_batch(monkeypatch):
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json=SAMPLE_BATCH_LOOKUP)

    _inject_transport(monkeypatch, handler)
    out = await resolve_user_ids(["ESYudkowsky", "karpathy"])
    # Keys are lowercased for case-insensitive matching in the setup script.
    assert out == {"esyudkowsky": "111", "karpathy": "222"}
    assert seen["params"]["usernames"] == "ESYudkowsky,karpathy"


async def test_resolve_user_ids_no_token_returns_empty(monkeypatch):
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", None, raising=False)
    assert await resolve_user_ids(["foo"]) == {}


# --- seeding ----------------------------------------------------------------


async def test_ensure_x_sources_seeded(session):
    inserted = await ensure_x_sources_seeded(session)
    await session.commit()
    assert inserted == len(X_ORG_ACCOUNTS) + len(X_ACCOUNTS) + len(X_ACCOUNTS_DISABLED)

    # Idempotent: a second pass inserts nothing.
    assert await ensure_x_sources_seeded(session) == 0

    from sqlalchemy import select

    sources = (
        await session.execute(select(Source).where(Source.type == str(SourceType.X)))
    ).scalars().all()
    by_key = {s.key: s for s in sources}

    yud = by_key["x_esyudkowsky"]
    assert yud.enabled is True
    assert yud.config["handle"] == "ESYudkowsky"
    assert yud.url == "https://x.com/ESYudkowsky"

    # Pliny is seeded disabled (adversarial source).
    assert by_key["x_elder_plinius"].enabled is False

    # Official company accounts are seeded too (enabled), e.g. Anthropic.
    org = by_key["x_anthropicai"]
    assert org.enabled is True and org.config["handle"] == "AnthropicAI"

    # Removed accounts are never re-seeded.
    assert "x_sama" not in by_key
    assert "x_elonmusk" not in by_key


async def test_per_account_options_are_seeded_into_the_row_config(session):
    """An account that mostly replies is read as originals and quotes only:
    the default keeps replies, billing is per post, and the per-account cap
    would drop its oldest posts every morning. The option rides the row's
    config, where the adapter already reads it, and every handle it names is
    a seeded account (a typo would otherwise do nothing, silently)."""
    from sqlalchemy import select

    from ai_news.sources.x_seed import X_ACCOUNT_CONFIG

    seeded = {h for h, _ in X_ACCOUNTS + X_ORG_ACCOUNTS + X_ACCOUNTS_DISABLED}
    assert set(X_ACCOUNT_CONFIG) <= seeded
    assert all(set(opts) <= {"exclude"} for opts in X_ACCOUNT_CONFIG.values())

    await ensure_x_sources_seeded(session)
    await session.commit()
    by_key = {
        s.key: s for s in (
            await session.execute(select(Source).where(Source.type == str(SourceType.X)))
        ).scalars().all()
    }
    janus = by_key["x_repligate"]
    assert janus.enabled is True
    assert janus.config == {"handle": "repligate", "exclude": "replies,retweets"}
    # An account with no entry is seeded as before: the handle alone.
    assert by_key["x_sauers_"].config == {"handle": "Sauers_"}


async def test_per_account_options_reach_a_row_already_in_the_database(session):
    """The deploy's sync applies ``X_ACCOUNT_CONFIG`` to an existing row too,
    keeping its cached user_id: a row seeded before the option existed would
    otherwise go on reading replies until someone edited production by hand
    (@AndrewCurran_, 2026-12-05)."""
    from sqlalchemy import select

    src = Source(key="x_andrewcurran_", name="Andrew Curran (X)",
                 type=str(SourceType.X), url="https://x.com/AndrewCurran_",
                 enabled=True, config={"handle": "AndrewCurran_", "user_id": "42"})
    session.add(src)
    await session.flush()
    session.add(SourceCursor(source_id=src.id))
    await session.commit()

    await ensure_x_sources_seeded(session)
    await session.commit()
    session.expire_all()
    row = (await session.execute(
        select(Source).where(Source.key == "x_andrewcurran_"))).scalar_one()
    assert row.config == {"handle": "AndrewCurran_", "user_id": "42",
                          "exclude": "replies,retweets"}
    # The existing row was updated, not duplicated.
    assert await ensure_x_sources_seeded(session) == 0


async def test_curran_is_read_without_replies_and_keeps_his_quote_tweets(monkeypatch):
    """The 2026-12-05 cut: stop paying for @AndrewCurran_'s replies, keep his
    originals AND his quote tweets (the posts the digest carded most). X's
    ``exclude`` takes only replies and retweets; a quote is an original post
    with a quoted one attached, so the request below must keep every quote
    the API returns."""
    from ai_news.sources.x_seed import X_ACCOUNT_CONFIG

    assert X_ACCOUNT_CONFIG["AndrewCurran_"] == {"exclude": "replies,retweets"}
    assert "quote" not in X_ACCOUNT_CONFIG["AndrewCurran_"]["exclude"]

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["params"] = dict(request.url.params)
        # What X returns under exclude=replies,retweets: originals and quotes.
        return httpx.Response(200, json={"data": [
            TYPED_TIMELINE["data"][0], TYPED_TIMELINE["data"][2]]})

    _inject_transport(monkeypatch, handler)
    src = FakeSource(handle="AndrewCurran_", user_id="42",
                     **X_ACCOUNT_CONFIG["AndrewCurran_"])
    items = await XAdapter().fetch_new(src, None)
    assert seen["params"]["exclude"] == "replies,retweets"
    assert [i.kind for i in items] == ["original", "quote"]


def test_retired_x_keys_disjoint_from_seed_lists():
    """A retired key must never reappear in the seed lists: the force-disable
    pass reads the pre-insert snapshot, so a re-added key would seed enabled on
    fresh DBs but stay disabled on provisioned ones — divergent behaviour."""
    seeded = {
        _source_key(h)
        for h, _ in X_ACCOUNTS + X_ORG_ACCOUNTS + X_ACCOUNTS_DISABLED
    }
    assert not (X_RETIRED_SOURCE_KEYS & seeded)


def test_sam_mccandlish_is_a_followed_account():
    assert ("Sam_McCandlish", "Sam McCandlish") in X_ACCOUNTS
    assert "x_sam_mccandlish" not in X_RETIRED_SOURCE_KEYS


def test_laneless_is_followed_as_originals_and_quotes_only():
    """Added by the 2026-12-18 retro at the third-post bar. The post the
    maintainer asked for "in full" on 12-16 was a quote post, so quotes stay
    in the read; replies are left out because their volume was not measured
    and billing is per post returned."""
    from ai_news.sources.x_seed import X_ACCOUNT_CONFIG

    assert ("Laneless_", "Jai") in X_ACCOUNTS
    assert "x_laneless_" not in X_RETIRED_SOURCE_KEYS
    assert X_ACCOUNT_CONFIG["Laneless_"] == {"exclude": "replies,retweets"}


async def test_retired_x_sources_are_force_disabled(session):
    """A previously-seeded handle that's since been removed gets disabled."""
    lingering = Source(
        key="x_sama",
        name="Sam Altman (X)",
        type=str(SourceType.X),
        url="https://x.com/sama",
        enabled=True,
        config={"handle": "sama"},
    )
    session.add(lingering)
    await session.flush()
    session.add(SourceCursor(source_id=lingering.id))
    await session.commit()

    await ensure_x_sources_seeded(session)
    await session.commit()

    from sqlalchemy import select

    row = (
        await session.execute(select(Source).where(Source.key == "x_sama"))
    ).scalar_one()
    assert row.enabled is False


# --- cost tracking (per account, per type) ----------------------------------

TYPED_TIMELINE = {
    "data": [
        {"id": "10", "text": "an original post", "created_at": "2026-06-07T10:00:00Z"},
        {"id": "11", "text": "a reply", "created_at": "2026-06-07T10:01:00Z",
         "referenced_tweets": [{"type": "replied_to", "id": "999"}]},
        {"id": "12", "text": "a quote tweet", "created_at": "2026-06-07T10:02:00Z",
         "referenced_tweets": [{"type": "quoted", "id": "888"}]},
        {"id": "13", "text": "a repost", "created_at": "2026-06-07T10:03:00Z",
         "referenced_tweets": [{"type": "retweeted", "id": "777"}]},
    ]
}


def test_classify_kind():
    assert classify_kind({}) == "original"
    assert classify_kind({"referenced_tweets": [{"type": "replied_to"}]}) == "reply"
    assert classify_kind({"referenced_tweets": [{"type": "quoted"}]}) == "quote"
    assert classify_kind({"referenced_tweets": [{"type": "retweeted"}]}) == "retweet"
    # A reply that also quotes is counted as a reply (its primary nature).
    assert classify_kind(
        {"referenced_tweets": [{"type": "replied_to"}, {"type": "quoted"}]}
    ) == "reply"


def test_parse_tweets_sets_kind():
    assert [i.kind for i in parse_tweets(TYPED_TIMELINE, "foo")] == [
        "original", "reply", "quote", "retweet",
    ]


async def test_record_and_cost_report(session):
    """ingest's stat recorder tallies per-kind counts; the report prices them."""
    from ai_news.sources.base import RawItem

    x_src = Source(key="x_foo", name="Foo (X)", type=str(SourceType.X),
                   url="https://x.com/foo", config={"handle": "foo"})
    rss_src = Source(key="blog", name="Blog", type=str(SourceType.RSS),
                     url="https://e.com/feed")
    session.add_all([x_src, rss_src])
    await session.flush()

    items = parse_tweets(TYPED_TIMELINE, "foo")
    # The rss source is ignored by the recorder (X-only).
    fetched = [(x_src, items), (rss_src, [RawItem(url="https://e.com/a", title="t")])]

    n = await record_x_ingest_stats(session, fetched)
    await session.commit()
    assert n == 4  # one row per kind, X source only

    (r,) = await cost_report(session, days=30)
    assert r["handle"] == "foo"
    assert r["total"] == 4
    assert r["by_kind"] == {"original": 1, "reply": 1, "quote": 1, "retweet": 1}
    assert r["est_cost_usd"] == round(4 * config.X_COST_PER_POST_USD, 4)

    # Same-day re-run with no new posts leaves the day's counts untouched
    # (accumulate, not overwrite — a near-empty re-fetch mustn't clobber).
    assert await record_x_ingest_stats(session, [(x_src, [])]) == 0
    await session.commit()
    assert (await cost_report(session, days=30))[0]["total"] == 4

    # A re-run that does find a new post adds to the day's count.
    one_more = parse_tweets({"data": [
        {"id": "20", "text": "another original", "created_at": "2026-06-07T12:00:00Z"}
    ]}, "foo")
    await record_x_ingest_stats(session, [(x_src, one_more)])
    await session.commit()
    (r2,) = await cost_report(session, days=30)
    assert r2["total"] == 5
    assert r2["by_kind"]["original"] == 2


async def test_cost_report_extrapolates_per_handle_days(session):
    """est_monthly_usd divides by each HANDLE's own observed days, not the
    global distinct-run_date count — a 1-day-old account beside a long-tracked
    one would otherwise be understated by the older account's history."""
    from datetime import date, timedelta as td

    from ai_news.sources.base import RawItem

    old = Source(key="x_old", name="Old (X)", type=str(SourceType.X),
                 url="https://x.com/old", config={"handle": "old"})
    new = Source(key="x_new", name="New (X)", type=str(SourceType.X),
                 url="https://x.com/new", config={"handle": "new"})
    session.add_all([old, new])
    await session.flush()

    def _posts(handle, n):
        return [RawItem(url=f"https://x.com/{handle}/status/{i}", title="t",
                        kind="original") for i in range(n)]

    # cost_report windows on the real clock (editorial_today() - days), so the
    # stats must be dated relative to it — a pinned date ages out of the window.
    today = config.editorial_today()
    # "old" has 2 days of history (1 post each); "new" only today (2 posts).
    await record_x_ingest_stats(session, [(old, _posts("old", 1))],
                                run_date=today - td(days=1))
    await record_x_ingest_stats(session, [(old, _posts("old", 1)),
                                          (new, _posts("new", 2))], run_date=today)
    await session.commit()

    rep = {r["handle"]: r for r in await cost_report(session, days=30)}
    c = config.X_COST_PER_POST_USD
    assert rep["old"]["est_monthly_usd"] == round(2 / 2 * 30 * c, 2)  # 2 posts / 2 days
    assert rep["new"]["est_monthly_usd"] == round(2 / 1 * 30 * c, 2)  # 2 posts / 1 day


def test_status_context_own_text_excludes_metadata():
    """own_text() is the author's verbatim words only (root + self-thread) —
    what an Item summary / Quick-Take quote may carry; render() is the tips
    prompt block with the header + engagement metadata."""
    ctx = StatusContext(
        handle="a_handle", name="A Name", created_at="2026-07-16T00:00:00Z",
        text="root post", thread_texts=["follow-up"], metrics={"like_count": 5},
    )
    assert ctx.own_text() == "root post\n\nfollow-up"
    assert ctx.author == "@a_handle"
    block = ctx.render()
    assert block.startswith("Post by @a_handle (A Name) at 2026-07-16")
    assert "[engagement: 5 likes" in block
    assert "Thread continuation by @a_handle" in block


async def test_fetch_statuses_expands_the_posts_own_links(monkeypatch):
    """Retro 2026-09-25: two tipped research threads ran as cards with their
    papers un-run — the post text only ever shows X's t.co wrapper, so neither
    the tips step nor the editors could see what the thread pointed at. The
    lookup asks for ``entities`` and the context carries each wrapper's real
    destination (root, then self-thread; X's own photo/quote links dropped;
    trackers stripped), in render() but never in own_text() — a card quotes
    the post as written."""
    from ai_news.sources.x import fetch_statuses

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    seen = {}
    lookup = {
        "data": [{
            "id": "123", "text": "New paper on RSI disclosures https://t.co/aaa https://t.co/pic",
            "author_id": "42", "conversation_id": "123",
            "entities": {"urls": [
                {"url": "https://t.co/aaa",
                 "expanded_url": "https://arxiv.org/abs/2609.12345?utm_source=twitter"},
                {"url": "https://t.co/pic",
                 "expanded_url": "https://x.com/researcher/status/123/photo/1"},
            ]},
        }],
        "includes": {"users": [{"id": "42", "username": "researcher", "name": "R"}]},
    }
    thread = {"data": [{
        "id": "124", "text": "Blog version: https://t.co/bbb",
        "created_at": "2026-09-24T10:01:00Z",
        "entities": {"urls": [
            {"url": "https://t.co/bbb", "expanded_url": "https://lab.example/blog/rsi",
             "unwound_url": "https://lab.example/blog/rsi-disclosures"},
            {"url": "https://t.co/aaa", "expanded_url": "https://arxiv.org/abs/2609.12345"},
        ]},
    }]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/2/tweets":
            seen["fields"] = dict(request.url.params)["tweet.fields"]
            return httpx.Response(200, json=lookup)
        seen["thread_fields"] = dict(request.url.params)["tweet.fields"]
        return httpx.Response(200, json=thread)

    _inject_transport(monkeypatch, handler)
    url = "https://x.com/researcher/status/123"
    ctx = (await fetch_statuses([url]))[url]

    assert "entities" in seen["fields"].split(",")
    assert "entities" in seen["thread_fields"].split(",")
    assert ctx.links == [
        "https://arxiv.org/abs/2609.12345",
        "https://lab.example/blog/rsi-disclosures",
    ]
    block = ctx.render()
    assert "Links in the post" in block
    assert "- https://arxiv.org/abs/2609.12345" in block
    assert "arxiv.org" not in ctx.own_text()  # the card quotes the post as written


def test_status_context_without_links_renders_no_links_line():
    ctx = StatusContext(handle="a", name=None, created_at=None, text="just a take",
                        thread_texts=[], metrics={})
    assert ctx.links == []
    assert "Links in the post" not in ctx.render()


def test_status_context_renders_links_before_a_long_thread():
    """#717 review: the tips prompt fences each block at 4000 chars, so the
    expanded links ride ahead of the self-thread — a 20-post thread must not
    cut them off the end and leave the extractor only t.co again."""
    ctx = StatusContext(handle="a", name=None, created_at=None, text="root",
                        thread_texts=["x" * 270] * 20, metrics={},
                        links=["https://arxiv.org/abs/2609.00001"])
    block = ctx.render()
    assert len(block) > 4000
    assert block.index("https://arxiv.org/abs/2609.00001") < 4000
    assert block.index("Links in the post") < block.index("Thread continuation")


async def test_fetch_statuses_counts_every_thread_post_x_returned(monkeypatch, caplog):
    """#717 review: X bills per post RETURNED. The self-thread search reads up
    to 100 to keep the thread's oldest 20, so the cost log counts what came
    back, not what was kept."""
    import logging

    from ai_news.sources.x import fetch_statuses

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    thread = {"data": [
        {"id": str(200 + i), "text": f"reply {i}",
         "created_at": f"2026-09-24T10:{i:02d}:00Z"}
        for i in range(30)
    ]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/2/tweets":
            return httpx.Response(200, json=SAMPLE_STATUS_LOOKUP)
        return httpx.Response(200, json=thread)

    _inject_transport(monkeypatch, handler)
    url = "https://x.com/researcher/status/123"
    with caplog.at_level(logging.INFO):
        ctx = (await fetch_statuses([url]))[url]
    assert len(ctx.thread_texts) == 20
    assert ctx.thread_texts[0] == "reply 0"  # the oldest are the ones kept
    assert "31 post(s) read" in caplog.text  # root + all 30 returned


def test_post_links_read_a_long_posts_note_tweet_entities():
    """#707 review: a long post's full-body entities sit under
    ``note_tweet.entities`` — the top-level ``entities`` cover only the
    280-char teaser, whose one link is X's own self-link. A paper linked near
    the end of a long research announcement must still be seen."""
    from ai_news.sources.x import _post_links

    tw = {
        "id": "555",
        "text": "We're releasing a big study on … https://t.co/self",
        "entities": {"urls": [
            {"url": "https://t.co/self",
             "expanded_url": "https://twitter.com/i/web/status/555"},
        ]},
        "note_tweet": {
            "text": "We're releasing a big study on agents. Long body… "
                    "Paper: https://t.co/pap Code: https://t.co/gh",
            "entities": {"urls": [
                {"url": "https://t.co/pap", "expanded_url": "https://arxiv.org/abs/2609.55555"},
                {"url": "https://t.co/gh", "expanded_url": "https://github.com/lab/agents"},
            ]},
        },
    }
    assert _post_links([tw]) == [
        "https://arxiv.org/abs/2609.55555",
        "https://github.com/lab/agents",
    ]


# --- X-native content behind a post (retro 2026-10-02) ------------------------


_QUOTE_LOOKUP = {
    "data": [{
        "id": "500", "text": "This is the big one. https://t.co/q",
        "author_id": "42", "conversation_id": "500",
        "referenced_tweets": [{"type": "quoted", "id": "400"}],
    }],
    "includes": {
        "users": [
            {"id": "42", "username": "commentator", "name": "C"},
            {"id": "7", "username": "somelab", "name": "Some Lab"},
        ],
        "tweets": [{
            "id": "400", "author_id": "7",
            "text": "Introducing Model Z: state of the art on &lt;everything&gt;",
        }],
    },
}


async def test_fetch_statuses_carries_the_quoted_post(monkeypatch):
    """Retro 2026-10-02: the editor met "X pages can't be fetched" behind a
    linked post (09-29, 10-02). The lookup expands ``referenced_tweets.id``
    and the context carries the QUOTED post — its author, canonical URL and
    decoded text — rendered under the post, never in own_text() (a card
    quotes the post's own words; someone else's are not its author's)."""
    from ai_news.sources.x import fetch_statuses

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/2/tweets":
            seen.update(dict(request.url.params))
            return httpx.Response(200, json=_QUOTE_LOOKUP)
        return httpx.Response(200, json={"data": []})

    _inject_transport(monkeypatch, handler)
    url = "https://x.com/commentator/status/500"
    ctx = (await fetch_statuses([url]))[url]

    assert "referenced_tweets.id" in seen["expansions"].split(",")
    assert "referenced_tweets.id.author_id" in seen["expansions"].split(",")
    assert "article" in seen["tweet.fields"].split(",")
    q = ctx.quoted
    assert q is not None
    assert q.author == "@somelab"
    assert q.url == "https://x.com/somelab/status/400"
    assert q.text == "Introducing Model Z: state of the art on <everything>"
    block = ctx.render()
    assert "Quoting @somelab (https://x.com/somelab/status/400):" in block
    assert "Introducing Model Z" in block
    assert "Model Z" not in ctx.own_text()


async def test_fetch_statuses_falls_back_when_the_api_refuses_the_new_parts(
    monkeypatch, caplog,
):
    """The Article field and the expansion are unverified against the live API
    (its OpenAPI spec now says ``post.fields`` / ``referenced_posts``), and a
    bad value 400s the whole lookup. A 400 retries ONCE as the pre-2026-10-03
    request — the post still resolves, and no reviewer-visible anomaly fires
    for a lookup that lost nothing it had before."""
    import logging

    from ai_news.anomalies import drain_anomalies
    from ai_news.sources.x import fetch_statuses

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    drain_anomalies()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/2/tweets":
            params = dict(request.url.params)
            calls.append(params)
            if "article" in params["tweet.fields"].split(","):
                return httpx.Response(400, json={"title": "Invalid Request",
                                                 "detail": "bad tweet.fields"})
            return httpx.Response(200, json=SAMPLE_STATUS_LOOKUP)
        return httpx.Response(200, json={"data": []})

    _inject_transport(monkeypatch, handler)
    url = "https://x.com/researcher/status/123"
    with caplog.at_level(logging.WARNING):
        out = await fetch_statuses([url])
    assert "new interpretability paper" in out[url].text
    assert len(calls) == 2
    assert calls[1]["expansions"] == "author_id"
    assert "article" not in calls[1]["tweet.fields"].split(",")
    assert "bad tweet.fields" in caplog.text  # X's own words, in the journal
    assert drain_anomalies() == []


async def test_fetch_statuses_notes_a_non_400_failure(monkeypatch):
    """Only a 400 is the fallback's business — a credit outage (402) is noted
    for the reviewer exactly as before, and nothing is retried as base."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.sources.x import fetch_statuses

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    drain_anomalies()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(402, json={"title": "Payment Required"})

    _inject_transport(monkeypatch, handler)
    assert await fetch_statuses(["https://x.com/a/status/1"]) == {}
    assert calls == ["/2/tweets"]
    notes = drain_anomalies()
    assert [n["stage"] for n in notes] == ["x-api"]
    assert "HTTP 402" in notes[0]["message"]


def test_an_x_article_is_the_posts_own_text():
    """An X Article's post is just a t.co link; the essay is the author's own
    words, so own_text() (what an Item summary and a card carry) is the
    Article — title then body — and the headline is its title. A post with
    words of its own keeps them ahead of the Article."""
    from ai_news.sources.x import _status_context

    tw = {
        "id": "900", "text": "https://t.co/art",
        "article": {"title": "Why agents need audit logs",
                    "plain_text": "Agents act. Logs &amp; audits keep them honest.",
                    "preview_text": "Agents act."},
    }
    ctx = _status_context(tw, {"username": "joe"}, [])
    assert ctx.article_title == "Why agents need audit logs"
    assert ctx.own_text() == (
        "Why agents need audit logs\n\nAgents act. Logs & audits keep them honest."
    )
    assert ctx.headline == "Why agents need audit logs"
    block = ctx.render()
    assert "X Article (the long-form piece this post publishes):" in block
    assert "Title: Why agents need audit logs" in block

    worded = _status_context({**tw, "text": "My new essay https://t.co/art"}, None, [])
    assert worded.own_text().startswith("My new essay https://t.co/art\n\nWhy agents")
    # The preview teaser stands in when the body field is absent.
    teaser = _status_context(
        {"id": "901", "text": "https://t.co/x",
         "article": {"title": "T", "preview_text": "Opening lines…"}}, None, [],
    )
    assert teaser.article_text == "Opening lines…"


def test_an_unrecognised_article_shape_changes_nothing_and_is_logged(caplog):
    """The ``article`` object's shape is undocumented: one carrying neither a
    title nor a body leaves the post exactly as before, and the journal
    names the keys it did carry — the first live lookup answers the open
    question."""
    import logging

    from ai_news.sources.x import _status_context

    tw = {"id": "902", "text": "https://t.co/zz", "article": {"rich": {}, "blocks": []}}
    with caplog.at_level(logging.INFO):
        ctx = _status_context(tw, None, [])
    assert ctx.own_text() == "https://t.co/zz"
    assert ctx.article_title == ctx.article_text == ""
    assert "keys: blocks, rich" in caplog.text
    plain = _status_context({"id": "903", "text": "a take"}, None, [])
    assert plain.own_text() == "a take" and plain.headline == "a take"


def test_x_seed_comments_carry_no_tip_history():
    """An entry's comment says who the account is, never the history of how
    it was added (tip counts, forwarded posts, review dates, "carded" notes):
    that belongs in the editorial decision log, not the code. Comments only:
    handles and names are data."""
    import io
    import re
    import tokenize
    from pathlib import Path

    from ai_news.sources import x_seed

    count = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    history = re.compile(
        r"\btip(s|ped)?\b|\bforwarded\b|\bretro\b|\bcarded\b|\bcard ran\b"
        rf"|\b{count} (distinct )?posts?\b|\b(second|third|fourth) (tip|post)\b"
        r"|maintainer('s)? (ask|request|correction|call)|explicit .* ask",
        re.IGNORECASE,
    )
    source = Path(x_seed.__file__).read_text(encoding="utf-8")
    found = [
        f"x_seed.py:{tok.start[0]}: {tok.string.strip()}"
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
        if tok.type == tokenize.COMMENT and history.search(tok.string)
    ]
    assert not found, "\n".join(found)
