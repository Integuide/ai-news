"""LessWrong Quick Takes adapter (sources/lesswrong_shortform.py).

All offline: parsing is pure (a captured GraphQL payload in → RawItems out),
and the fetch tests monkeypatch ``_post_graphql``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ai_news import config
from ai_news.sources import get_adapter, has_adapter
from ai_news.sources import lesswrong_shortform as lw
from ai_news.sources.lesswrong_shortform import parse_shortform

pytestmark = pytest.mark.anyio


class _Source:
    key = "lesswrong_quicktakes"
    url = "https://www.lesswrong.com/quicktakes"
    config: dict | None = None


def _row(_id="c1", text="A substantive take about frontier AI evals.",
         karma=7, hours_ago=2.0, parent=None, author="Wei Dai", shortform=True):
    posted = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    return {
        "_id": _id,
        "pageUrl": f"https://www.lesswrong.com/posts/PP{_id}/x-s-shortform?commentId={_id}",
        "postedAt": posted.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "baseScore": karma,
        "parentCommentId": parent,
        "shortform": shortform,
        "user": {"displayName": author},
        "contents": {"plaintextMainText": text},
    }


def _payload(*rows):
    return {"data": {"comments": {"results": list(rows)}}}


def test_registered():
    assert has_adapter("lesswrong_shortform")
    assert get_adapter("lesswrong_shortform") is not None


def test_parse_top_level_takes_only():
    items = parse_shortform(_payload(
        _row("aaa"),
        _row("bbb", parent="aaa"),          # a reply — discussion, not a take
        _row("ccc", text=""),               # empty body
        # The recentShortform view leaks ordinary post comments (verified
        # live 2026-08-23, ~half the rows) — only API-marked shortform counts.
        _row("eee", shortform=False),
        {"_id": "ddd"},                     # missing everything
        "junk",                             # not even a dict
    ), source_key="lesswrong_quicktakes")
    assert [it.external_id for it in items] == ["lw-qt-aaa"]
    it = items[0]
    assert it.url.endswith("commentId=aaa")
    assert it.author == "Wei Dai"
    assert it.summary == "A substantive take about frontier AI evals."
    assert it.engagement == {"lw_karma": 7}
    assert it.source_key == "lesswrong_quicktakes"
    assert it.published_at is not None and it.published_at.tzinfo is not None


def test_parse_title_is_word_boundary_excerpt():
    long_text = ("Karma is first captured minutes to hours after a post appears, "
                 "but reception mostly arrives over the following days and weeks "
                 "so the number the scorer saw goes stale")
    (it,) = parse_shortform(_payload(_row(text=long_text)))
    assert it.title.endswith("…")
    assert len(it.title) <= lw._MAX_TITLE + 1  # limit + the ellipsis
    assert not it.title.removesuffix("…").endswith(" ")
    assert long_text.startswith(it.title.removesuffix("…"))
    # A short take is its own title, no ellipsis.
    (short,) = parse_shortform(_payload(_row(text="Short take.")))
    assert short.title == "Short take."


# The shape of the 2026-10-29 card (Jan Betley's take on safety classifiers):
# a heading, a paragraph, and a list whose sub-items number from 1 again —
# LW's plaintextMainText indents the top level by 1 and a sub-item by 4.
_NESTED_TAKE = (
    "Too strict safety classifiers might teach the models to evade them\n\n"
    "I'm worried that's not the only problem:\n\n"
    " 1. In some experiments, most of my messages contain instructions. E.g.\n"
    "    1. You might not be allowed to write this broken-judge-prompt\n"
    "    2. Whenever analyzing CoT, don't use words like 'reasoning'\n"
    " 2. Claude is on board with that.\n"
    "    1. This actually helps a lot!\n"
    " 3. If I'm doing that, then others probably also do."
)


def test_parse_keeps_the_takes_layout_and_its_end():
    """2026-10-29: the summary was flattened onto one line and cut at 1200
    chars, so a 1727-char take's card ran its nested list together and
    stopped at "3. If…". The summary is the take as LW lays it out, whole
    (the card's own cap and the editor's excerpt decide what ships)."""
    padded = _NESTED_TAKE.replace("problem:", "problem: " + "word " * 250)
    assert 1200 < len(padded) < config.QUICK_TAKE_QUOTE_MAX_CHARS
    (it,) = parse_shortform(_payload(_row(text=padded + "\n\n")))
    assert it.summary == padded
    # The title is still a one-line headline excerpt.
    assert "\n" not in it.title
    assert it.title.startswith("Too strict safety classifiers")


def test_parse_clamps_only_a_runaway_summary():
    (it,) = parse_shortform(_payload(_row(text="line one\n\n" + "word " * 3000)))
    assert it.summary.startswith("line one\n\nword word")
    assert len(it.summary) <= lw._MAX_SUMMARY + 1
    assert it.summary.endswith("word…")


def test_parse_garbage_returns_empty():
    assert parse_shortform({}) == []
    assert parse_shortform({"data": {"comments": None}}) == []
    assert parse_shortform(None) == []


async def test_fetch_filters_since_with_accrual_grace(monkeypatch):
    """A cursor from an hour ago still re-reads the whole 48h grace window
    (karma accrues after posting), and only genuinely stale takes drop."""
    async def fake_post(endpoint, query):
        return _payload(
            _row("new", hours_ago=0.5),
            _row("yesterday", hours_ago=30),   # pre-cursor but inside the grace
            _row("stale", hours_ago=60),       # beyond the grace window
        )

    monkeypatch.setattr(lw, "_post_graphql", fake_post)
    since = datetime.now(timezone.utc) - timedelta(hours=1)
    items = await get_adapter("lesswrong_shortform").fetch_new(_Source(), since)
    assert {it.external_id for it in items} == {"lw-qt-new", "lw-qt-yesterday"}


async def test_fetch_applies_karma_floor_and_config_override(monkeypatch):
    async def fake_post(endpoint, query):
        return _payload(_row("up", karma=5), _row("zero", karma=0),
                        _row("down", karma=-4))

    monkeypatch.setattr(lw, "_post_graphql", fake_post)
    monkeypatch.setattr(config, "LW_SHORTFORM_MIN_KARMA", 1, raising=False)
    src = _Source()
    items = await get_adapter("lesswrong_shortform").fetch_new(src, None)
    assert {it.external_id for it in items} == {"lw-qt-up"}
    # Per-seed override widens the net.
    src.config = {"min_karma": -10}
    items = await get_adapter("lesswrong_shortform").fetch_new(src, None)
    assert len(items) == 3


async def test_fetch_caps_to_highest_karma(monkeypatch):
    async def fake_post(endpoint, query):
        return _payload(*[_row(f"c{i}", karma=i) for i in range(1, 7)])

    monkeypatch.setattr(lw, "_post_graphql", fake_post)
    src = _Source()
    src.config = {"max_items": 2}
    items = await get_adapter("lesswrong_shortform").fetch_new(src, None)
    assert {it.external_id for it in items} == {"lw-qt-c6", "lw-qt-c5"}


async def test_fetch_degrades_to_empty_on_error(monkeypatch):
    async def boom(endpoint, query):
        raise RuntimeError("GraphQL down")

    monkeypatch.setattr(lw, "_post_graphql", boom)
    assert await get_adapter("lesswrong_shortform").fetch_new(_Source(), None) == []


def test_quick_take_is_verbatim_quotable():
    """The take's summary is the author's own adapter-captured text, so a
    Quick Take card may quote it without any repair fetch."""
    from ai_news.models import Item
    from ai_news.pipeline.itemops import is_verbatim_quotable

    (ri,) = parse_shortform(_payload(_row()))
    item = Item(url=ri.url, title=ri.title, summary=ri.summary,
                engagement=ri.engagement, categories={})
    assert is_verbatim_quotable(item, "lesswrong_shortform")


def test_seeded():
    from ai_news.sources.seed import SEED_SOURCES

    (spec,) = [s for s in SEED_SOURCES if s["key"] == "lesswrong_quicktakes"]
    assert str(spec["type"]) == "lesswrong_shortform"
    assert spec["url"] == "https://www.lesswrong.com/quicktakes"


async def test_fetch_caps_only_fresh_segment_grace_rides_uncapped(monkeypatch):
    """The cap must not let high-karma day-old re-reads (which URL-dedup drops
    anyway) starve today's low-karma fresh takes — the HN fresh/graced rule,
    which bites harder here because karma grows with age."""
    async def fake_post(endpoint, query):
        return _payload(
            # Grace zone: already-ingested yesterday, karma has grown.
            _row("old1", hours_ago=30, karma=40),
            _row("old2", hours_ago=28, karma=35),
            # Fresh takes since the cursor, young and low-karma.
            _row("f1", hours_ago=2, karma=3),
            _row("f2", hours_ago=3, karma=2),
            _row("f3", hours_ago=4, karma=1),
        )

    monkeypatch.setattr(lw, "_post_graphql", fake_post)
    src = _Source()
    src.config = {"max_items": 2}
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    items = await get_adapter("lesswrong_shortform").fetch_new(src, since)
    ids = {it.external_id for it in items}
    # Both grace-zone re-reads survive uncapped; the fresh segment is capped
    # to its 2 highest-karma takes.
    assert {"lw-qt-old1", "lw-qt-old2", "lw-qt-f1", "lw-qt-f2"} == ids


async def test_post_graphql_treats_errors_payload_as_failure(monkeypatch):
    """ForumMagnum answers a rejected query with HTTP 200 + an errors array —
    without this, a LW-side view/field rename degrades to a silent daily zero
    with nothing in OPERATIONAL NOTES."""
    import httpx

    from ai_news import anomalies

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"errors": [{"message": "Unknown view"}],
                                         "data": None})

    real_client = httpx.AsyncClient

    def fake_client(**kwargs):
        kwargs.pop("timeout", None)
        return real_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(lw.httpx, "AsyncClient", fake_client)
    monkeypatch.setattr(lw, "_RETRY_WAIT", 0.0)
    anomalies.drain_anomalies()  # clear the process-global ledger
    with pytest.raises(ValueError):
        await lw._post_graphql("https://www.lesswrong.com/graphql", "{q}")
    assert calls["n"] == 2  # transient-style: retried once, then terminal
    notes = anomalies.drain_anomalies()
    assert any("POST www.lesswrong.com failed: ValueError" in n["message"]
               for n in notes)
    # And a missing results list is the same failure, not a silent [].
    def handler2(request):
        return httpx.Response(200, json={"data": {"comments": None}})

    monkeypatch.setattr(lw.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler2)))
    with pytest.raises(ValueError):
        await lw._post_graphql("https://www.lesswrong.com/graphql", "{q}")


async def test_fetch_accepts_a_naive_cursor(monkeypatch):
    """The same run as the aware-cursor test, with the cursor naive (a SQLite
    round-trip) — the adapter must not crash on the compare and must read it
    as UTC."""
    async def fake_post(endpoint, query):
        return _payload(
            _row("new", hours_ago=0.5),
            _row("yesterday", hours_ago=30),
            _row("stale", hours_ago=60),
        )

    monkeypatch.setattr(lw, "_post_graphql", fake_post)
    naive = (datetime.now(timezone.utc) - timedelta(hours=1)).replace(tzinfo=None)
    items = await get_adapter("lesswrong_shortform").fetch_new(_Source(), naive)
    assert {it.external_id for it in items} == {"lw-qt-new", "lw-qt-yesterday"}
