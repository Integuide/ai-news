"""The Quick-Take verbatim-quote guarantee.

A card renders ``Item.summary`` inside quote marks, but only the X adapter
(and the reply-link materializer) store a post's actual text there — the
scout / roundup / tips paths write model prose *about* the post. On
2026-08-02 a scout-described tweet shipped as a "quote" that the author never
wrote. ``itemops.ensure_verbatim_quotes`` fetches the real post text for
unverified X-status items and stamps them; ``_attach_quick_takes`` refuses to
quote an unstamped X pick.
"""

from __future__ import annotations

import signal
from datetime import date, datetime, timezone

import pytest
from sqlalchemy import select

from ai_news.llm.provider import AssembledItem, AssembleResult, StubProvider
from ai_news.models import Item, ItemStatus, Source, SourceCursor
from ai_news.pipeline.assemble import _attach_quick_takes, assemble_issue, card_quotable
from ai_news.pipeline.itemops import (
    _PAGE_FETCH_MAX_BYTES,
    PAGE_VERBATIM_KEY,
    VERBATIM_QUOTE_KEY,
    _page_quote_text,
    ensure_verbatim_quotes,
    has_verbatim_quote,
    is_verbatim_quotable,
    mark_verbatim_quote,
)
from ai_news.sources.x import StatusContext

TWEET_URL = "https://x.com/someone/status/12345"
TWEET_TEXT = "The actual words the author posted, verbatim."


async def _add_source(session, key="scout1", type_="web_search"):
    src = Source(key=key, name="Scout", type=type_, url="http://scout")
    session.add(src)
    await session.flush()
    session.add(SourceCursor(source_id=src.id))
    await session.flush()
    return src


def _fake_fetch(result):
    async def fake(urls, *, max_tweets=10, include_threads=True):
        # The materializer quotes ONE post — it must never ask for the
        # self-thread (root + thread joined isn't a quote any post contains).
        assert include_threads is False
        fake.calls.append(list(urls))
        return result
    fake.calls = []
    return fake


def _ctx(text=TWEET_TEXT, handle="someone"):
    return StatusContext(handle=handle, name=None, created_at=None,
                         text=text, thread_texts=[], metrics={})


# --- ensure_verbatim_quotes -------------------------------------------------


async def test_materialize_replaces_description_with_post_text(session, monkeypatch):
    """A scout-found X item's model-written description is replaced by the
    post's own text (official API), stamped, and the author filled in."""
    src = await _add_source(session)
    item = Item(source_id=src.id, url=TWEET_URL, title="Researcher speculates…",
                summary="In a widely shared post, Someone argues that…",
                status=ItemStatus.SCORED, relevance_score=50, quick_take=True,
                categories={})
    session.add(item)
    await session.flush()

    fake = _fake_fetch({TWEET_URL: _ctx()})
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake)
    await ensure_verbatim_quotes(session, [item])

    assert item.summary == TWEET_TEXT
    assert item.author == "@someone"
    assert has_verbatim_quote(item)
    assert fake.calls == [[TWEET_URL]]


async def test_materialize_trusts_x_adapter_rows_without_fetching(session, monkeypatch):
    """An X-adapter row already holds the post text (adapter contract) — it is
    stamped without spending an API call."""
    src = await _add_source(session, key="x_someone", type_="x")
    item = Item(source_id=src.id, url=TWEET_URL, title="tweet",
                summary=TWEET_TEXT, status=ItemStatus.SCORED,
                relevance_score=50, quick_take=True, categories={})
    session.add(item)
    await session.flush()

    fake = _fake_fetch({})
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake)
    await ensure_verbatim_quotes(session, [item])

    assert has_verbatim_quote(item)
    assert item.summary == TWEET_TEXT
    assert fake.calls == []  # no fetch needed


async def test_materialize_skips_non_x_and_stamped_items(session, monkeypatch):
    """Non-X URLs and already-stamped rows never trigger a fetch (idempotent —
    day 2's assembly doesn't re-buy day 1's posts)."""
    src = await _add_source(session)
    blog = Item(source_id=src.id, url="https://blog.example/post", title="post",
                summary="an excerpt", status=ItemStatus.SCORED,
                relevance_score=50, quick_take=True, categories={})
    stamped = Item(source_id=src.id, url=TWEET_URL, title="tweet",
                   summary=TWEET_TEXT, status=ItemStatus.SCORED,
                   relevance_score=50, quick_take=True, categories={})
    mark_verbatim_quote(stamped)
    session.add_all([blog, stamped])
    await session.flush()

    fake = _fake_fetch({})
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake)
    await ensure_verbatim_quotes(session, [blog, stamped])

    assert fake.calls == []
    assert not has_verbatim_quote(blog)  # non-X: no stamp needed or given


async def test_materialize_fetch_failure_leaves_item_unstamped(session, monkeypatch):
    """No token / API failure (fetch_statuses → {}) leaves the description in
    place and the row unstamped — the attach guard will refuse to quote it."""
    src = await _add_source(session)
    item = Item(source_id=src.id, url=TWEET_URL, title="t",
                summary="a description of the post", status=ItemStatus.SCORED,
                relevance_score=50, quick_take=True, categories={})
    session.add(item)
    await session.flush()

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", _fake_fetch({}))
    await ensure_verbatim_quotes(session, [item])

    assert item.summary == "a description of the post"
    assert not has_verbatim_quote(item)


async def test_materialize_reports_model_prose_non_x_as_unquotable(session, monkeypatch):
    """The rule is provenance, not host: a scout-found (web_search) or
    sourceless (tips/editor-added) non-X row is model prose with no repair
    path — reported unquotable; an adapter-captured (rss) row is the
    publication's own text — quotable."""
    scout_src = await _add_source(session)
    rss_src = await _add_source(session, key="feed1", type_="rss")
    scouted = Item(source_id=scout_src.id, url="https://bsky.app/profile/p/post/1",
                   title="t", summary="A widely shared post argues that…",
                   status=ItemStatus.SCORED, quick_take=True, categories={})
    sourceless = Item(url="https://blog.example/a", title="t",
                      summary="model-written tip summary",
                      status=ItemStatus.SCORED, quick_take=True, categories={})
    feed = Item(source_id=rss_src.id, url="https://forum.example/p", title="t",
                summary="the post's own text", status=ItemStatus.SCORED,
                quick_take=True, categories={})
    session.add_all([scouted, sourceless, feed])
    await session.flush()

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", _fake_fetch({}))
    unquotable = await ensure_verbatim_quotes(session, [scouted, sourceless, feed])
    assert unquotable == {str(scouted.id), str(sourceless.id)}


def test_is_verbatim_quotable_rule():
    stamped = _mk(TWEET_URL, "text", engagement={VERBATIM_QUOTE_KEY: True})
    assert is_verbatim_quotable(stamped, None)
    assert not is_verbatim_quotable(_mk(TWEET_URL, "desc"), "web_search")
    assert not is_verbatim_quotable(_mk("https://a.example/p", "desc"), "web_search")
    assert not is_verbatim_quotable(_mk("https://a.example/p", "desc"), None)
    assert is_verbatim_quotable(_mk("https://a.example/p", "own text"), "rss")
    # A real HN row always carries hn_points; the text-post (thread-URL)
    # shape is the quotable one — see test_is_verbatim_quotable_hn_rules.
    assert is_verbatim_quotable(
        _mk("https://news.ycombinator.com/item?id=1", "Ask HN: own text",
            engagement={"hn_points": 100}),
        "hackernews",
    )
    # A Manifold swing/milestone row IS card-pickable (2026-08-07 retro:
    # "markets should be considered Quick Takes") — the card carries the
    # item's composed market line (_quote_text uses the title, never the
    # multi-sentence swing narration in summary).
    assert is_verbatim_quotable(
        _mk("https://manifold.markets/m#swing-2026-08-05", "our swing prose"),
        "manifold",
    )
    # ...but ONLY the rows is_manifold_swing_item matches — the predicate
    # _quote_text keys on. A manifold-sourced row without the #swing-
    # fragment would fall through to quoting the multi-sentence narration in
    # summary as a "quote", so the guard drops it instead (the two decisions
    # must not diverge — a missing card beats a fabricated quote).
    assert not is_verbatim_quotable(
        _mk("https://manifold.markets/m", "our swing prose"), "manifold"
    )


async def test_materialize_caps_fetch_batch(session, monkeypatch):
    """Overflow past the fetch cap stays unquotable this run (and is logged) —
    never an unbounded per-assembly API bill."""
    src = await _add_source(session)
    items = [
        Item(source_id=src.id, url=f"https://x.com/u/status/{i}", title="t",
             summary="desc", status=ItemStatus.SCORED, quick_take=True,
             categories={})
        for i in range(4)
    ]
    session.add_all(items)
    await session.flush()

    monkeypatch.setattr("ai_news.pipeline.itemops._VERBATIM_FETCH_MAX", 2)
    fake = _fake_fetch({it.url: _ctx() for it in items})
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake)
    unquotable = await ensure_verbatim_quotes(session, items)

    assert fake.calls == [[items[0].url, items[1].url]]
    assert unquotable == {str(items[2].id), str(items[3].id)}


async def test_materialize_survives_fetch_raise(session, monkeypatch):
    """A raising fetch (beyond fetch_statuses' own degrade contract) is the
    never-abort-the-run belt: items stay unstamped, nothing propagates."""
    src = await _add_source(session)
    item = Item(source_id=src.id, url=TWEET_URL, title="t", summary="desc",
                status=ItemStatus.SCORED, quick_take=True, categories={})
    session.add(item)
    await session.flush()

    async def boom(urls, *, max_tweets=10, include_threads=True):
        raise RuntimeError("network down")

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", boom)
    unquotable = await ensure_verbatim_quotes(session, [item])
    assert unquotable == {str(item.id)}
    assert not has_verbatim_quote(item)


# --- the attach guard -------------------------------------------------------


def _mk(url, summary, engagement=None):
    return Item(url=url, title="t", summary=summary, engagement=engagement,
                status=ItemStatus.SCORED, categories={})


async def test_attach_refuses_unverified_x_quote(session):
    """An unstamped X-status pick is dropped — a missing card beats a
    fabricated quote — while non-X and stamped picks still attach."""
    from ai_news.models import Issue

    unverified = _mk(TWEET_URL, "a model-written description")
    verified = _mk("https://x.com/other/status/99", TWEET_TEXT,
                   engagement={VERBATIM_QUOTE_KEY: True})
    blog = _mk("https://blog.example/post", "the post's own excerpt")
    session.add_all([unverified, verified, blog])
    await session.flush()

    issue = Issue(run_date=date(2026, 8, 2))
    session.add(issue)
    await session.flush()
    by_id = {str(it.id): it for it in (unverified, verified, blog)}
    _attach_quick_takes(
        issue,
        [AssembledItem(item_id=str(it.id), blurb="")
         for it in (unverified, verified, blog)],
        by_id,
        set(),
    )
    assert [qt["url"] for qt in issue.quick_takes] == [
        "https://x.com/other/status/99", "https://blog.example/post",
    ]
    assert issue.quick_takes[0]["quote"] == TWEET_TEXT


async def test_attach_drops_picks_in_unquotable_set(session):
    """The materializer's verdict covers non-X model-prose picks too — the
    attach guard drops anything in the set, whatever its host."""
    from ai_news.models import Issue

    scouted = _mk("https://bsky.app/profile/p/post/1", "a description")
    feed = _mk("https://forum.example/p", "the post's own text")
    session.add_all([scouted, feed])
    await session.flush()

    issue = Issue(run_date=date(2026, 8, 2))
    session.add(issue)
    await session.flush()
    _attach_quick_takes(
        issue,
        [AssembledItem(item_id=str(it.id), blurb="") for it in (scouted, feed)],
        {str(it.id): it for it in (scouted, feed)},
        set(),
        unquotable={str(scouted.id)},
    )
    assert [qt["url"] for qt in issue.quick_takes] == ["https://forum.example/p"]


async def test_attach_drop_notes_anomaly(session):
    """A guard-dropped pick is recorded on the anomaly ledger — on the
    revise-apply path the preview appendix is long gone, and the 2026-08-04/05
    reviewer-requested cards vanished with the revise note claiming 'applied'."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.models import Issue

    drain_anomalies()  # process-global ledger — start clean
    unverified = _mk(TWEET_URL, "a model-written description")
    session.add(unverified)
    await session.flush()
    issue = Issue(run_date=date(2026, 8, 7))
    session.add(issue)
    await session.flush()
    _attach_quick_takes(
        issue, [AssembledItem(item_id=str(unverified.id), blurb="")],
        {str(unverified.id): unverified}, set(),
    )
    notes = drain_anomalies()
    assert any(
        n["stage"] == "quick-takes" and "x.com" in n["message"]
        and str(unverified.id) in n["message"]
        for n in notes
    )


async def test_attach_dedup_matches_x_status_across_url_spellings(session):
    """The recent-URL veto keys on tweet id, not the exact URL string — the
    same post can reach the pipeline as x.com vs twitter.com, with a ?s=20
    share tail, or as a handle-less /i/web/status/ link (the deterministic gap
    behind the 2026-08-10/08-12 card repeat)."""
    from ai_news.models import Issue
    from ai_news.pipeline.assemble import quick_take_dedup_key

    repeat = _mk("https://twitter.com/someone/status/12345?s=20", TWEET_TEXT,
                 engagement={VERBATIM_QUOTE_KEY: True})
    fresh = _mk("https://x.com/other/status/99", TWEET_TEXT,
                engagement={VERBATIM_QUOTE_KEY: True})
    session.add_all([repeat, fresh])
    await session.flush()
    issue = Issue(run_date=date(2026, 8, 12))
    session.add(issue)
    await session.flush()
    _attach_quick_takes(
        issue,
        [AssembledItem(item_id=str(it.id), blurb="") for it in (repeat, fresh)],
        {str(it.id): it for it in (repeat, fresh)},
        {TWEET_URL},  # the spelling a recent edition's card stored
    )
    assert [qt["url"] for qt in issue.quick_takes] == [
        "https://x.com/other/status/99"
    ]
    # Handle-less share links carry the same identity…
    assert (quick_take_dedup_key("https://x.com/i/web/status/12345")
            == quick_take_dedup_key(TWEET_URL))
    # …while non-X URLs keep exact-string identity — Manifold swing URLs are
    # unique per day BY fragment and must not collapse.
    assert (quick_take_dedup_key("https://manifold.markets/m/q#swing-2026-08-10")
            != quick_take_dedup_key("https://manifold.markets/m/q#swing-2026-08-11"))


def test_quote_text_manifold_card_quotes_market_line():
    """A Manifold swing item's card carries its composed market line (the
    title) — never the multi-sentence swing narration in ``summary`` — with
    the title's inner curly doubles converted to singles: every renderer
    wraps ``quote`` in its own double marks, so keeping them would ship
    ``““SSI will release a product” …””``."""
    from ai_news.pipeline.assemble import _quote_text

    item = Item(
        url="https://manifold.markets/m#swing-2026-08-05",
        title="“SSI will release a product” reaches 75% on Manifold Markets — "
              "“What will happen in 2026 related to AI?”",
        summary="On Manifold, the probability rose from 40% to 75% over 1 day. "
                "Bettors cite reporting that…",
        engagement={"manifold_bettors": 210, "manifold_volume": 15000},
        status=ItemStatus.SCORED, categories={},
    )
    assert _quote_text(item) == (
        "‘SSI will release a product’ reaches 75% on Manifold Markets — "
        "‘What will happen in 2026 related to AI?’"
    )


def test_quote_text_manifold_gate_is_provenance_not_engagement():
    """The tracker stores ``engagement = {...} or None`` and the API's volume /
    bettor fields are nullable — a market returning neither must STILL quote
    the title, not fall through to the swing narration (the fabricated-quote
    shape the #514 guard exists to prevent)."""
    from ai_news.pipeline.assemble import _quote_text

    item = Item(
        url="https://manifold.markets/m#swing-2026-08-05",
        title="“Q?” reaches 90% on Manifold Markets",
        summary="On Manifold, the probability rose from 40% to 90%. "
                "Bettors cite reporting that… Sources: example (https://e.x)",
        engagement=None,
        status=ItemStatus.SCORED, categories={},
    )
    assert _quote_text(item) == "‘Q?’ reaches 90% on Manifold Markets"


def test_quote_text_manifold_long_title_gets_ellipsis_clamp():
    """The manifold branch shares the ellipsis clamp — an answer-market title
    (300-char answer + a Text-column question) can pass the cap, and a
    mid-word cut with no ellipsis is this PR's own pattern #4."""
    from ai_news import config
    from ai_news.pipeline.assemble import _quote_text

    cap = config.QUICK_TAKE_QUOTE_MAX_CHARS
    item = Item(
        url="https://manifold.markets/m#swing-2026-08-05",
        title="“" + "word " * (cap // 4) + "” reaches 75% on Manifold Markets",
        summary="narration",
        engagement={"manifold_bettors": 1, "manifold_volume": 1},
        status=ItemStatus.SCORED, categories={},
    )
    text = _quote_text(item)
    assert len(text) <= cap + 1 and text.endswith("…")


def test_quote_text_keeps_the_authors_line_breaks():
    """2026-09-21 (the maintainer: keep the tweets' "original new lines"): a
    multi-line post's breaks survive into the card — every surface renders
    them now (``<br>`` in HTML, an indented line each in text). Whitespace
    inside a line still collapses, a blank-line run is one paragraph break,
    edge breaks add nothing, a one-line post is untouched. This supersedes
    the 2026-09-07 " | " separators, which were only ever a stand-in for
    breaks the surfaces couldn't display. Since 2026-10-29 a line also keeps
    its indent relative to its paragraph (a nested list's sub-items)."""
    from ai_news.pipeline.assemble import _quote_text

    item = _mk("https://x.com/a/status/1",
               "\nThe substantial work must be done by an AI system\n\n\n"
               "Human assistance is allowed\n   AI assistance  to humans is not "
               "sufficient\n")
    assert _quote_text(item) == (
        "The substantial work must be done by an AI system\n\n"
        "Human assistance is allowed\n   AI assistance to humans is not sufficient"
    )
    assert _quote_text(_mk("https://x.com/a/status/2", "one  line")) == "one line"


def test_quote_text_keeps_a_nested_lists_indent():
    """2026-10-29: a LessWrong take's nested list, its sub-items numbered
    from 1 again, read as "1. … 1. … 2. … 2." once flattened. Each line keeps
    its indent relative to its paragraph's least-indented line (LW indents
    the top level by 1 and a sub-item by 4 → 0 and 3), tabs count as 4."""
    from ai_news.pipeline.assemble import _quote_text

    item = _mk("https://www.lesswrong.com/posts/P/x-s-shortform?commentId=c1",
               "The problem:\n\n"
               " 1. In some experiments. E.g.\n"
               "    1. You might not be allowed\n"
               "    2. Whenever  analyzing CoT\n"
               " 2. Claude is on board.\n"
               "\t- a tabbed aside\n")
    assert _quote_text(item) == (
        "The problem:\n\n"
        "1. In some experiments. E.g.\n"
        "   1. You might not be allowed\n"
        "   2. Whenever analyzing CoT\n"
        "2. Claude is on board.\n"
        "   - a tabbed aside"
    )


def test_quote_indent_is_capped():
    """HTML draws an indent as unbreakable &nbsp;s, so a post's ASCII art or
    pasted code can't push a line past the card's column (#858 review)."""
    from ai_news.pipeline.assemble import _QUOTE_MAX_INDENT, _quote_text

    item = _mk("https://x.com/a/status/1", "art:\n" + " " * 150 + "*")
    assert _quote_text(item) == "art:\n" + " " * _QUOTE_MAX_INDENT + "*"


def test_excerpt_keeps_indents_relative_to_where_it_starts():
    """#858 review: an excerpt opening on a sub-item showed it flush left
    over siblings still indented. The cut's indents are measured from the
    line it starts on. A sub-item cut that runs out to the top level opens
    flush left like any quote, so its step back to the top level is not
    drawn (accepted: the quote's first line is never indented)."""
    from ai_news.pipeline.assemble import _excerpt_quote

    full = ("The problem:\n\n"
            "1. In some experiments. E.g.\n"
            "   1. You might not be allowed\n"
            "   2. Whenever analyzing CoT\n"
            "2. Claude is on board.")
    assert _excerpt_quote(full, "1. You might not be allowed 2. Whenever analyzing CoT") == (
        "…1. You might not be allowed\n2. Whenever analyzing CoT…"
    )
    assert _excerpt_quote(full, "2. Whenever analyzing CoT\n2. Claude is on board.") == (
        "…2. Whenever analyzing CoT\n2. Claude is on board."
    )
    # A cut from the top level keeps the sub-items under it.
    assert _excerpt_quote(full, "1. In some experiments. E.g. 1. You might not be allowed") == (
        "…1. In some experiments. E.g.\n   1. You might not be allowed…"
    )


def test_quote_text_never_ends_on_a_dangling_break(monkeypatch):
    """The #629 review: the end-anchored strips run after the line breaks are
    kept, so noise that sat on its own line (a post's t.co self-link, the HN
    traction line after a body ending in a newline — `StatusContext.own_text`
    joins a self-thread with blank lines, so a thread whose last tweet is
    just a link lands here) must not leave its break behind inside the quote
    marks. The same edge on the length clamp: a word-boundary cut landing
    right after a line break."""
    from ai_news import config
    from ai_news.pipeline.assemble import _quote_text
    from ai_news.sources.hackernews import _summary

    item = _mk(TWEET_URL, "New paper!\nDetails:\nhttps://t.co/abc123")
    assert _quote_text(item) == "New paper!\nDetails:"
    # A run of link-only trailing lines is all self-link noise (the breaks
    # between them must not stop the strip at the first one); the title
    # fallback gets the same treatment.
    item2 = _mk(TWEET_URL, "https://t.co/a\nhttps://t.co/b")
    item2.title = "Headline\nhttps://t.co/c"
    assert _quote_text(item2) == "Headline"
    item3 = _mk(TWEET_URL, "Thread below.\n\nhttps://t.co/a\nhttps://t.co/b")
    assert _quote_text(item3) == "Thread below."

    hn = _mk("https://news.ycombinator.com/item?id=1",
             _summary({"story_text": "Ask HN: real body text\n"}, 120, 45),
             engagement={"hn_points": 120, "hn_comments": 45})
    assert _quote_text(hn) == "Ask HN: real body text"

    # Clamp: the word-boundary cut lands right after the line break ("w…w\n"
    # is exactly the cap, so the cut word takes the break with it).
    monkeypatch.setattr(config, "QUICK_TAKE_QUOTE_MAX_CHARS", 400)
    first = "w" * 397
    clamped = _mk(TWEET_URL, f"{first}\nnext line of the post " + "x" * 50)
    out = _quote_text(clamped)
    assert out == first + "…"
    # A cut that lands ON whitespace keeps the whole word before it.
    exact = _mk(TWEET_URL, "a" * 195 + " " + "b" * 204 + " tail of the post")
    assert _quote_text(exact) == "a" * 195 + " " + "b" * 204 + "…"


def test_quote_text_cap_is_the_config_knob(monkeypatch):
    """A 2026-09-21 ask: the tweets whole — the old 400-char clamp cut most
    long posts mid-thought. The cap is ``QUICK_TAKE_QUOTE_MAX_CHARS`` (9000
    by default; 2000 until the 2026-12-11 retro, when two cards asked for in
    full were cut at it, and 4000 until the 2026-12-18 one, on the
    maintainer's ask for no length cap on a card), so a 2,500-char post and
    a 6,000-char one ship uncut and a post past the cap is cut at a word
    boundary with an ellipsis."""
    from ai_news import config
    from ai_news.pipeline.assemble import _quote_text

    assert config.QUICK_TAKE_QUOTE_MAX_CHARS == 9000
    long_post = "\n".join(f"line {i} of a long post with some words in it" for i in range(55))
    assert 2400 < len(long_post) < 4000
    assert _quote_text(_mk(TWEET_URL, long_post)) == long_post
    longer_post = "\n".join(f"line {i} of a longer post with some words in it" for i in range(130))
    assert 6000 < len(longer_post) < 9000
    assert _quote_text(_mk(TWEET_URL, longer_post)) == longer_post
    monkeypatch.setattr(config, "QUICK_TAKE_QUOTE_MAX_CHARS", 120)
    out = _quote_text(_mk(TWEET_URL, long_post))
    assert out.endswith("…") and len(out) <= 121
    assert long_post.startswith(out[:-1])


def test_quote_text_strips_trailing_tco_self_link():
    """A media/long post's API text ends in its own t.co link — noise inside
    quote marks (the card already links the post)."""
    from ai_news.pipeline.assemble import _quote_text

    item = _mk(TWEET_URL, "A sharp take. https://t.co/II22IPcRxg")
    assert _quote_text(item) == "A sharp take."
    # Mid-text links are the author's words — kept.
    item2 = _mk(TWEET_URL, "See https://example.com/paper for details.")
    assert _quote_text(item2) == "See https://example.com/paper for details."


def test_quote_text_never_quotes_hn_traction_line():
    """The HN adapter's summary is (or ends with) our composed traction line —
    scorer context, not the publication's words (the 2026-08-05 review: a card
    shipped '264 points, 276 comments on Hacker News' inside quote marks). A
    text post quotes only its own body; a link post's last-resort fallthrough
    is the headline (unreachable unstamped since the page-fetch repair — the
    guard drops it first — but the strip must still never ship stats).

    The inputs are built through the adapter's own ``_summary`` on purpose:
    the strip in ``_quote_text`` is a regex transcription of that format
    string, and nothing else pins the two together — a wording drift there
    must fail HERE, not silently re-ship stats inside quote marks."""
    from ai_news.pipeline.assemble import _quote_text
    from ai_news.sources.hackernews import _summary

    link_post = _mk("https://example.com/story", _summary({}, 264, 276),
                    engagement={"hn_points": 264, "hn_comments": 276})
    link_post.title = "Apple is getting AI wrong"
    assert _quote_text(link_post) == "Apple is getting AI wrong"

    text_post = _mk("https://news.ycombinator.com/item?id=1",
                    _summary({"story_text": "Ask HN: real body text"}, 120, 45),
                    engagement={"hn_points": 120, "hn_comments": 45})
    assert _quote_text(text_post) == "Ask HN: real body text"

    # The strip is gated on engagement.hn_points (only the HN adapter sets
    # it): a tweet ABOUT an HN thread is untouched even when it ends with
    # the exact phrase — those are the author's own words.
    other = _mk(TWEET_URL,
                "Wild reception on this — 264 points, 276 comments on Hacker News")
    assert _quote_text(other).endswith("276 comments on Hacker News")


def test_status_context_prefers_note_tweet_full_text():
    """A long post's ``text`` is a truncated teaser; ``note_tweet.text`` is
    the full body — the quote must be the author's whole words."""
    from ai_news.sources.x import _status_context

    tw = {"text": "The short teaser… https://t.co/abc",
          "note_tweet": {"text": "The full long-form body of the post."}}
    ctx = _status_context(tw, {"username": "someone"}, [])
    assert ctx.text == "The full long-form body of the post."
    assert _status_context({"text": "plain"}, None, []).text == "plain"


# --- end to end through assembly --------------------------------------------


async def test_assembly_quotes_real_post_text_not_description(session, monkeypatch):
    """The full path: a scout-described tweet in the flagged pool is
    materialized before the editor sees it, and the shipped card quotes the
    author's actual words."""
    src = await _add_source(session)
    news = Item(source_id=src.id, url="http://n/1", title="Real news",
                status=ItemStatus.SCORED, relevance_score=90, categories={})
    take = Item(source_id=src.id, url=TWEET_URL, title="Researcher speculates…",
                summary="In a widely shared post, Someone argues that…",
                status=ItemStatus.SCORED, relevance_score=50, quick_take=True,
                relevance_reason="quotable", categories={})
    session.add_all([news, take])
    await session.flush()

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses",
                        _fake_fetch({TWEET_URL: _ctx()}))

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, recent_quick_take_urls=None,
                           recent_quick_take_authors=None,
                           editorial_memo=None, yesterday_context=None, toolkit=None,
                           **kwargs):
            # The editor already sees the verbatim text, not the description.
            assert quick_take_candidates[0].summary == TWEET_TEXT
            return AssembleResult(
                subject="Digest: real news",
                items=[AssembledItem(item_id=str(news.id), blurb="lead")],
                quick_takes=[AssembledItem(item_id=str(take.id), blurb="note")],
            )

    issue = await assemble_issue(session, provider=_Provider())
    assert issue.quick_takes and issue.quick_takes[0]["quote"] == TWEET_TEXT


async def test_assembly_drops_card_when_post_unfetchable(session, monkeypatch):
    """API down / no token: the editor's X pick is dropped at attach rather
    than shipping the description as a quote."""
    src = await _add_source(session)
    news = Item(source_id=src.id, url="http://n/1", title="Real news",
                status=ItemStatus.SCORED, relevance_score=90, categories={})
    take = Item(source_id=src.id, url=TWEET_URL, title="t",
                summary="a description", status=ItemStatus.SCORED,
                relevance_score=50, quick_take=True, categories={})
    session.add_all([news, take])
    await session.flush()

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", _fake_fetch({}))

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, recent_quick_take_urls=None,
                           recent_quick_take_authors=None,
                           editorial_memo=None, yesterday_context=None, toolkit=None,
                           **kwargs):
            return AssembleResult(
                subject="Digest: real news",
                items=[AssembledItem(item_id=str(news.id), blurb="lead")],
                quick_takes=[AssembledItem(item_id=str(take.id), blurb="")],
            )

    issue = await assemble_issue(session, provider=_Provider())
    assert issue.quick_takes is None


# --- the reply-link overwrite ----------------------------------------------


async def test_reply_materializer_overwrites_stale_description(session, monkeypatch):
    """A reviewer-linked post the scout already ingested (with a description
    summary) gets the real post text + the verbatim stamp — previously the
    description survived and could ship inside quote marks."""
    from ai_news.models import ReviewComment
    from ai_news.pipeline import review

    src = await _add_source(session)
    item = Item(source_id=src.id, url=TWEET_URL, title="t",
                summary="a model-written description", status=ItemStatus.SCORED,
                relevance_score=50, categories={})
    session.add(item)
    await session.flush()

    async def fake(urls, *, max_tweets=10, include_threads=True):
        return {TWEET_URL: _ctx()}

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake)
    out = await review._materialize_reply_status_links(
        session,
        await review._resolve_reply_targets(f"quote this: {TWEET_URL}"),
        StubProvider(),
    )
    assert [it.url for it in out] == [TWEET_URL]
    row = (await session.execute(
        select(Item).where(Item.url == TWEET_URL))).scalars().one()
    assert row.summary == TWEET_TEXT
    assert has_verbatim_quote(row)


# --- HN link posts: quote the destination page's own words -------------------

HN_ARTICLE_URL = "https://example.com/essays/getting-ai-wrong"
_HN_PAGE = """<html><head>
<title>Getting AI wrong | Some Blog</title>
<meta content="The dek the publication actually wrote for this essay." property="og:description">
<meta property='og:title' content='Getting AI wrong &#8212; a reply'>
<meta name="description" content="A worse generic description.">
</head><body><p>body</p></body></html>"""


def _fake_page(html=None, exc=None):
    # Fakes itemops._fetch_page_html — the dedicated bounded page fetch
    # (guarded redirect walk + capped read live inside it; single attempt
    # is inherent, a failed fetch costs one card, not a source-day).
    async def fake(url):
        fake.calls.append(url)
        if exc is not None:
            raise exc
        return html
    fake.calls = []
    return fake


def _hn_item(src, url=HN_ARTICLE_URL, summary="264 points, 276 comments on Hacker News"):
    return Item(source_id=src.id, url=url, title="Submitter's retitled version",
                summary=summary, status=ItemStatus.SCORED, relevance_score=50,
                quick_take=True, engagement={"hn_points": 264, "hn_comments": 276},
                categories={})


def test_page_quote_text_prefers_og_and_survives_attr_order():
    """og:description outranks a generic meta description; attribute order and
    quote style vary across sites; entities are unescaped."""
    title, desc = _page_quote_text(_HN_PAGE)
    assert desc == "The dek the publication actually wrote for this essay."
    assert title == "Getting AI wrong — a reply"
    # No description of any kind → no quotable text (the <title> element is
    # deliberately not a fallback — "| Site Name" cruft inside quote marks).
    assert _page_quote_text("<html><head><title>T | Site</title></head></html>") \
        == ("", "")
    assert _page_quote_text("") == ("", "")


def test_is_verbatim_quotable_hn_rules():
    """Quotability of an HN row hinges on what's on the other side of the
    link: a text post's story_text is the author's own words; a link post has
    no captured text until the destination-page fetch stamps it."""
    text_post = _mk("https://news.ycombinator.com/item?id=1", "Ask HN: body",
                    engagement={"hn_points": 100})
    assert is_verbatim_quotable(text_post, "hackernews")
    link_post = _mk(HN_ARTICLE_URL, "264 points, 276 comments on Hacker News",
                    engagement={"hn_points": 100})
    assert not is_verbatim_quotable(link_post, "hackernews")
    stamped = _mk(HN_ARTICLE_URL, "the page's own dek",
                  engagement={"hn_points": 100, PAGE_VERBATIM_KEY: True})
    assert is_verbatim_quotable(stamped, "hackernews")


async def test_materialize_fetches_hn_destination_page(session, monkeypatch):
    """An HN link post's quotable text is the destination page's own
    description — fetched, stamped, and the submitter-editable HN title
    replaced by the publication's og:title."""
    src = await _add_source(session, key="hn", type_="hackernews")
    item = _hn_item(src)
    session.add(item)
    await session.flush()

    fake = _fake_page(html=_HN_PAGE)
    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html", fake)
    unquotable = await ensure_verbatim_quotes(session, [item])

    assert fake.calls == [HN_ARTICLE_URL]
    assert item.summary == "The dek the publication actually wrote for this essay."
    assert item.title == "Getting AI wrong — a reply"
    assert has_verbatim_quote(item)
    assert unquotable == set()


async def test_materialize_hn_fetch_failure_stays_unquotable(session, monkeypatch):
    """Cloudflare/paywall (fetch raises): the item stays unquotable — the
    attach guard drops the card — but remains an ordinary news candidate."""
    src = await _add_source(session, key="hn", type_="hackernews")
    item = _hn_item(src)
    session.add(item)
    await session.flush()

    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html",
                        _fake_page(exc=RuntimeError("HTTP 403")))
    unquotable = await ensure_verbatim_quotes(session, [item])

    assert str(item.id) in unquotable
    assert not has_verbatim_quote(item)
    assert item.title == "Submitter's retitled version"  # untouched


async def test_materialize_hn_page_without_description_stays_unquotable(
    session, monkeypatch,
):
    """A destination page with no og/meta description holds nothing quotable;
    the title is NOT rewritten either (no repair happened)."""
    src = await _add_source(session, key="hn", type_="hackernews")
    item = _hn_item(src)
    session.add(item)
    await session.flush()

    monkeypatch.setattr(
        "ai_news.pipeline.itemops._fetch_page_html",
        _fake_page(html="<html><head><title>Bare | Site</title></head></html>"),
    )
    unquotable = await ensure_verbatim_quotes(session, [item])

    assert str(item.id) in unquotable
    assert item.title == "Submitter's retitled version"
    assert not has_verbatim_quote(item)


async def test_materialize_skips_hn_text_posts_and_stamped_rows(session, monkeypatch):
    """A text post (thread URL, own story_text) needs no fetch; a stamped link
    post is never re-fetched (idempotent across assembly + revise)."""
    src = await _add_source(session, key="hn", type_="hackernews")
    text_post = _hn_item(src, url="https://news.ycombinator.com/item?id=1",
                         summary="Ask HN: real body text")
    stamped = _hn_item(src)
    mark_verbatim_quote(stamped, PAGE_VERBATIM_KEY)
    session.add_all([text_post, stamped])
    await session.flush()

    fake = _fake_page(html=_HN_PAGE)
    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html", fake)
    unquotable = await ensure_verbatim_quotes(session, [text_post, stamped])

    assert fake.calls == []
    assert unquotable == set()


async def test_attach_refuses_unstamped_hn_link_post(session):
    """The inline belt mirrors the X rule: an HN link-post pick that never
    passed through ensure_verbatim_quotes cannot ship a card."""
    from ai_news.models import Issue

    unstamped = _mk(HN_ARTICLE_URL, "264 points, 276 comments on Hacker News",
                    engagement={"hn_points": 264})
    stamped = _mk("https://example.org/other-essay", "The page's own dek.",
                  engagement={"hn_points": 100, PAGE_VERBATIM_KEY: True})
    session.add_all([unstamped, stamped])
    await session.flush()

    issue = Issue(run_date=date(2026, 8, 5))
    session.add(issue)
    await session.flush()
    _attach_quick_takes(
        issue,
        [AssembledItem(item_id=str(it.id), blurb="")
         for it in (unstamped, stamped)],
        {str(it.id): it for it in (unstamped, stamped)},
        set(),
    )
    assert [qt["url"] for qt in issue.quick_takes] == ["https://example.org/other-essay"]
    assert issue.quick_takes[0]["quote"] == "The page's own dek."


async def test_hn_submission_of_a_tweet_never_takes_the_page_path(
    session, monkeypatch,
):
    """An HN submission OF a tweet belongs to the X repair only. On an
    X-API-down morning the page path would otherwise 'repair' it with x.com's
    site boilerplate and stamp it quotable — fabricating a quote in the
    author's name on exactly the day the API is down."""
    src = await _add_source(session, key="hn", type_="hackernews")
    item = _hn_item(src, url=TWEET_URL)
    session.add(item)
    await session.flush()

    page = _fake_page(html=_HN_PAGE)
    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html", page)
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", _fake_fetch({}))
    unquotable = await ensure_verbatim_quotes(session, [item])

    assert page.calls == []  # never fetched as a page
    assert not has_verbatim_quote(item)
    assert str(item.id) in unquotable
    # And with the X API up, the tweet text repairs it the normal way.
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses",
                        _fake_fetch({TWEET_URL: _ctx()}))
    unquotable = await ensure_verbatim_quotes(session, [item])
    assert item.summary == TWEET_TEXT
    assert unquotable == set()


async def test_page_fetch_refuses_private_hosts(session, monkeypatch):
    """SSRF hygiene: a submitter-chosen URL at a loopback/private/link-local
    host is never fetched from the droplet."""
    src = await _add_source(session, key="hn", type_="hackernews")
    items = [
        _hn_item(src, url="http://169.254.169.254/latest/meta-data"),
        _hn_item(src, url="http://localhost:8300/admin"),
        _hn_item(src, url="http://10.0.0.5/internal"),
    ]
    session.add_all(items)
    await session.flush()

    page = _fake_page(html=_HN_PAGE)
    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html", page)
    unquotable = await ensure_verbatim_quotes(session, items)

    assert page.calls == []
    assert unquotable == {str(it.id) for it in items}


async def test_page_repair_preserves_title_of_issue_attached_items(
    session, monkeypatch,
):
    """A revise-time quote of an HN item that is ALREADY a news item in the
    previewed issue must not rewrite the headline the reviewer signed off on;
    a pool candidate's title is upgraded to the publication's own."""
    from ai_news.models import Issue

    issue = Issue(run_date=date(2026, 8, 5))
    session.add(issue)
    await session.flush()
    src = await _add_source(session, key="hn", type_="hackernews")
    in_issue = _hn_item(src)
    in_issue.issue_id = issue.id
    pool = _hn_item(src, url="https://example.org/other-essay")
    session.add_all([in_issue, pool])
    await session.flush()

    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html",
                        _fake_page(html=_HN_PAGE))
    await ensure_verbatim_quotes(session, [in_issue, pool])

    assert in_issue.summary.startswith("The dek")  # quote still repaired
    assert in_issue.title == "Submitter's retitled version"  # headline kept
    assert pool.title == "Getting AI wrong — a reply"  # candidate upgraded


def test_page_quote_text_degrades_safely_on_malformed_markup():
    """Unquoted attributes and a literal '>' inside a quoted value must fall
    through to no-description (item stays unquotable), never a wrong grab."""
    assert _page_quote_text(
        "<meta property=og:description content=unquoted>"
    ) == ("", "")
    truncated = ('<meta property="og:description" content="a > inside">'
                 "<p>body</p>")
    assert _page_quote_text(truncated) == ("", "")


_OG = '<meta property="og:description" content="%s">'


@pytest.mark.parametrize("page", [
    "<meta " * _PAGE_FETCH_MAX_BYTES,
    "<title " * _PAGE_FETCH_MAX_BYTES,
    "<title>" * _PAGE_FETCH_MAX_BYTES,
    "<title " * (_PAGE_FETCH_MAX_BYTES // 7 - 2) + "</title>",
    "<meta " + "a" * (_PAGE_FETCH_MAX_BYTES - 7) + ">",
    "<meta a" + " " * (_PAGE_FETCH_MAX_BYTES - 8) + ">",
    _OG % ("<" * (_PAGE_FETCH_MAX_BYTES - len(_OG))),
    _OG % ("<>" * (_PAGE_FETCH_MAX_BYTES // 2 - len(_OG))),
], ids=["open metas", "open titles", "unended titles", "one title end", "one long name",
        "one long gap", "open tags in the text", "empty tags in the text"])
def test_the_page_reader_takes_time_in_step_with_the_pages_length(page):
    """The reader runs inside the event loop, so a page that is slow to read
    holds the whole run, and no timeout can stop it. A plain search reads the
    first five and the seventh to their end again from every tag or letter.
    Counted in this process's own CPU time, so a busy machine can't fail it."""
    def give_up(*_):
        raise AssertionError("still reading after 5 s of CPU")

    before = signal.signal(signal.SIGVTALRM, give_up)
    signal.setitimer(signal.ITIMER_VIRTUAL, 5)
    try:
        title, description = _page_quote_text(page[:_PAGE_FETCH_MAX_BYTES], title_fallback=True)
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
        signal.signal(signal.SIGVTALRM, before)
    assert title == "" and len(description) <= 1201


def test_page_quote_text_drops_headline_restating_description():
    """A 'description' that merely restates the headline is site chrome —
    checked in the repair loop, asserted here at the unit seam it feeds."""
    page = """<meta property="og:title" content="Same Words">
              <meta property="og:description" content="Same Words">"""
    title, desc = _page_quote_text(page)
    assert (title, desc) == ("Same Words", "Same Words")  # extractor is honest


async def test_page_repair_skips_boilerplate_description(session, monkeypatch):
    src = await _add_source(session, key="hn", type_="hackernews")
    item = _hn_item(src)
    session.add(item)
    await session.flush()
    page = """<meta property="og:title" content="Same Words">
              <meta property="og:description" content="Same Words">"""
    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html",
                        _fake_page(html=page))
    unquotable = await ensure_verbatim_quotes(session, [item])
    assert str(item.id) in unquotable
    assert not has_verbatim_quote(item)


# --- advisory flags: the editor decides story-vs-take from content -----------


async def test_high_scoring_quick_flag_can_run_as_news(session):
    """The scorer's quick_take flag is a headline-level ROUTING HINT, not a
    wall (2026-08-05): a flagged item that clears the news threshold appears
    in the news candidate list too, and the editor may run it in "items"."""
    src = await _add_source(session, key="feed1", type_="rss")
    flagged = Item(source_id=src.id, url="https://blog.example/essay",
                   title="A real story behind a punchy headline",
                   summary="The publication's own text.",
                   status=ItemStatus.SCORED, relevance_score=85,
                   quick_take=True, relevance_reason="r", categories={})
    session.add(flagged)
    await session.flush()

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, **kwargs):
            # The same item sits in BOTH pools — the routing is the editor's.
            assert str(flagged.id) in {c.item_id for c in candidates}
            assert str(flagged.id) in {c.item_id for c in quick_take_candidates}
            return AssembleResult(
                subject="Digest: promoted",
                items=[AssembledItem(item_id=str(flagged.id), blurb="the story")],
            )

    issue = await assemble_issue(session, provider=_Provider())
    await session.refresh(flagged)
    assert flagged.issue_id == issue.id and flagged.status == ItemStatus.INCLUDED
    assert not issue.quick_takes


async def test_sub_threshold_flag_stays_section_only(session):
    """Below the news threshold a flagged item survived scoring BECAUSE of the
    flag — it stays a section candidate only, never a news candidate."""
    src = await _add_source(session, key="feed1", type_="rss")
    news = Item(source_id=src.id, url="http://n/1", title="Real news",
                status=ItemStatus.SCORED, relevance_score=90,
                relevance_reason="r", categories={})
    flagged = Item(source_id=src.id, url="https://x.example/low", title="low take",
                   summary="own words", status=ItemStatus.SCORED,
                   relevance_score=20, quick_take=True, categories={})
    session.add_all([news, flagged])
    await session.flush()

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, **kwargs):
            assert str(flagged.id) not in {c.item_id for c in candidates}
            assert str(flagged.id) in {c.item_id for c in quick_take_candidates}
            return AssembleResult(
                subject="Digest: x",
                items=[AssembledItem(item_id=str(news.id), blurb="lead")],
            )

    await assemble_issue(session, provider=_Provider())


async def test_news_candidate_can_ship_as_quote_card(session, monkeypatch):
    """The reverse routing: an unflagged news candidate whose adapter-captured
    summary is verifiably its own text may ship as a card — while a scout
    (model-prose) news candidate picked as a card is dropped, not misquoted."""
    rss = await _add_source(session, key="feed1", type_="rss")
    scout = await _add_source(session, key="scout2", type_="web_search")
    lead = Item(source_id=rss.id, url="http://n/1", title="Lead",
                status=ItemStatus.SCORED, relevance_score=95,
                relevance_reason="r", categories={})
    quotable = Item(source_id=rss.id, url="https://forum.example/post",
                    title="A sharp forum post", summary="The author's own words.",
                    status=ItemStatus.SCORED, relevance_score=70,
                    relevance_reason="r", categories={})
    prose = Item(source_id=scout.id, url="https://blog.example/found",
                 title="Scout-found piece", summary="A model description of it.",
                 status=ItemStatus.SCORED, relevance_score=65,
                 relevance_reason="r", categories={})
    session.add_all([lead, quotable, prose])
    await session.flush()
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", _fake_fetch({}))

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, **kwargs):
            return AssembleResult(
                subject="Digest: x",
                items=[AssembledItem(item_id=str(lead.id), blurb="lead")],
                quick_takes=[
                    AssembledItem(item_id=str(quotable.id), blurb=""),
                    AssembledItem(item_id=str(prose.id), blurb=""),
                ],
            )

    issue = await assemble_issue(session, provider=_Provider())
    assert [qt["url"] for qt in issue.quick_takes] == ["https://forum.example/post"]
    assert issue.quick_takes[0]["quote"] == "The author's own words."


async def test_item_in_news_list_never_doubles_as_card(session):
    """One appearance per item: an id run in "items" cannot also ship as its
    own quote card — news wins, the card is dropped."""
    rss = await _add_source(session, key="feed1", type_="rss")
    story = Item(source_id=rss.id, url="https://forum.example/post",
                 title="Story", summary="Own words.", status=ItemStatus.SCORED,
                 relevance_score=90, relevance_reason="r", categories={})
    session.add(story)
    await session.flush()

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, **kwargs):
            return AssembleResult(
                subject="Digest: x",
                items=[AssembledItem(item_id=str(story.id), blurb="the story")],
                quick_takes=[AssembledItem(item_id=str(story.id), blurb="")],
            )

    issue = await assemble_issue(session, provider=_Provider())
    await session.refresh(story)
    assert story.issue_id == issue.id
    assert not issue.quick_takes


def test_parse_quick_takes_accepts_news_candidate_ids():
    """Routing widened, inventing not: news-candidate ids validate, unknown
    ids still die."""
    from ai_news.llm.provider import AssembleCandidate, _parse_quick_takes

    quick = [AssembleCandidate(item_id="q1", title="t", url="u", summary="s",
                               source_name="", relevance_score=50,
                               relevance_reason="")]
    news = [AssembleCandidate(item_id="n1", title="t", url="u", summary="s",
                              source_name="", relevance_score=80,
                              relevance_reason="")]
    raw = [{"item_id": "q1"}, {"item_id": "n1"}, {"item_id": "invented"}]
    got = _parse_quick_takes(raw, quick, news_candidates=news)
    assert [p.item_id for p in got] == ["q1", "n1"]


# --- the dedicated bounded page fetch (_fetch_page_html) --------------------


def _page_transport(monkeypatch, handler):
    """Answer the page fetch's pinned connections with ``handler`` (in place
    of the network, below ``_PinnedTransport``); returns the list of requests
    it saw, each as sent: pinned to a checked address."""
    import httpx
    from ai_news.pipeline import itemops

    seen = []

    async def record(request):
        seen.append(request)
        answer = handler(request)
        return await answer if hasattr(answer, "__await__") else answer

    monkeypatch.setattr(itemops, "_page_connection_transport",
                        lambda: httpx.MockTransport(record))
    return seen


async def test_fetch_page_html_guards_every_redirect_hop(monkeypatch, public_dns):
    """A public page 302-ing to an internal/metadata address is refused —
    redirects are walked manually so the SSRF guard sees every hop (the
    shared adapters' client follows redirects unguarded, which is why this
    path doesn't use it)."""
    import httpx
    import pytest
    from ai_news.pipeline import itemops

    seen = _page_transport(monkeypatch, lambda request: httpx.Response(
        302, headers={"location": "http://169.254.169.254/latest/meta-data/"}))
    with pytest.raises(ValueError):
        await itemops._fetch_page_html("https://public.example/story")
    # The internal hop was never actually requested.
    assert [r.headers["host"] for r in seen] == ["public.example"]


async def test_fetch_page_html_refuses_a_name_that_resolves_to_a_private_address(
        monkeypatch, public_dns):
    """The hole a name-only check left: a host NAME whose DNS answer is
    loopback, private or link-local (or mixes one in with a public address)
    is refused before any connection, on the first hop and on a redirect."""
    import httpx
    import pytest
    from ai_news.pipeline import itemops

    public_dns["loopback.example"] = ["127.0.0.1"]
    public_dns["metadata.example"] = ["169.254.169.254"]
    public_dns["mixed.example"] = ["93.184.216.34", "10.0.0.5"]
    public_dns["mapped.example"] = ["::ffff:127.0.0.1"]
    seen = _page_transport(monkeypatch, lambda request: httpx.Response(
        302, headers={"location": "http://metadata.example/latest/meta-data/"}))
    for host in ("loopback.example", "metadata.example", "mixed.example", "mapped.example"):
        with pytest.raises(ValueError):
            await itemops._fetch_page_html(f"http://{host}:8300/admin")
    assert seen == []
    # A public page whose redirect names such a host: the hop is refused.
    with pytest.raises(ValueError):
        await itemops._fetch_page_html("https://public.example/story")
    assert [r.headers["host"] for r in seen] == ["public.example"]
    # And the guard's refusal reaches the reply-link reader as "unreadable".
    assert await itemops.fetch_page_metadata("http://loopback.example/") == ("", "")


async def test_fetch_page_html_connects_only_to_the_checked_address(monkeypatch, public_dns):
    """The GET goes to the address that was checked, never a fresh lookup:
    the URL carries the address, the name rides in Host (with a non-default
    port) and in TLS SNI, and no environment proxy is used (a proxy would
    resolve the name itself). A refused connect tries the next checked
    address."""
    import httpx
    from ai_news.pipeline import itemops

    import pytest

    public_dns["news.example"] = ["2606:2800:220:1:248:1893:25c8:1946", "93.184.216.34",
                                  "1.2.3.4"]
    public_dns["dead.example"] = ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    built = []
    real_client = httpx.AsyncClient

    def handler(request):
        if request.url.host == "93.184.216.34" or request.headers["host"] == "dead.example":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, text=_HN_PAGE)

    def client(**kw):
        built.append(kw)
        return real_client(**kw)

    seen = _page_transport(monkeypatch, handler)
    monkeypatch.setattr(itemops.httpx, "AsyncClient", client)
    html = await itemops._fetch_page_html("https://news.example:8443/essay?x=1")
    assert _page_quote_text(html)[1] == "The dek the publication actually wrote for this essay."
    assert built[0]["trust_env"] is False
    # IPv4 first, the next checked address after a refused connect; never the name.
    assert [str(r.url) for r in seen] == ["https://93.184.216.34:8443/essay?x=1",
                                          "https://1.2.3.4:8443/essay?x=1"]
    assert {r.headers["host"] for r in seen} == {"news.example:8443"}
    assert {r.extensions["sni_hostname"] for r in seen} == {"news.example"}
    # Every checked address refused: the last refusal is raised, after both
    # were tried (the IPv6 one included).
    seen.clear()
    with pytest.raises(httpx.ConnectError):
        await itemops._fetch_page_html("https://dead.example/essay")
    assert [r.url.host for r in seen] == ["93.184.216.34",
                                          "2606:2800:220:1:248:1893:25c8:1946"]


async def test_fetch_page_html_errors_and_logs_name_the_site_and_the_fetch_is_bounded(
        monkeypatch, public_dns, caplog):
    """The pinning sits below the client, so what callers and the journal see
    names the site, never the pinned address: a refused page's error, and
    httpx's own INFO request line (the web process logs at INFO; /privacy
    says the log keeps no full IP). One wall-clock bound covers the whole
    fetch, so a page that never finishes can't hold the morning's path."""
    import asyncio
    import logging

    import httpx
    import pytest
    from ai_news.pipeline import itemops

    async def handler(request):
        if request.url.path == "/slow":
            await asyncio.sleep(5)
        return httpx.Response(404)

    _page_transport(monkeypatch, handler)
    with caplog.at_level(logging.INFO, logger="httpx"):
        with pytest.raises(httpx.HTTPStatusError) as refused:
            await itemops._fetch_page_html("https://news.example/gone")
    assert "https://news.example/gone" in str(refused.value)
    assert "93.184.216.34" not in str(refused.value)
    logged = [r.getMessage() for r in caplog.records if r.name == "httpx"]
    assert logged and all("news.example" in m and "93.184.216.34" not in m for m in logged)
    monkeypatch.setattr(itemops, "_PAGE_FETCH_TOTAL_TIMEOUT", 0.05)
    with pytest.raises(TimeoutError):
        await itemops._fetch_page_html("https://news.example/slow")


async def test_fetch_page_html_fetches_a_public_ip_literal_as_is(monkeypatch, public_dns):
    """An IP literal is checked by the same rule and fetched unchanged (there
    is no name to pin or to put in SNI); a non-public one never is."""
    import httpx
    import pytest
    from ai_news.pipeline import itemops

    seen = _page_transport(monkeypatch, lambda request: httpx.Response(200, text=_HN_PAGE))
    await itemops._fetch_page_html("http://93.184.216.34/essay")
    # A trailing dot is checked and connected as the same address (a dotted
    # literal isn't numeric to the resolver, which would look it up at connect).
    await itemops._fetch_page_html("http://1.2.3.4./essay")
    assert [str(r.url) for r in seen] == ["http://93.184.216.34/essay", "http://1.2.3.4/essay"]
    assert all("sni_hostname" not in r.extensions for r in seen)
    for url in ("http://100.64.0.1/", "http://[::ffff:10.0.0.1]/", "http://[fd00::1]/",
                "http://127.0.0.1./", "http://[fec0::1]/"):
        with pytest.raises(ValueError):
            await itemops._fetch_page_html(url)
    assert len(seen) == 2


async def test_fetch_page_html_keeps_cookies_by_the_sites_name(monkeypatch, public_dns):
    """A page that sets a cookie and redirects back to itself (a consent or
    cookie check) still reads: cookies are kept by the site's name, not the
    pinned address, so a ``Domain=`` cookie is accepted and comes back on the
    next hop, even when that hop lands on another of the name's addresses."""
    import httpx
    from ai_news.pipeline import itemops

    public_dns["www.news.example"] = ["1.2.3.4"]

    def handler(request):
        if "ok=1" in request.headers.get("cookie", ""):
            return httpx.Response(200, text=_HN_PAGE)
        public_dns["www.news.example"] = ["5.6.7.8"]  # round-robin DNS: the next hop moves
        return httpx.Response(302, headers={
            "set-cookie": "ok=1; Domain=news.example; Path=/", "location": "/essay"})

    seen = _page_transport(monkeypatch, handler)
    html = await itemops._fetch_page_html("https://www.news.example/essay")
    assert _page_quote_text(html)[1] == "The dek the publication actually wrote for this essay."
    assert [(r.url.host, r.headers.get("cookie")) for r in seen] == [
        ("1.2.3.4", None), ("5.6.7.8", "ok=1")]


async def test_fetch_page_html_pins_a_real_connection(monkeypatch, public_dns):
    """Through the real transport (no mock below the guard): the connection
    goes to the checked address and the name travels only in Host. The name
    doesn't resolve anywhere, so a read proves no lookup happened at connect.
    Catches an httpx upgrade that stops honouring the rewritten host."""
    import asyncio

    from ai_news import webhooks
    from ai_news.pipeline import itemops

    heads = []

    async def serve(reader, writer):
        heads.append((await reader.readuntil(b"\r\n\r\n")).decode())
        body = _HN_PAGE.encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                     b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    # The listener is on loopback, so only for this test: admit it as "public".
    monkeypatch.setattr(webhooks, "_is_public", lambda ip: True)
    public_dns["pinned.invalid"] = ["127.0.0.1"]
    try:
        html = await itemops._fetch_page_html(f"http://pinned.invalid:{port}/essay")
    finally:
        server.close()
        await server.wait_closed()
    assert _page_quote_text(html)[1] == "The dek the publication actually wrote for this essay."
    assert len(heads) == 1
    assert heads[0].startswith("GET /essay HTTP/1.1\r\n")
    assert f"\r\nhost: pinned.invalid:{port}\r\n" in heads[0].lower()


async def test_fetch_page_html_follows_public_redirects_and_caps_body(monkeypatch, public_dns):
    """An ordinary public redirect still works, and the body read is capped —
    the meta tags live in <head>, so a huge page can't tax the morning
    critical path."""
    import httpx
    from ai_news.pipeline import itemops

    big_page = _HN_PAGE + "x" * (itemops._PAGE_FETCH_MAX_BYTES * 2)

    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/essays/getting-ai-wrong"})
        return httpx.Response(200, text=big_page)

    seen = _page_transport(monkeypatch, handler)
    html = await itemops._fetch_page_html("https://example.com/old")
    # The relative redirect is joined to the NAME and checked again.
    assert [(r.headers["host"], r.url.path) for r in seen] == [
        ("example.com", "/old"), ("example.com", "/essays/getting-ai-wrong")]
    assert len(html.encode("utf-8", errors="replace")) <= itemops._PAGE_FETCH_MAX_BYTES
    title, description = _page_quote_text(html)
    assert description == "The dek the publication actually wrote for this essay."


async def test_no_linked_page_stops_the_others_or_the_run(session, monkeypatch, public_dns):
    """Whatever one page answers, assembly goes on: the others are quoted, and
    what is stored is text the database takes."""
    import signal
    import zlib

    import httpx

    def gz(data, times=1):
        for _ in range(times):
            c = zlib.compressobj(9, zlib.DEFLATED, 31)
            data = c.compress(data) + c.flush()
        return data

    def page(dek):
        return f'<meta property="og:description" content="{dek}">'.encode()

    html = "text/html; charset="
    answers = {  # host: (content-type, content-encoding, body, the summary it leaves)
        "plain": (html + "utf-8", "", page("Ordinary words, 中文, café 🙂"), "Ordinary words, 中文, café 🙂"),
        "packed": (html + "utf-8", "gzip", gz(page("Ordinary words, packed")), "Ordinary words, packed"),
        "latin": (html + "iso-8859-1", "", page("Café").decode().encode("latin-1"), "Café"),
        "number": (html + "utf-8", "", page("An odd &#" + "9" * 5000 + "; mark"), "An odd \ufffd mark"),
        "nul": (html + "utf-8", "", page("A stray\0 mark"), "A stray mark"),
        "half": (html + "utf-7", "", page("Half +2AA-a pair"), "Half a pair"),
        "twice": (html + "utf-8", "gzip, gzip", gz(page("Never read"), 2), None),
        "slow": (html + "punycode", "", b"a" * (512 * 1024), None),
        "bug": (html + "utf-8", "", page("Our own reader fails on this"), None),
    }
    from ai_news.anomalies import drain_anomalies
    from ai_news.pipeline import itemops

    drain_anomalies()

    def read(html, **kw):
        if "Our own reader" in html:
            raise ZeroDivisionError
        return _page_quote_text(html, **kw)

    monkeypatch.setattr(itemops, "_page_quote_text", read)

    def answer(request):
        assert request.headers["accept-encoding"] == "gzip, deflate"  # what read_capped reads
        kind, coding, body, _ = answers[request.headers["host"].split(".")[0]]

        async def sent():
            yield body
        return httpx.Response(200, headers={"content-type": kind, "content-encoding": coding}, content=sent())

    _page_transport(monkeypatch, answer)
    src = await _add_source(session, key="hn", type_="hackernews")
    items = {name: _hn_item(src, url=f"https://{name}.example/story") for name in answers}
    session.add_all(items.values())
    await session.flush()

    class TooSlow(BaseException):
        """Not an Exception: those are what one page may raise and pass."""

    def too_slow(*_):
        raise TooSlow("5 seconds of processor time on nine small pages")

    before = signal.signal(signal.SIGVTALRM, too_slow)
    signal.setitimer(signal.ITIMER_VIRTUAL, 5)
    try:
        unquotable = await ensure_verbatim_quotes(session, list(items.values()))
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
        signal.signal(signal.SIGVTALRM, before)
    left = {name: item.summary if has_verbatim_quote(item) else None for name, item in items.items()}
    assert left == {name: summary for name, (*_, summary) in answers.items()}
    assert unquotable == {str(items[name].id) for name in ("twice", "slow", "bug")}
    # A page we can't read is an ordinary morning; our own reader failing isn't.
    assert [(n["stage"], n["count"]) for n in drain_anomalies()] == [("quick-takes", 1)]


async def test_news_candidates_see_repaired_text(session, monkeypatch):
    """Advisory routing puts an above-threshold flagged HN item in both pools
    (same rows) — the repair runs BEFORE the candidate snapshots, so the
    editor routes on ONE consistent text: the news line shows the page's own
    title/dek, not the submitter's HN headline + traction line."""
    src = await _add_source(session, key="hn", type_="hackernews")
    item = _hn_item(src)
    session.add(item)
    await session.flush()

    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html",
                        _fake_page(html=_HN_PAGE))
    seen = {}

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, **kwargs):
            seen["news"] = {c.item_id: c for c in candidates}
            seen["quick"] = {c.item_id: c for c in quick_take_candidates}
            return AssembleResult(subject="Digest: x", items=[])

    await assemble_issue(session, provider=_Provider())
    news_line = seen["news"][str(item.id)]
    assert news_line.summary == "The dek the publication actually wrote for this essay."
    assert news_line.title == "Getting AI wrong — a reply"
    assert seen["quick"][str(item.id)].summary == news_line.summary


async def test_no_page_fetch_for_pick_already_in_news_list(session, monkeypatch):
    """A news-pool card pick the placed_urls dedup will drop anyway spends no
    destination-page fetch — the extra-pick repair filters placed/duplicate
    URLs before fetching."""
    src = await _add_source(session, key="hn", type_="hackernews")
    item = _hn_item(src)
    item.quick_take = False  # plain news item — not in the flagged pool
    item.relevance_score = 90
    session.add(item)
    await session.flush()

    fake = _fake_page(html=_HN_PAGE)
    monkeypatch.setattr("ai_news.pipeline.itemops._fetch_page_html", fake)

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, **kwargs):
            return AssembleResult(
                subject="Digest: x",
                items=[AssembledItem(item_id=str(item.id), blurb="story")],
                quick_takes=[AssembledItem(item_id=str(item.id), blurb="")],
            )

    issue = await assemble_issue(session, provider=_Provider())
    assert fake.calls == []          # no wasted third-party fetch
    assert not issue.quick_takes     # news wins


# --- the LW Quick Take repair channel ----------------------------------------

_QT_URL = ("https://www.lesswrong.com/posts/HbkNAyAoa4gCnuzwa/"
           "wei-dai-s-shortform?commentId=FcnjgBzqBxJswa8RM")
_QT_TEXT = "Being accused of charging my hobby horse is not much fun."


def _fake_lw(mapping):
    async def fake(urls):
        fake.calls.append(list(urls))
        return {u: mapping[u] for u in urls if u in mapping}
    fake.calls = []
    return fake


async def test_materialize_lw_comment_replaces_prose_with_take_text(session, monkeypatch):
    """A tipped LW Quick Take (sourceless row, model-prose summary) is repaired
    from the comment's own GraphQL body — the tweet-repair shape (2026-08-23:
    a tipped take had no repair path, so it couldn't be carded safely)."""
    item = Item(url=_QT_URL, title="Wei Dai on LW moderation",
                summary="A take arguing that call-out culture on LW is costly.",
                status=ItemStatus.SCORED, relevance_score=90, quick_take=True,
                maintainer_pick=True, categories={})
    session.add(item)
    await session.flush()

    fake = _fake_lw({_QT_URL: {"text": _QT_TEXT, "author": "Wei Dai"}})
    monkeypatch.setattr("ai_news.enrich.fetch_lw_comment_texts", fake)
    unquotable = await ensure_verbatim_quotes(session, [item])

    assert item.summary == _QT_TEXT
    assert item.author == "Wei Dai"
    assert has_verbatim_quote(item)
    assert str(item.id) not in unquotable
    assert fake.calls == [[_QT_URL]]


async def test_materialize_trusts_shortform_adapter_rows_without_fetching(session, monkeypatch):
    """A lesswrong_shortform-adapter row already holds the take's text
    (adapter contract) — stamped without an API call, like X-adapter rows."""
    src = await _add_source(session, key="lesswrong_quicktakes",
                            type_="lesswrong_shortform")
    item = Item(source_id=src.id, url=_QT_URL, title="take", summary=_QT_TEXT,
                status=ItemStatus.SCORED, relevance_score=50, quick_take=True,
                categories={})
    session.add(item)
    await session.flush()

    fake = _fake_lw({})
    monkeypatch.setattr("ai_news.enrich.fetch_lw_comment_texts", fake)
    await ensure_verbatim_quotes(session, [item])

    assert has_verbatim_quote(item)
    assert item.summary == _QT_TEXT
    assert fake.calls == []


async def test_materialize_lw_fetch_failure_stays_unquotable(session, monkeypatch):
    item = Item(url=_QT_URL, title="take", summary="model prose about it",
                status=ItemStatus.SCORED, relevance_score=90, quick_take=True,
                categories={})
    session.add(item)
    await session.flush()

    fake = _fake_lw({})  # LW API down / comment gone → empty map
    monkeypatch.setattr("ai_news.enrich.fetch_lw_comment_texts", fake)
    unquotable = await ensure_verbatim_quotes(session, [item])

    assert not has_verbatim_quote(item)
    assert item.summary == "model prose about it"
    assert str(item.id) in unquotable


def test_page_quote_text_title_element_fallback_is_opt_in():
    """The reply-link reader (fetch_page_metadata) takes a page's <title> when
    it has no og:title — trimmed of its " | Site" segment — because its
    alternative is a headline that is a raw URL (2026-09-06). The HN repair
    path stays og-only: a submitter's title beats a guessed one."""
    page = "<html><head><title>US, China gear up for AI safety dialogue | Reuters</title></head></html>"
    assert _page_quote_text(page) == ("", "")
    assert _page_quote_text(page, title_fallback=True) == \
        ("US, China gear up for AI safety dialogue", "")
    # " - Site" too; og:title still wins when present.
    assert _page_quote_text("<title>Gemini 3.8 ships - DeepMind Blog</title>",
                            title_fallback=True)[0] == "Gemini 3.8 ships"
    assert _page_quote_text('<meta property="og:title" content="OG"><title>T | S</title>',
                            title_fallback=True)[0] == "OG"
    # A lone site name is not a headline: too short after the trim → keep the whole.
    assert _page_quote_text("<title>T | Site</title>", title_fallback=True)[0] == "T | Site"
    # A spaced hyphen is trimmed only before a site-name-shaped tail.
    assert _page_quote_text("<title>Gemini 3.8 ships - The Verge</title>",
                            title_fallback=True)[0] == "Gemini 3.8 ships"
    assert _page_quote_text("<title>Gemini 3.8 ships - deepmind.google</title>",
                            title_fallback=True)[0] == "Gemini 3.8 ships"
    assert _page_quote_text("<title>OpenAI ships GPT-6 - and everyone reacts</title>",
                            title_fallback=True)[0] == "OpenAI ships GPT-6 - and everyone reacts"
    # Dashes and colons inside a headline are the headline's own.
    assert _page_quote_text("<title>Getting AI wrong — a reply</title>",
                            title_fallback=True)[0] == "Getting AI wrong — a reply"
    assert _page_quote_text("<title>Exclusive: US, China gear up for AI talks | Reuters</title>",
                            title_fallback=True)[0] == "Exclusive: US, China gear up for AI talks"
    assert _page_quote_text("<title>Reuters</title>", title_fallback=True)[0] == "Reuters"


def test_page_quote_text_title_element_ignores_interstitials():
    """A 200-serving challenge / JS-required / paywall page carries a <title>
    that is not the headline. Taking it would clear is_url_titled and hide the
    row from the editors' "supply the real headline" path (#610 review) — so it
    reads as no title, and the row stays URL-titled."""
    for title in (
        "Just a moment...",
        "Attention Required! | Cloudflare",
        "Access denied | reuters.com used Cloudflare to restrict access",
        "Please enable JavaScript to continue - Bloomberg",
        "403 Forbidden",
        "Page not found | The Verge",
        "Subscribe to read | Financial Times",
        "Verify you are human",
    ):
        assert _page_quote_text(f"<title>{title}</title>", title_fallback=True)[0] == "", title
    # A real headline still comes through, trimmed as before.
    assert _page_quote_text("<title>US, China gear up for AI safety dialogue | Reuters</title>",
                            title_fallback=True)[0] == "US, China gear up for AI safety dialogue"


async def test_fetch_page_metadata_uses_the_title_element(monkeypatch):
    from ai_news.pipeline import itemops

    async def fake_html(url):
        return "<html><title>The real headline here | Example News</title></html>"

    monkeypatch.setattr(itemops, "_fetch_page_html", fake_html)
    assert await itemops.fetch_page_metadata("https://example.org/a") == \
        ("The real headline here", "")


async def test_our_own_readers_failure_on_a_reply_link_is_noted(monkeypatch, caplog):
    """A page we can't fetch is ordinary; our own reader failing on one is not."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.pipeline import itemops

    async def unread(url):
        raise httpx.ConnectError("down")

    async def fetched(url):
        return "<html></html>"

    def broken(html, **kw):
        raise ZeroDivisionError

    drain_anomalies()
    monkeypatch.setattr(itemops, "_fetch_page_html", unread)
    assert await itemops.fetch_page_metadata("https://example.org/a") == ("", "")
    assert drain_anomalies() == []

    monkeypatch.setattr(itemops, "_fetch_page_html", fetched)
    monkeypatch.setattr(itemops, "_page_quote_text", broken)
    assert await itemops.fetch_page_metadata("https://example.org/a") == ("", "")
    assert [(n["stage"], n["count"]) for n in drain_anomalies()] == [("revise", 1)]
    assert any(r.exc_info and r.exc_info[0] is ZeroDivisionError for r in caplog.records)


# --- card_quotable: one verdict for the pool line AND the attach guard ----------


SLUG_URL = "https://epoch.ai/publications/how-good-are-the-models-at-real-work"
SLUG_TITLE = "How good are the models at real work"


def test_a_row_with_no_captured_text_is_unquotable():
    """2026-11-19: Epoch's /latest index anchors carry no text, so the html
    adapter titles each row from its URL slug and stores no summary. A card
    for one quoted the slug title as Epoch AI's words. A row whose only text
    is its headline has nothing to quote (the HN-link-post rule, for every
    adapter); the same row with a captured summary stays quotable."""
    from ai_news.pipeline.itemops import has_own_text
    from ai_news.sources.html import _slug_title

    assert _slug_title("/publications/how-good-are-the-models-at-real-work") == SLUG_TITLE
    bare = _mk(SLUG_URL, None)
    bare.title = SLUG_TITLE
    blank = _mk(SLUG_URL, "  \n ")
    blank.title = SLUG_TITLE
    for row in (bare, blank):
        assert not has_own_text(row)
        assert not is_verbatim_quotable(row, "html")
        assert not is_verbatim_quotable(row, "rss")
        assert not card_quotable(row)  # the belt, with no repair verdict passed
    captured = _mk(SLUG_URL, "The report's own first paragraph.")
    assert is_verbatim_quotable(captured, "html") and card_quotable(captured)
    # A Manifold swing's card IS its composed title, and a stamped post's
    # title is the post's own opening: neither needs a summary.
    swing = _mk("https://manifold.markets/m#swing-2026-11-19", None)
    assert is_verbatim_quotable(swing, "manifold") and card_quotable(swing)
    stamped = _mk(TWEET_URL, None, engagement={VERBATIM_QUOTE_KEY: True})
    assert is_verbatim_quotable(stamped, "x") and card_quotable(stamped)


def test_an_hn_text_post_with_no_body_is_unquotable():
    """The HN adapter's summary always ends in our traction line, so a text
    post with an empty ``story_text`` stores that line alone: not blank, but
    none of it is the author's. ``_quote_text`` strips the line and would
    fall back to the title, the shape ``has_own_text`` exists to refuse
    (#1022 review). Built through the adapter's own ``_summary`` so the
    format string and the strip can't drift apart; a post with a body, and a
    non-HN row that merely ends with the phrase, stay quotable."""
    from ai_news.pipeline.itemops import has_own_text
    from ai_news.sources.hackernews import _summary

    thread = "https://news.ycombinator.com/item?id=1"
    hn = {"hn_points": 120, "hn_comments": 45}
    bodyless = _mk(thread, _summary({}, 120, 45), engagement=hn)
    assert bodyless.summary and not has_own_text(bodyless)
    assert not is_verbatim_quotable(bodyless, "hackernews")
    assert not card_quotable(bodyless)

    with_body = _mk(thread, _summary({"story_text": "Real body text"}, 120, 45),
                    engagement=hn)
    assert has_own_text(with_body)
    assert is_verbatim_quotable(with_body, "hackernews") and card_quotable(with_body)

    # Only the HN adapter sets hn_points: a blog row that is nothing but the
    # phrase keeps it as its own captured text.
    other = _mk("https://blog.example/post", _summary({}, 120, 45))
    assert has_own_text(other) and is_verbatim_quotable(other, "rss")


async def test_attach_drops_a_text_less_row_instead_of_quoting_its_slug_title(session):
    """The 2026-11-19 card, end to end: the revise editor moved a slug-titled,
    summary-less html story to a card with an excerpt from the article it had
    read. The excerpt was not in the row (the row holds no text), so "the
    whole post" shipped: the slug title, in quote marks. Now the repair pass
    reports the row unquotable and the attach drops the pick with a note."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.models import Issue

    drain_anomalies()
    src = await _add_source(session, key="epoch_latest", type_="html")
    row = Item(source_id=src.id, url=SLUG_URL, title=SLUG_TITLE, summary=None,
               status=ItemStatus.SCORED, relevance_score=70, categories={})
    session.add(row)
    await session.flush()
    unquotable = await ensure_verbatim_quotes(session, [row])
    assert unquotable == {str(row.id)}

    issue = Issue(run_date=date(2026, 11, 19))
    session.add(issue)
    await session.flush()
    pick = AssembledItem(item_id=str(row.id), blurb="From Epoch AI's report.",
                         excerpt="GPT-6.2 Astra averaged 65% on our tasks.")
    for verdict in (unquotable, frozenset()):  # the repair's verdict, then the belt alone
        _attach_quick_takes(issue, [pick], {str(row.id): row}, set(), unquotable=verdict)
        assert issue.quick_takes is None
        notes = drain_anomalies()
        assert any(n["stage"] == "quick-takes" and "dropped at attach" in n["message"]
                   and str(row.id) in n["message"] for n in notes)


def test_card_quotable_is_the_attach_guards_rule():
    """The assembly prompt's "quotable: no" and the attach step's drop must be
    the same verdict (2026-08-04/05: a card the reviewer asked for twice was
    dropped twice — the pool never said it couldn't ship)."""
    stamped_x = _mk(TWEET_URL, "text", engagement={VERBATIM_QUOTE_KEY: True})
    bare_x = _mk(TWEET_URL, "desc")
    hn_link = _mk("https://article.example/a", "120 points", engagement={"hn_points": 120})
    plain = _mk("https://forum.example/p", "the post's own text")
    assert card_quotable(stamped_x)
    assert not card_quotable(bare_x)  # X status with no verbatim stamp
    assert not card_quotable(plain, unquotable={str(plain.id)})  # the repair's verdict wins
    assert card_quotable(plain)
    # An HN link post is quotable only once the page description is captured.
    assert not card_quotable(hn_link)
    hn_link.engagement = {"hn_points": 120, PAGE_VERBATIM_KEY: True}
    assert card_quotable(hn_link)


async def test_assembly_pool_marks_unquotable_and_the_stub_skips_them(session, monkeypatch):
    """assemble_issue renders the attach guard's verdict on each quick-take
    candidate (AssembleCandidate.quotable), and the stub editor — like the live
    prompt's "never pick it" — spends no pick on an unquotable one."""
    from ai_news.llm.provider import AssembleResult

    scout_src = await _add_source(session)
    rss_src = await _add_source(session, key="feed1", type_="rss")
    fetched = datetime.now(timezone.utc)
    scouted = Item(source_id=scout_src.id, url="https://bsky.app/profile/p/post/1",
                   title="scouted take", summary="A widely shared post argues that…",
                   status=ItemStatus.SCORED, relevance_score=30, quick_take=True,
                   categories={}, fetched_at=fetched)
    feed = Item(source_id=rss_src.id, url="https://forum.example/p", title="feed take",
                summary="the post's own text", status=ItemStatus.SCORED,
                relevance_score=30, quick_take=True, categories={}, fetched_at=fetched)
    # A news candidate, or assemble_issue returns before the pools are built.
    news = Item(source_id=rss_src.id, url="https://lab.example/release", title="A release",
                summary="the announcement", status=ItemStatus.SCORED,
                relevance_score=80, categories={}, fetched_at=fetched)
    session.add_all([scouted, feed, news])
    await session.flush()
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", _fake_fetch({}))
    seen = {}

    class _Peek(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, *,
                           quick_take_candidates=None, **kw):
            seen.update({c.item_id: c.quotable for c in quick_take_candidates or []})
            return await super().assemble(candidates, recent, target, trend_context,
                                          quick_take_candidates=quick_take_candidates, **kw)

    issue = await assemble_issue(session, _Peek(), target=3, retire_covered=False)
    assert seen == {str(scouted.id): False, str(feed.id): True}
    assert [qt["url"] for qt in issue.quick_takes or []] == [feed.url]


async def test_a_flagged_below_threshold_item_may_run_as_a_story(session, monkeypatch):
    """The "routing hint, not a wall" promise made real (#635 review): a
    quick-take-flagged item under the news threshold sits only in the quick
    pool; an editor that runs it in "items" used to lose it to the parser's
    "unknown item id" drop AND assemble_issue's by_id miss. Now it ships as
    the story — and not also as a card (one appearance per item)."""
    from ai_news.llm.provider import AssembledItem, AssembleResult
    from ai_news.llm import provider as prov

    rss_src = await _add_source(session, key="feed1", type_="rss")
    fetched = datetime.now(timezone.utc)
    take = Item(source_id=rss_src.id, url="https://forum.example/deep-take", title="A deep take",
                summary="the post's own long text", status=ItemStatus.SCORED,
                relevance_score=30, quick_take=True, categories={}, fetched_at=fetched)
    news = Item(source_id=rss_src.id, url="https://lab.example/release", title="A release",
                summary="the announcement", status=ItemStatus.SCORED,
                relevance_score=80, categories={}, fetched_at=fetched)
    session.add_all([take, news])
    await session.flush()
    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", _fake_fetch({}))

    class _Promotes(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, *,
                           quick_take_candidates=None, **kw):
            # The live parser path, on the live parser: the editor lists the
            # quick-pool id in "items" and picks it as a card too.
            parsed = {"subject": "Digest: a deep take, a release",
                      "items": [{"item_id": str(take.id), "blurb": "Runs as a story."},
                                {"item_id": str(news.id), "blurb": "The release."}],
                      "quick_takes": [{"item_id": str(take.id), "blurb": ""}]}
            parser = prov.ClaudeProvider.__new__(prov.ClaudeProvider)
            items = prov.ClaudeProvider._parse_assembled_items(
                parser, parsed, candidates, quick_candidates=quick_take_candidates)
            return AssembleResult(
                subject=parsed["subject"], items=items,
                quick_takes=prov._parse_quick_takes(parsed["quick_takes"],
                                                    quick_take_candidates,
                                                    news_candidates=candidates))

    issue = await assemble_issue(session, _Promotes(), target=3, retire_covered=False)
    await session.refresh(take)
    await session.refresh(issue, ["items"])  # async lazy load raises MissingGreenlet
    assert take.issue_id == issue.id and take.status == ItemStatus.INCLUDED
    assert [it.url for it in sorted(issue.items, key=lambda i: i.position)] == [take.url, news.url]
    assert not issue.quick_takes  # placed as a story → never also a card


def test_parser_accepts_quick_pool_ids_and_resolves_shared_urls_to_the_news_id():
    from ai_news.llm import provider as prov
    from ai_news.llm.provider import AssembleCandidate

    parser = prov.ClaudeProvider.__new__(prov.ClaudeProvider)
    news = [AssembleCandidate(item_id="n1", title="t", url="https://a")]
    quick = [AssembleCandidate(item_id="q1", title="q", url="https://q"),
             AssembleCandidate(item_id="q-dup", title="t", url="https://a")]
    parsed = {"items": [{"item_id": "q1", "blurb": "b"},
                        {"item_id": None, "url": "https://a", "blurb": "b2"},
                        {"item_id": "nope", "blurb": "b3"}]}
    stats = {}
    items = prov.ClaudeProvider._parse_assembled_items(
        parser, parsed, news, stats=stats, quick_candidates=quick)
    assert [i.item_id for i in items] == ["q1", "n1"]  # the url resolves to the NEWS id
    assert stats["dropped"] == 1


# --- a long post's card cut to the editor's opening excerpt (retro 2026-10-09) ---

LONG_POST = (
    "Today I call upon the blockchain industry to calmly begin planning for "
    "“bunker mode”. My personal recommendation is to set in motion a "
    "controlled mass migration of assets to fresh addresses.\n\n"
    "Second paragraph with the detail.\nIt spans two lines.\n\n"
    "Third paragraph."
)


def test_excerpt_quote_cuts_at_the_posts_own_opening():
    """The 10-09 ask: "could we just show the first paragraph". The cut keeps
    the author's own characters (curly quotes) even when the editor typed
    straight ones, ignores whitespace, and adds one ellipsis — an editor's own
    trailing "…" / "..." is not doubled."""
    from ai_news.pipeline.assemble import _excerpt_quote

    first = LONG_POST.split("\n\n")[0]
    typed = first.replace("“", '"').replace("”", '"')
    assert _excerpt_quote(LONG_POST, typed) == first + "…"
    assert _excerpt_quote(LONG_POST, typed + " ...") == first + "…"
    assert _excerpt_quote(LONG_POST, typed + "…") == first + "…"
    # A copy that ran the author's line breaks together still matches, and
    # the cut keeps the layout.
    two = LONG_POST.split("\n\n")
    flat = " ".join(" ".join(two[:2]).split())
    assert _excerpt_quote(LONG_POST, flat) == "\n\n".join(two[:2]) + "…"


def test_excerpt_quote_folds_dashes_and_a_mid_string_ellipsis():
    """#769 review: an editor that types "--" or "-" for the post's "—", or
    "..." for its "…" mid-excerpt, still matches; the cut keeps the author's
    own characters (a dash run counts once, and a cut after it keeps it all)."""
    from ai_news.pipeline.assemble import _excerpt_quote

    post = ("The result held… mostly — though not on the hard split.\n\n"
            "Details follow in a long second paragraph.")
    first = post.split("\n\n")[0]
    for typed in ("The result held... mostly -- though not on the hard split.",
                  "The result held... mostly - though not on the hard split.",
                  "The result held … mostly — though not on the hard split."):
        assert _excerpt_quote(post, typed) == first + "…", typed
    assert _excerpt_quote("A -- B and then more", "A -") == "A --…"
    assert _excerpt_quote(post, "The result held, mostly") is None


def test_excerpt_quote_refuses_words_the_post_does_not_contain():
    """A card never quotes words the post doesn't contain: a paraphrase or a
    longer-than-the-post copy is no excerpt (None → the caller ships the whole
    post); nothing left to cut → the whole post."""
    from ai_news.pipeline.assemble import _excerpt_quote

    assert _excerpt_quote(LONG_POST, "The blockchain industry should plan") is None
    assert _excerpt_quote(LONG_POST, "Second paragraph, with the detail.") is None
    assert _excerpt_quote(LONG_POST, "Nothing like this sentence is in the post.") is None
    assert _excerpt_quote(LONG_POST, LONG_POST + " and more") is None
    assert _excerpt_quote(LONG_POST, LONG_POST) == LONG_POST
    assert _excerpt_quote(LONG_POST, "") == LONG_POST
    assert _excerpt_quote(LONG_POST, "…") == LONG_POST
    # A quote already clamped at the cap ("…" at its end) re-cut at its own
    # length stays whole rather than gaining a second ellipsis.
    clamped = LONG_POST[:60].rstrip() + "…"
    assert _excerpt_quote(clamped, clamped) == clamped


def test_excerpt_quote_takes_a_passage_from_anywhere_in_the_post():
    """Retro 2026-10-23: the reviewer picked "Neel Nanda's last paragraph …,
    Andrew's first one, Alex's first three". A middle or closing passage cuts
    with "…" on each side it leaves out; the editor's own marks aren't
    doubled; the author's layout inside the passage is kept."""
    from ai_news.pipeline.assemble import _excerpt_quote

    paras = LONG_POST.split("\n\n")
    middle = paras[1]
    assert _excerpt_quote(LONG_POST, "Second paragraph with the detail. It spans "
                                     "two lines.") == "…" + middle + "…"
    assert _excerpt_quote(LONG_POST, "… " + middle + " …") == "…" + middle + "…"
    assert _excerpt_quote(LONG_POST, "..." + middle) == "…" + middle + "…"
    # The last paragraph runs to the post's end: no closing ellipsis.
    assert _excerpt_quote(LONG_POST, "Third paragraph.") == "…Third paragraph."
    # Two consecutive paragraphs, ending at the post's end.
    assert _excerpt_quote(LONG_POST, middle + " " + paras[2]) == (
        "…" + "\n\n".join(paras[1:]))
    # Re-cutting a card's own cut quote reproduces it (the revise keep path).
    cut = "…" + middle + "…"
    assert _excerpt_quote(LONG_POST, cut) == cut
    assert _excerpt_quote(LONG_POST, "…Third paragraph.") == "…Third paragraph."


def test_excerpt_quote_widens_a_mid_word_match_to_whole_words():
    """#827 review: the find is a substring match, so an excerpt that starts
    or ends inside a word widens to the whole word rather than carding a
    fragment ("…c def g…")."""
    from ai_news.pipeline.assemble import _excerpt_quote

    # Widened back to the post's start, so no leading "…".
    assert _excerpt_quote("abc def ghi jkl", "cd efg") == "abc def ghi…"
    assert _excerpt_quote("abc def ghi jkl", "ef gh") == "…def ghi…"
    assert _excerpt_quote(LONG_POST, "econd paragraph with the detail. It spans "
                                     "two lin") == "…" + LONG_POST.split("\n\n")[1] + "…"


def test_excerpt_quote_takes_the_first_copy_of_a_repeated_passage():
    """#827 review: a passage the post repeats resolves to its first
    occurrence (accepted: either copy is the post's own words)."""
    from ai_news.pipeline.assemble import _excerpt_quote

    post = "Thanks for reading.\n\nThe finding.\n\nThanks for reading.\n\nP.S. more."
    assert _excerpt_quote(post, "Thanks for reading.") == "Thanks for reading.…"


def test_excerpt_quote_on_a_clamped_quote_keeps_the_closing_ellipsis():
    """#827 review: a quote clamped at QUICK_TAKE_QUOTE_MAX_CHARS ends in
    _clamp_quote's "…". A passage that runs to the clamp still closes with
    "…" — the post goes on — and the opening of a clamped post is no cut."""
    from ai_news import config
    from ai_news.pipeline.assemble import _clamp_quote, _excerpt_quote

    # Past the clamp whatever its default (7 characters a word).
    long_ = LONG_POST + "\n\n" + " ".join(
        ["filler"] * (config.QUICK_TAKE_QUOTE_MAX_CHARS // 7 + 50))
    clamped = _clamp_quote(long_)
    assert clamped.endswith("…") and len(clamped) < len(long_)
    last_shown = clamped.rsplit("\n\n", 1)[1].rstrip("…")
    got = _excerpt_quote(clamped, last_shown)
    assert got.startswith("…") and got.endswith("…") and not got.endswith("……")
    assert got == "…" + last_shown + "…"
    # The whole clamped quote, or its opening run to the clamp, stays as is.
    assert _excerpt_quote(clamped, clamped) == clamped
    assert _excerpt_quote(clamped, clamped.rstrip("…")) == clamped


async def test_attach_cuts_a_card_to_its_excerpt_and_ships_whole_on_a_mismatch(session):
    """The pick's excerpt reaches the snapshot; a wrong one ships the whole
    post and says so on the anomaly ledger (the reviewer sees why the card
    wasn't shortened)."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.models import Issue

    drain_anomalies()
    cut = _mk("https://forum.example/long", LONG_POST)
    wrong = _mk("https://forum.example/long2", LONG_POST)
    session.add_all([cut, wrong])
    await session.flush()
    issue = Issue(run_date=date(2026, 10, 9))
    session.add(issue)
    await session.flush()
    _attach_quick_takes(
        issue,
        [AssembledItem(item_id=str(cut.id), blurb="", excerpt=LONG_POST.split("\n\n")[0]),
         AssembledItem(item_id=str(wrong.id), blurb="", excerpt="Not how it starts")],
        {str(it.id): it for it in (cut, wrong)},
        set(),
    )
    assert issue.quick_takes[0]["quote"] == LONG_POST.split("\n\n")[0] + "…"
    assert issue.quick_takes[1]["quote"] == LONG_POST
    notes = drain_anomalies()
    assert any(n["stage"] == "quick-takes" and "excerpt" in n["message"]
               and str(wrong.id) in n["message"] for n in notes)


async def test_attach_ships_whole_when_the_excerpt_keeps_too_little(session):
    """#769 review: a one-word excerpt matches every post that starts with it
    and would card "Today…"; under _EXCERPT_MIN_CHARS the whole post ships,
    with an anomaly that says why. A short post quoted whole is untouched."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.models import Issue
    from ai_news.pipeline.assemble import _EXCERPT_MIN_CHARS

    drain_anomalies()
    long_ = _mk("https://forum.example/stub", LONG_POST)
    short = _mk("https://forum.example/short", "Short and whole.")
    session.add_all([long_, short])
    await session.flush()
    issue = Issue(run_date=date(2026, 10, 9))
    session.add(issue)
    await session.flush()
    _attach_quick_takes(
        issue,
        [AssembledItem(item_id=str(long_.id), blurb="", excerpt="Today"),
         AssembledItem(item_id=str(short.id), blurb="", excerpt="Short and whole.")],
        {str(it.id): it for it in (long_, short)},
        set(),
    )
    assert issue.quick_takes[0]["quote"] == LONG_POST
    assert issue.quick_takes[1]["quote"] == "Short and whole."
    notes = [n for n in drain_anomalies() if n["stage"] == "quick-takes"]
    assert len(notes) == 1
    assert f"under {_EXCERPT_MIN_CHARS} characters" in notes[0]["message"]
    assert str(long_.id) in notes[0]["message"]


async def test_attach_measures_a_cut_without_its_ellipses(session):
    """#827 review: the floor counts the kept words, not the "…" marks — a
    short closing passage ("…Third paragraph.") ships the whole post, while a
    middle passage over the floor is kept with "…" on both sides."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.models import Issue
    from ai_news.pipeline.assemble import _EXCERPT_MIN_CHARS

    drain_anomalies()
    tail = _mk("https://forum.example/tail", LONG_POST)
    mid = _mk("https://forum.example/mid", LONG_POST)
    session.add_all([tail, mid])
    await session.flush()
    issue = Issue(run_date=date(2026, 10, 23))
    session.add(issue)
    await session.flush()
    middle = LONG_POST.split("\n\n")[1]
    assert len("Third paragraph.") < _EXCERPT_MIN_CHARS <= len(middle)
    _attach_quick_takes(
        issue,
        [AssembledItem(item_id=str(tail.id), blurb="", excerpt="…Third paragraph."),
         AssembledItem(item_id=str(mid.id), blurb="", excerpt=middle)],
        {str(it.id): it for it in (tail, mid)},
        set(),
    )
    assert issue.quick_takes[0]["quote"] == LONG_POST
    assert issue.quick_takes[1]["quote"] == "…" + middle + "…"
    notes = [n for n in drain_anomalies() if n["stage"] == "quick-takes"]
    assert len(notes) == 1 and str(tail.id) in notes[0]["message"]


def test_parse_quick_takes_carries_the_excerpt():
    from ai_news.llm.provider import AssembleCandidate, _parse_quick_takes

    quick = [AssembleCandidate(item_id=i, title="t", url="u", summary="s",
                               source_name="", relevance_score=50,
                               relevance_reason="") for i in ("q1", "q2", "q3")]
    raw = [{"item_id": "q1", "excerpt": "  Opening words.  "},
           {"item_id": "q2", "excerpt": ""}, {"item_id": "q3", "excerpt": 7}]
    got = _parse_quick_takes(raw, quick)
    assert [p.excerpt for p in got] == ["Opening words.", None, None]
