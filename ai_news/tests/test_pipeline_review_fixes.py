"""Defects an independent review found in the 2026-11-11 /improve pass.

Each section pins one of them: a fallback subject that could say something its
headline did not, an X cap note that was untrue on an account's first read, a
real headline on a post URL hidden from the editor, post-page spellings that
kept a share parameter, and a second day's Manifold swing tagged as the story
we already ran.
"""

from __future__ import annotations

import pytest


# --- 1. a cut fallback subject is always marked as cut -----------------------

_EU = ("OpenAI will not release its o5 reasoning model in the EU, UK, or "
       "Switzerland until regulators approve a new safety case, executives say")
_ALPHAFOLD = ("DeepMind says AlphaFold 4 does not reliably predict antibody "
              "binding — yet early users report strong results on the targets "
              "they care about most")
_SENATE = ("Senate committee advances AI liability bill that would exempt "
           "open-source developers, small labs, and academic researchers from "
           "the strictest duties")


def _body(subject: str) -> str:
    assert subject.startswith("Digest: ")
    return subject[len("Digest: "):]


@pytest.mark.parametrize("headline", [_EU, _ALPHAFOLD, _SENATE])
def test_fallback_subject_marks_every_cut(headline):
    """A cut with no "…" reads as the whole headline: "… will not release its
    o5 reasoning model in the EU, UK" is a claim the headline never made."""
    from ai_news.llm.provider import _SUBJECT_BODY_MAX, grounded_subject

    body = _body(grounded_subject([headline, "Second story"]))
    assert len(body) <= _SUBJECT_BODY_MAX
    assert body.endswith("…")
    assert headline.startswith(body[:-1])


def test_fallback_subject_does_not_treat_a_comma_as_a_clause_end():
    from ai_news.llm.provider import grounded_subject

    # A comma separates list members as often as clauses, so the cut runs on
    # to the last whole word that fits. This went out as "… in the EU, UK".
    assert _body(grounded_subject([_EU])) == (
        "OpenAI will not release its o5 reasoning model in the EU, UK, or "
        "Switzerland until regulators approve a new…"
    )
    # A word cut can still land inside a list (the next word is "and", which
    # no cut ends on); the mark is what keeps that honest.
    assert _body(grounded_subject([_SENATE])) == (
        "Senate committee advances AI liability bill that would exempt "
        "open-source developers, small labs…"
    )


def test_fallback_subject_clause_cut_keeps_its_stop_and_adds_the_mark():
    from ai_news.llm.provider import grounded_subject

    assert _body(grounded_subject([_ALPHAFOLD])) == (
        "DeepMind says AlphaFold 4 does not reliably predict antibody binding…"
    )
    question = ("Is the new Frontier Model Forum safety standard binding on its "
                "members? Three of them say it is not and one has already "
                "shipped a model outside it")
    assert _body(grounded_subject([question])) == (
        "Is the new Frontier Model Forum safety standard binding on its members?…"
    )


def test_fallback_subject_word_cut_leaves_a_real_headline():
    """The 40-character minimum guarded the clause cut only: a short opening
    before one very long token went out as "Digest: Report…"."""
    from ai_news.llm.provider import (
        _SUBJECT_BODY_MAX, _SUBJECT_CLAUSE_MIN, grounded_subject,
    )

    title = "Report: " + "a" * 120 + " tail"
    body = _body(grounded_subject([title]))
    assert body.endswith("…") and title.startswith(body[:-1])
    assert _SUBJECT_CLAUSE_MIN <= len(body) <= _SUBJECT_BODY_MAX

    # Function words stripped back past the minimum: same rule.
    wordy = "Why it is that " + "b" * 120
    body = _body(grounded_subject([wordy]))
    assert body.endswith("…") and wordy.startswith(body[:-1])
    assert _SUBJECT_CLAUSE_MIN <= len(body) <= _SUBJECT_BODY_MAX


def test_fallback_subject_that_fits_is_never_marked():
    from ai_news.llm.provider import _SUBJECT_BODY_MAX, grounded_subject

    exact = "x" * _SUBJECT_BODY_MAX
    assert grounded_subject([exact]) == f"Digest: {exact}"
    assert grounded_subject(["Lead, with a comma", "Second"]) == (
        "Digest: Lead, with a comma, Second"
    )


# --- 2. the X cap note is not filed on an account's first read ---------------


class _XSource:
    """The parts of a Source row ingest and the X adapter read."""

    type = "x"

    def __init__(self, handle: str):
        self.key = f"x_{handle.lower()}"
        self.config = {"handle": handle, "user_id": "1"}


def _busy_x_account(monkeypatch, total: int = 250) -> None:
    """Serve ``total`` posts from the last few hours, newest first, paged like
    the real API, to every account the X adapter asks for."""
    from datetime import datetime, timedelta, timezone

    import httpx

    from ai_news import config
    from ai_news.sources import x as x_mod

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    monkeypatch.setattr(config, "X_MAX_TWEETS_PER_ACCOUNT", 100, raising=False)
    now = datetime.now(timezone.utc)
    posts = [
        {"id": str(1_900_000_000_000_000_000 + (total - n)), "text": f"post {n}",
         "created_at": (now - timedelta(minutes=n + 1)).strftime("%Y-%m-%dT%H:%M:%SZ")}
        for n in range(total)
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        start = int(params.get("pagination_token") or 0)
        end = start + int(params["max_results"])
        meta = {"next_token": str(end)} if end < total else {}
        return httpx.Response(200, json={"data": posts[start:end], "meta": meta})

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real(*args, **kwargs)

    monkeypatch.setattr(x_mod.httpx, "AsyncClient", factory)


def _ingest_module():
    # ``ai_news.pipeline.ingest`` the attribute is the function; this is the
    # module, for its ``_fetch_source``.
    import importlib

    return importlib.import_module("ai_news.pipeline.ingest")


def _cursor(days_ago: float):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    return SimpleNamespace(
        last_seen_at=datetime.now(timezone.utc) - timedelta(days=days_ago)
    )


async def test_x_first_read_through_ingest_files_no_cap_note(monkeypatch):
    """ingest never passes ``since=None``: a source with no cursor is read
    from now - FIRST_RUN_LOOKBACK_DAYS. A newly seeded busy account was told
    "more than 100 posts since the last run" when there was no last run."""
    from types import SimpleNamespace

    from ai_news.anomalies import drain_anomalies
    ingest = _ingest_module()

    _busy_x_account(monkeypatch)
    drain_anomalies()

    for cursor in (None, SimpleNamespace(last_seen_at=None)):
        _, items = await ingest._fetch_source(_XSource("NewlySeeded"), cursor)
        assert len(items) == 100
        assert drain_anomalies() == []


async def test_x_later_read_through_ingest_still_files_the_cap_note(monkeypatch):
    """The carve-out is the first read only, and does not outlive it."""
    from ai_news.anomalies import drain_anomalies
    ingest = _ingest_module()

    _busy_x_account(monkeypatch)
    drain_anomalies()

    await ingest._fetch_source(_XSource("NewlySeeded"), None)
    _, items = await ingest._fetch_source(_XSource("Regular"), _cursor(1))

    assert len(items) == 100
    notes = drain_anomalies()
    assert [n["stage"] for n in notes] == ["x"]
    assert "@Regular" in notes[0]["message"]


async def test_x_first_read_flag_is_per_source_when_reads_overlap(monkeypatch):
    """ingest reads its sources concurrently: one account's first read must
    not silence another's capped read, nor the reverse."""
    import asyncio

    from ai_news.anomalies import drain_anomalies
    ingest = _ingest_module()

    _busy_x_account(monkeypatch)
    drain_anomalies()

    await asyncio.gather(
        ingest._fetch_source(_XSource("FirstA"), None),
        ingest._fetch_source(_XSource("Regular"), _cursor(1)),
        ingest._fetch_source(_XSource("FirstB"), None),
    )

    messages = [n["message"] for n in drain_anomalies()]
    assert len(messages) == 1 and "@Regular" in messages[0]


# --- 3. a real headline on a post URL is the row's headline ------------------

_STATUS_URL = "https://x.com/DarioAmodei/status/2119000000000000777"
_ARTICLE_TITLE = "The Adolescence of Technology"
_ARTICLE_BODY = "Humanity is about to be handed almost unimaginable power. " * 6
_LW_COMMENT_URL = ("https://www.lesswrong.com/posts/abc123/someones-shortform"
                   "?commentId=Qr5tKx9aBcDeFgHiJ")


def _post_row(url, title, summary=None, **kw):
    from ai_news.models import Item, ItemStatus

    return Item(url=url, title=title, summary=summary, status=ItemStatus.SCORED,
                categories={}, **kw)


def _status_ctx(**kw):
    from ai_news.sources.x import StatusContext

    base = dict(handle="DarioAmodei", name="Dario Amodei", created_at=None,
                text="", thread_texts=[], metrics={}, url=_STATUS_URL)
    return StatusContext(**{**base, **kw})


def _adapter_tweet_row(text: str):
    """A row exactly as the X timeline adapter titles and stores a post."""
    from ai_news.sources.x import parse_tweets

    (raw,) = parse_tweets({"data": [{"id": "2119000000000000777", "text": text}]},
                          "DarioAmodei")
    return _post_row(raw.url, raw.title, raw.summary)


@pytest.mark.parametrize(
    "text",
    [
        "We're releasing Gemini 4 today.",
        "A long first-person post. " * 20,                 # cut at 200 with "…"
        "First paragraph of the post.\n\nSecond paragraph, further down.",
        "https://t.co/abcdefghij",                          # a link is no headline
    ],
)
def test_an_adapter_titled_post_still_needs_a_headline(text):
    from ai_news.pipeline.assemble import needs_headline

    assert needs_headline(_adapter_tweet_row(text)) is True


def test_a_lesswrong_take_titled_by_its_excerpt_still_needs_a_headline():
    from ai_news.pipeline.assemble import needs_headline
    from ai_news.sources.lesswrong_shortform import _excerpt, take_text

    take = take_text("I think the standard story is wrong, for three reasons:\n"
                     "1. it assumes a single lab\n2. it ignores compute\n" + "x " * 200)
    row = _post_row(_LW_COMMENT_URL, _excerpt(" ".join(take.split())), take)
    assert row.title.endswith("…") and needs_headline(row) is True


def test_a_reply_linked_thread_is_titled_by_its_first_post_and_needs_a_headline():
    """The title is the whole first post and the summary runs on into the
    self-thread: still the post's opening words, not a headline."""
    from ai_news.pipeline.assemble import needs_headline

    ctx = _status_ctx(text="We ran the eval again.",
                      thread_texts=["The gap closed.", "Details in the paper."])
    assert needs_headline(_post_row(_STATUS_URL, ctx.headline, ctx.own_text())) is True


@pytest.mark.parametrize(
    "title, summary",
    [
        # The reviewer's repro: an Article's title on a status URL.
        (_ARTICLE_TITLE, None),
        # An Article announced with words of its own: the text opens with them.
        (_ARTICLE_TITLE, f"New essay, out today.\n\n{_ARTICLE_TITLE}\n\n{_ARTICLE_BODY}"),
        # A scout / roundup / tip row: a written headline over a description…
        ("Anthropic CEO publishes essay on AI's risks",
         "Dario Amodei published a long essay arguing that…"),
        # …and the same row once the quote repair stored the post's real text.
        ("Anthropic CEO publishes essay on AI's risks",
         "I wrote something new. https://t.co/abcdefghij"),
    ],
)
def test_a_real_headline_on_a_post_url_is_left_alone(title, summary):
    from ai_news.llm import prompts
    from ai_news.pipeline.assemble import needs_headline

    row = _post_row(_STATUS_URL, title, summary)
    assert needs_headline(row) is False
    # …so the assembly editor is shown the headline, not "(unknown — …)".
    entry = {"title": row.title, "url": row.url, "url_titled": needs_headline(row)}
    field = prompts._title_field(entry)
    assert not field.startswith("(unknown") and row.title[:20] in field


async def test_a_reply_linked_x_article_keeps_its_title_through_assembly(session):
    """The path end to end: the reviewer links a post that publishes an X
    Article (its own text is only a link, so the stored text OPENS with the
    Article's title), it is not placed that day, and it is next morning's
    news candidate. Its title was hidden from the editor behind "(unknown —
    this is a post …)" and overwritten with the editor's own."""
    from sqlalchemy import select

    from ai_news.llm.provider import AssembledItem, AssembleResult, StubProvider
    from ai_news.models import Item, ItemStatus
    from ai_news.pipeline import review
    from ai_news.pipeline.assemble import assemble_issue, needs_headline

    ctx = _status_ctx(text="https://t.co/abcdefghij",
                      article_title=_ARTICLE_TITLE, article_text=_ARTICLE_BODY)
    assert ctx.own_text().startswith(_ARTICLE_TITLE)  # why the title alone can't tell
    item = await review._store_reply_post(session, _STATUS_URL, ctx, StubProvider())
    assert item.title == _ARTICLE_TITLE
    assert needs_headline(item) is False

    item.status, item.relevance_score = ItemStatus.SCORED, 95
    session.add(_post_row("http://x/a", "Real headline", relevance_score=80))
    await session.flush()

    class _TitlingProvider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, **kwargs):
            by_url = {c.url: c for c in candidates}
            assert not by_url[_STATUS_URL].url_titled
            return AssembleResult(subject="Digest: a, b", items=[
                AssembledItem(item_id=by_url[_STATUS_URL].item_id, blurb="a",
                              title="Model writes its own headline"),
                AssembledItem(item_id=by_url["http://x/a"].item_id, blurb="b"),
            ])

    issue = await assemble_issue(session, provider=_TitlingProvider())
    titles = {it.url: it.title for it in
              (await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars()}
    assert titles == {_STATUS_URL: _ARTICLE_TITLE, "http://x/a": "Real headline"}


async def test_a_reply_linked_plain_post_is_not_stamped_as_an_article(session):
    from ai_news.llm.provider import StubProvider
    from ai_news.pipeline import review
    from ai_news.pipeline.assemble import needs_headline

    ctx = _status_ctx(text="We ran the eval again.", thread_texts=["The gap closed."])
    item = await review._store_reply_post(session, _STATUS_URL, ctx, StubProvider())
    assert needs_headline(item) is True

    # A row we already held keeps its stored title when the reviewer links it
    # (never mutated), so an Article lookup must not vouch for that title.
    held = _adapter_tweet_row("https://t.co/abcdefghij")
    held.url = "https://x.com/DarioAmodei/status/2119000000000000888"
    session.add(held)
    await session.flush()
    article = _status_ctx(text="https://t.co/abcdefghij", url=held.url,
                          article_title=_ARTICLE_TITLE, article_text=_ARTICLE_BODY)
    same = await review._store_reply_post(session, held.url, article, StubProvider())
    assert same is held and same.title == "https://t.co/abcdefghij"
    assert needs_headline(same) is True


# --- 4. every spelling of an X post page sheds its whole query ---------------


@pytest.mark.parametrize(
    "url, clean",
    [
        # Spellings the adapter reads as the same post (x.parse_status_url)
        # that kept an unknown share parameter.
        ("https://x.com/i/web/status/123?a=tok", "https://x.com/i/web/status/123"),
        ("https://x.com/i/status/123?a=tok", "https://x.com/i/status/123"),
        ("https://mobile.twitter.com/sama/status/123?a=tok",
         "https://mobile.twitter.com/sama/status/123"),
        ("https://mobile.x.com/sama/status/123?a=tok&s=1",
         "https://mobile.x.com/sama/status/123"),
        ("https://x.com/sama/status/123/photo/1?a=tok&s=20",
         "https://x.com/sama/status/123/photo/1"),
        ("https://x.com/sama/statuses/123?a=tok", "https://x.com/sama/statuses/123"),
        ("https://x.com/i/web/status/123?a=tok#frag", "https://x.com/i/web/status/123#frag"),
        # Forms that already stripped, and must keep doing so.
        ("https://x.com/sama/status/123?a=tok", "https://x.com/sama/status/123"),
        ("https://www.twitter.com/sama/status/123/?ref_src=twsrc",
         "https://www.twitter.com/sama/status/123/"),
        ("https://X.COM/Sama/status/123?a=tok", "https://X.COM/Sama/status/123"),
        ("https://x.com:443/sama/status/123?a=tok", "https://x.com:443/sama/status/123"),
        ("http://user@x.com/sama/status/123?a=tok", "http://user@x.com/sama/status/123"),
    ],
)
def test_every_spelling_of_an_x_post_page_sheds_its_whole_query(url, clean):
    from ai_news.pipeline.assemble import coverage_key
    from ai_news.sources.base import strip_tracking_params

    assert strip_tracking_params(url) == clean
    # With and without the share parameter: one page.
    assert coverage_key(url) == coverage_key(clean)


@pytest.mark.parametrize(
    "url",
    [
        # Hosts that merely END in "x.com", with a post-shaped path.
        "https://netflix.com/a/status/123?id=5",
        "https://www.netflix.com/a/status/123?id=5",
        "https://wix.com/site/status/123?ref=abc",
        "https://fedex.com/x/status/99?track=1",
        "https://notx.com/a/status/1?a=2",
        "https://mobile.netflix.com/a/status/123?id=5",
        # x.com inside another host's name, path or query.
        "https://x.com.example.org/a/status/1?a=2",
        "https://example.org/x.com/a/status/1?a=2",
        "https://example.org/r?to=https://x.com/a/status/1&a=2",
        # No scheme: not a URL we can place on a host.
        "x.com/sama/status/123?a=tok",
        # x.com pages that are not a post: their query is theirs.
        "https://x.com/search?q=ai&src=typed",
        "https://x.com/sama?lang=en",
        "https://x.com/i/article/123?a=1",
        "https://x.com//status/123?a=tok",
    ],
)
def test_lookalike_hosts_and_other_x_pages_keep_their_query(url):
    from ai_news.sources.base import strip_tracking_params

    assert strip_tracking_params(url) == url


def test_the_strip_and_the_adapter_share_one_post_page_recogniser():
    from ai_news.sources import base, x

    assert x.parse_status_url is base.parse_status_url


# --- 5. the next day's swing of a market is not "the story we already ran" ---

_SWING_MON = "https://manifold.markets/u/agi-by-2030#swing-2026-11-09"
_SWING_TUE = "https://manifold.markets/u/agi-by-2030#swing-2026-11-10"
_MARKET = "https://manifold.markets/u/agi-by-2030"


async def _sent_edition(session, run_date, stories):
    """A SENT edition whose stories are ``(url, title, blurb, blurb_spans)``."""
    from datetime import datetime, timezone

    from ai_news.models import Issue, IssueStatus, Item, ItemStatus

    issue = Issue(run_date=run_date, status=IssueStatus.SENT, subject="Digest: x",
                  item_count=len(stories), sent_at=datetime.now(timezone.utc))
    session.add(issue)
    await session.flush()
    for pos, (url, title, blurb, spans) in enumerate(stories):
        session.add(Item(url=url, title=title, status=ItemStatus.INCLUDED,
                         issue_id=issue.id, position=pos, relevance_score=90,
                         categories={}, blurb=blurb, blurb_spans=spans))
    await session.flush()
    return issue


async def test_the_next_days_swing_is_not_seen_as_the_story_we_ran(session):
    """Monday's swing of a market ran as a story. Tuesday's swing is a new
    item at its own URL, but ``coverage_key`` drops the fragment, so it was
    tagged ``seen: ran as our story of Monday`` — which the editor is told to
    list as already covered, and that retires it."""
    from datetime import date

    from ai_news.pipeline import assemble as A

    await _sent_edition(session, date(2026, 11, 9), [
        (_SWING_MON, "AGI by 2030? 20% → 35%", "The market moved.", None),
    ])
    index = await A.appearance_index(session)

    assert A.seen_payload(index, _SWING_TUE) is None
    assert A.appearance_of(index, _SWING_TUE) is None
    # Another answer's swing of the same market on the same day: also its own page.
    assert A.seen_payload(index, _SWING_MON + "-answerB") is None
    # The swing that ran is still itself.
    assert A.seen_payload(index, _SWING_MON) == {
        "kind": "story", "title": "AGI by 2030? 20% → 35%", "date": "2026-11-09",
    }


async def test_the_assembly_editor_gets_no_seen_line_for_the_next_days_swing(session):
    from datetime import date

    from ai_news.llm.provider import AssembledItem, AssembleResult, StubProvider
    from ai_news.models import Item, ItemStatus
    from ai_news.pipeline.assemble import assemble_issue

    await _sent_edition(session, date(2026, 11, 9), [
        (_SWING_MON, "AGI by 2030? 20% → 35%", "The market moved.", None),
        ("https://lab.example/report", "A report", "A report.", None),
    ])
    session.add(Item(url=_SWING_TUE, title="AGI by 2030? 35% → 50%",
                     status=ItemStatus.SCORED, relevance_score=90, categories={}))
    session.add(Item(url="https://www.lab.example/report/", title="The report again",
                     status=ItemStatus.SCORED, relevance_score=80, categories={}))
    await session.flush()
    seen = {}

    class _Recorder(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, **kwargs):
            seen.update({c.url: c.seen for c in candidates})
            return AssembleResult(subject="Digest: a", items=[
                AssembledItem(item_id=c.item_id, blurb="b")
                for c in candidates if c.url == _SWING_TUE
            ])

    await assemble_issue(session, provider=_Recorder())

    assert seen[_SWING_TUE] is None
    # The rule for every other page is untouched: another spelling of a story
    # we ran is still that story.
    assert seen["https://www.lab.example/report/"]["kind"] == "story"


async def test_only_swing_urls_changed_in_the_appearance_index(session):
    """Everything that is not a swing URL keys exactly as before: both keys,
    so ``www.``, a trailing slash, arXiv variants and a re-spelled tweet all
    still match, for a story's page and for an inline link."""
    from datetime import date

    from ai_news.pipeline import assemble as A

    blurb = "Anthropic published its numbers."
    spans = [{"t": "Anthropic published", "u": "https://www.anthropic.com/research/x/"},
             {"t": " its numbers."}]
    await _sent_edition(session, date(2026, 11, 9), [
        ("https://arxiv.org/abs/2611.01234", "A paper", blurb, spans),
        ("https://twitter.com/sama/status/123", "A post", "A post.", None),
        (_MARKET, "The market's own page", "A market.", None),
    ])
    index = await A.appearance_index(session)

    def kind(url):
        a = A.appearance_of(index, url)
        return a.kind if a else None

    assert kind("https://arxiv.org/pdf/2611.01234v2") == "story"
    assert kind("https://x.com/sama/status/123?s=20") == "story"
    assert kind("https://mobile.x.com/i/web/status/123") == "story"
    assert kind("https://anthropic.com/research/x") == "story_link"
    assert kind(_MARKET + "/") == "story"
    assert kind("https://example.com/never-seen") is None
    # Stated, not hidden: a swing no longer matches its market's plain page
    # either (the fragment is the page), in this direction or the other.
    assert kind(_SWING_TUE) is None
