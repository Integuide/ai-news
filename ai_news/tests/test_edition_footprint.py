"""What did an edition publish? One walker (``assemble.edition_pages``), one
page identity (``assemble.page_keys``), and the readers built on them.

The drift this file pins (2026-11-11): one SENT edition ran a paper as an In
Case You Missed It entry (``arxiv.org/abs/…``) and a launch as a Notable AI
Releases line (``https://www.lab.com/blog/model-x/``). The pool rows for the
same two pages were spelled ``arxiv.org/pdf/…v2`` and
``https://lab.com/blog/model-x``. The pool filter and the send-time sweep
knew both had run; the selection audit called both rows cards, and the next
day's editor was told both were "DROPPED IN REVIEW … did NOT ship".
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from ai_news import config
from ai_news.editorial_memory import build_reviewer_rejections_context
from ai_news.models import Issue, IssueStatus, Item, ItemStatus
from ai_news.pipeline import assemble
from ai_news.pipeline.assemble import (
    CARD,
    ICYMI,
    RELEASE,
    SNAPSHOT_KINDS,
    STORY,
    edition_footprint,
    edition_pages,
    page_keys,
    page_kind,
)
from ai_news.selection_audit import build_selection_audit

NOW = datetime(2026, 11, 10, 22, 0, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=5)  # inside the audit window, past the candidate window

ICYMI_ENTRY = "https://arxiv.org/abs/2602.01234"
ROW_PAPER = "https://arxiv.org/pdf/2602.01234v2"
RELEASE_ENTRY = "https://www.lab.com/blog/model-x/"
ROW_RELEASE = "https://lab.com/blog/model-x"
SWING_MON = "https://manifold.markets/u/agi-by-2030#swing-2026-11-09"
SWING_TUE = "https://manifold.markets/u/agi-by-2030#swing-2026-11-10"


def _sent(session, run_date: date, **kw) -> Issue:
    issue = Issue(run_date=run_date, status=IssueStatus.SENT, subject="Digest: x",
                  sent_at=NOW, **kw)
    session.add(issue)
    return issue


def _row(session, url: str, *, status=ItemStatus.SCORED, score=85, **kw) -> Item:
    it = Item(url=url, title=url, status=status, relevance_score=score,
              fetched_at=kw.pop("fetched_at", OLD), categories={}, **kw)
    session.add(it)
    return it


def _edition(**kw) -> Issue:
    """An unsaved edition: the walker reads attributes, not the database."""
    return Issue(run_date=date(2026, 11, 9), status=IssueStatus.SENT, **kw)


# --- page_keys: one page identity ------------------------------------------------


def _same_page(a: str, b: str) -> bool:
    return bool(page_keys(a) & page_keys(b))


def test_page_keys_fold_the_spellings_of_one_page():
    assert _same_page(ICYMI_ENTRY, ROW_PAPER)
    assert _same_page(RELEASE_ENTRY, ROW_RELEASE)
    assert _same_page("https://x.com/someone/status/123?s=20",
                      "https://twitter.com/i/web/status/123")
    assert _same_page("https://lab.com/post?utm_source=feed", "https://lab.com/post")


def test_page_keys_keep_different_pages_apart():
    assert not _same_page("https://lab.com/blog/model-x", "https://lab.com/blog/model-y")
    # The query string is the page (a ?v= video, an ?id= thread).
    assert not _same_page("https://news.ycombinator.com/item?id=1",
                          "https://news.ycombinator.com/item?id=2")
    assert not _same_page("https://x.com/someone/status/123",
                          "https://x.com/someone/status/124")
    assert page_keys("") == page_keys(None) == page_keys("   ") == frozenset()


def test_a_manifold_swing_is_its_own_page():
    """One market is a new item each day it swings; coverage_key alone would
    fold the fragment away and make every swing the market's page."""
    assert page_keys(SWING_MON) == {SWING_MON}
    assert not _same_page(SWING_MON, SWING_TUE)
    assert not _same_page(SWING_MON, "https://manifold.markets/u/agi-by-2030")
    assert _same_page(SWING_MON, SWING_MON)


# --- edition_pages / edition_footprint: one walker, a test per kind ---------------


def test_walker_story():
    lead = Item(url="https://www.lab.com/blog/launch/", title="Launch")
    blank = Item(url="", title="no url")
    issue = _edition()

    assert edition_pages(issue, [lead, blank]) == [(STORY, lead.url)]
    footprint = edition_footprint(issue, [lead, blank])
    assert page_kind(footprint, "https://lab.com/blog/launch") == STORY
    assert page_kind(footprint, "https://lab.com/blog/other") is None


def test_walker_card():
    issue = _edition(quick_takes=[
        {"url": "https://x.com/someone/status/123", "quote": "q"},
        {"url": "  ", "quote": "no url"}, "not a card"])

    assert edition_pages(issue) == [(CARD, "https://x.com/someone/status/123")]
    assert page_kind(edition_footprint(issue),
                     "https://twitter.com/someone/status/123?s=20") == CARD


def test_walker_icymi():
    issue = _edition(icymi=[{"title": "Paper", "url": ICYMI_ENTRY, "blurb": "b"},
                            {"title": "no url"}])

    assert edition_pages(issue) == [(ICYMI, ICYMI_ENTRY)]
    assert page_kind(edition_footprint(issue), ROW_PAPER) == ICYMI


def test_walker_release_is_its_announcement_and_its_thread():
    thread = "https://x.com/lab/status/999"
    issue = _edition(releases=[
        {"name": "Model X", "url": RELEASE_ENTRY, "thread_url": thread, "note": "n"},
        {"name": "Model Y", "url": "https://lab.com/y", "thread_url": "", "note": "n"},
        {"name": "No url", "thread_url": "https://x.com/lab/status/1000"}])

    assert edition_pages(issue) == [
        (RELEASE, RELEASE_ENTRY), (RELEASE, thread), (RELEASE, "https://lab.com/y")]
    footprint = edition_footprint(issue)
    assert page_kind(footprint, ROW_RELEASE) == RELEASE
    assert page_kind(footprint, "https://twitter.com/i/web/status/999") == RELEASE
    # A line with no announcement renders nowhere, so it published nothing.
    assert page_kind(footprint, "https://x.com/lab/status/1000") is None


def test_walker_reads_an_edition_in_order_and_an_empty_one_as_nothing():
    story = Item(url="https://lab.com/story", title="s")
    issue = _edition(
        quick_takes=[{"url": "https://e.com/card"}],
        icymi=[{"url": "https://e.com/old"}],
        releases=[{"name": "M", "url": "https://e.com/m"}])

    assert [kind for kind, _ in edition_pages(issue, [story])] == [
        STORY, CARD, ICYMI, RELEASE]
    assert edition_pages(_edition()) == []
    assert edition_footprint(_edition()) == {}


def test_footprint_kinds_narrow_the_question():
    """A release line shares the day with its own story or card on purpose,
    so a reader says which sections it is asking about."""
    url = "https://lab.com/blog/model-x"
    story = Item(url=url, title="Model X launch")
    issue = _edition(quick_takes=[{"url": "https://e.com/card"}],
                     releases=[{"name": "Model X", "url": url, "note": "n"}])

    # The whole edition: the later section in reading order names the page.
    assert page_kind(edition_footprint(issue, [story]), url) == RELEASE
    assert page_kind(edition_footprint(issue, [story], kinds=(STORY,)), url) == STORY
    snapshots = edition_footprint(issue, [story], kinds=SNAPSHOT_KINDS)
    assert set(snapshots.values()) == {CARD, RELEASE}
    assert page_kind(edition_footprint(issue, [story], kinds=(CARD,)), url) is None


def test_page_kind_asks_the_exact_identity_first():
    """Two entries can share one key of a page and not the other; the answer
    must not depend on set order."""
    post = "https://x.com/lab/status/999"
    issue = _edition(quick_takes=[{"url": post}],
                     releases=[{"name": "M", "url": "https://lab.com/m",
                                "thread_url": "https://twitter.com/lab/status/999"}])

    footprint = edition_footprint(issue)

    # The post's two keys disagree: its tweet id (shared with the thread)
    # says release, its own folded spelling still says card.
    assert footprint["x-status:999"] == RELEASE
    assert footprint["x.com/lab/status/999"] == CARD
    assert page_kind(footprint, post) == RELEASE


# --- The drift, reader by reader -------------------------------------------------


async def test_audit_names_the_kind_a_respelled_row_ran_as(session):
    """A row behind an ICYMI entry or a release line is that kind under any
    spelling of its page, in either state the sweep can leave it."""
    today = config.editorial_today(NOW)
    _sent(session, today - timedelta(days=4),
          quick_takes=[{"url": "https://x.com/someone/status/123"}],
          icymi=[{"title": "Paper", "url": ICYMI_ENTRY, "blurb": "why now"}],
          releases=[{"name": "Model X", "url": RELEASE_ENTRY, "note": "n"}])
    # INCLUDED with no issue: what mark_carded_items_included leaves behind.
    _row(session, ROW_PAPER, status=ItemStatus.INCLUDED)
    _row(session, ROW_RELEASE, status=ItemStatus.INCLUDED)
    _row(session, "https://twitter.com/i/web/status/123", status=ItemStatus.INCLUDED)
    # Still SCORED (a sibling row the sweep never saw): it ran all the same.
    _row(session, "https://www.arxiv.org/abs/2602.01234v1")
    await session.flush()

    outcomes = (await build_selection_audit(session, now=NOW))["funnel"]["current"]["outcomes"]

    assert outcomes["icymi"] == 2
    assert outcomes["release"] == 1
    assert outcomes["card"] == 1
    assert outcomes["passed_over"] == 0


async def test_memory_does_not_call_a_respelled_entry_dropped_in_review(session):
    """The draft ran the paper and the launch as stories; review moved them to
    ICYMI and the release register under another spelling. Both shipped."""
    issue = _sent(
        session, date(2026, 11, 9),
        icymi=[{"title": "Paper", "url": ICYMI_ENTRY, "blurb": "why now"}],
        releases=[{"name": "Model X", "url": RELEASE_ENTRY, "note": "n"}],
        draft_snapshot={"subject": "s", "items": [
            {"title": "Paper", "url": ROW_PAPER, "position": 1},
            {"title": "Model X launch", "url": ROW_RELEASE, "position": 2}]})
    await session.flush()
    _row(session, "https://example.com/lead", status=ItemStatus.INCLUDED,
         issue_id=issue.id, position=0)
    await session.flush()

    assert await build_reviewer_rejections_context(session) is None


async def test_memory_does_not_call_a_respelled_story_dropped_in_review(session):
    """Cut on Monday, run on Tuesday from another feed's spelling of the page."""
    _sent(session, date(2026, 11, 9), draft_snapshot={"subject": "s", "items": [
        {"title": "Launch", "url": "https://www.lab.com/blog/launch/", "position": 1}]})
    tue = _sent(session, date(2026, 11, 10), draft_snapshot={"subject": "s", "items": []})
    await session.flush()
    _row(session, "https://lab.com/blog/launch", status=ItemStatus.INCLUDED,
         issue_id=tue.id, position=0)
    await session.flush()

    assert await build_reviewer_rejections_context(session) is None


async def test_memory_keeps_a_dropped_swing_when_the_market_runs_again(session):
    """One market is a new page each day it swings: Tuesday's swing shipping
    does not un-drop Monday's."""
    _sent(session, date(2026, 11, 9), draft_snapshot={"subject": "s", "items": [
        {"title": "AGI market moved", "url": SWING_MON, "position": 1}]})
    tue = _sent(session, date(2026, 11, 10), draft_snapshot={"subject": "s", "items": []})
    await session.flush()
    _row(session, SWING_TUE, status=ItemStatus.INCLUDED, issue_id=tue.id, position=0)
    await session.flush()

    ctx = await build_reviewer_rejections_context(session)

    assert ctx is not None and SWING_MON in ctx


async def test_one_sent_edition_gets_one_answer_from_every_reader(session):
    """The finding's reproduction: the same two pages asked of the pool
    filter, the send-time sweep, the ICYMI covered check, the selection audit
    and the editor's memory."""
    # The sweep's window is the wall clock, so this test runs on it too.
    fresh = datetime.now(timezone.utc)
    issue = _sent(
        session, config.editorial_today(fresh) - timedelta(days=1),
        icymi=[{"title": "Paper", "url": ICYMI_ENTRY, "blurb": "why now"}],
        releases=[{"name": "Model X", "url": RELEASE_ENTRY, "note": "n"}],
        draft_snapshot={"subject": "s", "items": [
            {"title": "Paper", "url": ROW_PAPER, "position": 1},
            {"title": "Model X launch", "url": ROW_RELEASE, "position": 2}]})
    await session.flush()
    _row(session, "https://example.com/lead", status=ItemStatus.INCLUDED,
         issue_id=issue.id, position=0, fetched_at=fresh)
    paper = _row(session, ROW_PAPER, fetched_at=fresh)
    launch = _row(session, ROW_RELEASE, fetched_at=fresh)
    await session.flush()

    # The pool filter and the sweep already agreed: both pages ran.
    keys = await assemble.sent_snapshot_keys(session, 5)
    assert assemble.exclude_sent_snapshots([paper, launch], *keys) == []
    marked = await assemble.mark_carded_items_included(session, issue)
    assert {it.url for it in marked} == {ROW_PAPER, ROW_RELEASE}
    covered = await assemble.covered_urls(session)
    assert covered[assemble.coverage_key(ROW_PAPER)] == issue.run_date
    assert covered[assemble.coverage_key(ROW_RELEASE)] == issue.run_date
    # ...and now the audit and the memory say the same.
    audit = await build_selection_audit(session, now=fresh)
    outcomes = audit["funnel"]["current"]["outcomes"]
    assert (outcomes["icymi"], outcomes["release"], outcomes["card"]) == (1, 1, 0)
    assert await build_reviewer_rejections_context(session) is None


# --- The pool filter walks the same pages, on its own narrower keys ---------------


def _pool_edition(**kw) -> Issue:
    return _edition(
        quick_takes=[{"url": "https://www.lab.com/take/", "quote": "q"},
                     {"url": "https://x.com/someone/status/123", "quote": "q"}],
        icymi=[{"title": "Paper", "url": ICYMI_ENTRY, "blurb": "b"},
               {"title": "Old thread", "url": "https://x.com/old/status/5", "blurb": "b"}],
        releases=[{"name": "Model X", "url": RELEASE_ENTRY, "note": "n",
                   "thread_url": "https://x.com/lab/status/999"}],
        **kw)


def test_snapshot_keys_are_the_walker_under_the_pool_filters_keys():
    cards, listed = assemble.snapshot_keys(_pool_edition())

    assert cards == {"https://www.lab.com/take/", "x-status:123"}
    assert listed == {
        "arxiv.org/abs/2602.01234", "x.com/old/status/5",        # ICYMI: coverage only
        "lab.com/blog/model-x", RELEASE_ENTRY,                   # release: both keys,
        "x-status:999", "x.com/lab/status/999",                  # announcement + thread
    }
    assert assemble.snapshot_keys(_edition()) == (set(), set())


def test_pool_filter_matches_each_kind_as_it_always_has():
    """What the filter retires is unchanged by sharing the walker, including
    the two spellings it does NOT fold: a card's page (exact string unless it
    is a tweet) and an ICYMI tweet (coverage key only). Widening either to
    page_keys retires more rows; that is a decision, so it is pinned here."""
    keys = assemble.snapshot_keys(_pool_edition())

    def retired(url: str) -> bool:
        return assemble.exclude_sent_snapshots([Item(url=url, title="t")], *keys) == []

    assert retired("https://www.lab.com/take/")                 # the card's own row
    assert retired("https://twitter.com/i/web/status/123")      # a card tweet, respelled
    assert retired(ROW_PAPER)                                    # the ICYMI paper, as a pdf
    assert retired(ROW_RELEASE)                                  # the release, respelled
    assert retired("https://twitter.com/lab/status/999?s=20")   # its thread, respelled
    assert not retired("https://lab.com/take")                  # a card page, respelled
    assert not retired("https://twitter.com/old/status/5")      # an ICYMI tweet, respelled
    assert not retired("https://lab.com/blog/model-y")


def test_uncarded_hides_todays_cards_and_entries_but_not_its_release_rows():
    from ai_news.pipeline import review

    issue = _pool_edition()
    card = Item(url="https://twitter.com/someone/status/123", title="card")
    paper = Item(url=ROW_PAPER, title="paper")
    launch = Item(url=ROW_RELEASE, title="launch")
    thread = Item(url="https://x.com/lab/status/999", title="thread")
    other = Item(url="https://e.com/other", title="other")

    assert review._uncarded(issue, [card, paper, launch, thread, other]) == [
        launch, thread, other]
    assert review._uncarded(_edition(), [card, other]) == [card, other]
    # ...the release rows are tagged instead, by the same keys.
    listed = review._issue_release_keys(issue)
    assert review._release_tag(listed, launch.url) and review._release_tag(listed, thread.url)
    assert not review._release_tag(listed, paper.url)
    assert review._issue_release_keys(_edition()) == set()


async def test_sweep_finds_an_old_row_by_each_kinds_exact_url(session):
    """The sweep reads the window-bounded pool plus the rows whose URL IS a
    published one, however old: that list comes from the walker now."""
    issue = _sent(session, date(2026, 11, 9), **{
        k: getattr(_pool_edition(), k) for k in ("quick_takes", "icymi", "releases")})
    long_ago = datetime.now(timezone.utc) - timedelta(days=90)
    rows = [_row(session, url, fetched_at=long_ago) for url in (
        "https://www.lab.com/take/", "https://x.com/someone/status/123", ICYMI_ENTRY,
        "https://x.com/old/status/5", RELEASE_ENTRY, "https://x.com/lab/status/999")]
    stale_sibling = _row(session, ROW_PAPER, fetched_at=long_ago)
    await session.flush()

    marked = await assemble.mark_carded_items_included(session, issue)

    assert {it.url for it in marked} == {it.url for it in rows}
    assert all(it.status == ItemStatus.INCLUDED and it.issue_id is None for it in rows)
    # Outside the window and not an exact URL: never loaded, as before.
    assert stale_sibling.status == ItemStatus.SCORED
