"""Tests for cross-day editorial memory.

Covers the two trusted context blocks (previous-edition arc + distilled standing
notes), their wiring into assemble/revise, the draft snapshot captured before
revise, and the model-gated reasoning-effort knob.
"""

from datetime import date, timedelta

from sqlalchemy import select

from ai_news import config
from ai_news.editorial_memory import (
    build_previous_edition_context,
    build_reviewer_rejections_context,
    distill_recent_feedback,
)
from ai_news.llm.prompts import (
    _fence,
    format_assembly_user_prompt,
    format_revise_user_prompt,
)
from ai_news.llm.provider import StubProvider, _effort_config
from ai_news.models import (
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    ReviewCommentKind,
)
from ai_news.pipeline.assemble import assemble_issue
from ai_news.pipeline.review import apply_feedback


async def _sent_issue(session, *, run_date, title="Big model launch",
                      source_label="Anthropic", blurb="what happened",
                      draft_snapshot=None):
    issue = Issue(run_date=run_date, status=IssueStatus.SENT,
                  subject="Digest: x", intro="i", item_count=1,
                  draft_snapshot=draft_snapshot)
    session.add(issue)
    await session.flush()
    session.add(Item(
        url=f"http://sent/{run_date.isoformat()}", title=title, blurb=blurb,
        source_label=source_label, status=ItemStatus.INCLUDED,
        issue_id=issue.id, position=0, relevance_score=80, categories={},
    ))
    await session.flush()
    return issue


# --- build_previous_edition_context -----------------------------------------


async def test_previous_edition_context_none_when_no_sent_issue(session):
    assert await build_previous_edition_context(session) is None


async def test_previous_edition_context_published_only_on_silent_day(session):
    """No draft snapshot + no reply → just 'What we published', no draft section."""
    await _sent_issue(session, run_date=date(2026, 6, 20))
    ctx = await build_previous_edition_context(session)
    assert ctx is not None
    assert "PREVIOUS EDITION (2026-06-20)" in ctx
    assert "What we published:" in ctx
    assert "What we drafted" not in ctx
    assert "review reply" not in ctx
    # Third-party item title is fenced even though it's our published content.
    assert _fence("Big model launch", limit=300) in ctx


async def test_previous_edition_context_renders_draft_reply_published(session):
    """With a draft snapshot + a reply, all three sections render."""
    draft = {
        "subject": "Digest: draft",
        "intro": "draft intro",
        "items": [{"title": "Draft headline", "url": "http://d/1",
                   "source_name": "OpenAI", "blurb": "drafted blurb", "position": 0}],
    }
    issue = await _sent_issue(session, run_date=date(2026, 6, 20), draft_snapshot=draft)
    session.add(ReviewComment(issue_id=issue.id, sender="m@x", body="prefer primary sources"))
    await session.flush()

    ctx = await build_previous_edition_context(session)
    assert "What we drafted before review:" in ctx
    assert _fence("Draft headline", limit=300) in ctx
    assert "The maintainer's review reply:" in ctx
    assert "prefer primary sources" in ctx  # reply is trusted/unfenced
    assert "What we published (after applying the reply):" in ctx


async def test_previous_edition_context_excludes_retro_replies(session):
    """A RETRO reply is post-send feedback applied to nothing. This block frames
    whatever it renders as "the maintainer's review reply", immediately followed
    by "what we published (AFTER applying the reply)" — so including one would
    tell tomorrow's assembly editor that yesterday's edition already reflects a
    change nobody ever made."""
    issue = await _sent_issue(session, run_date=date(2026, 6, 21))
    session.add(ReviewComment(issue_id=issue.id, sender="m@x",
                              body="applied: prefer primary sources",
                              kind=str(ReviewCommentKind.REVIEW)))
    session.add(ReviewComment(issue_id=issue.id, sender="m@x",
                              body="afterthought: the check-ins bury the update",
                              kind=str(ReviewCommentKind.RETRO)))
    await session.flush()

    ctx = await build_previous_edition_context(session)
    assert "applied: prefer primary sources" in ctx
    assert "afterthought" not in ctx


# --- build_reviewer_rejections_context --------------------------------------


async def test_rejections_context_none_without_rejections(session):
    # No sent issues at all → None.
    assert await build_reviewer_rejections_context(session) is None
    # A silent day (draft == published) contributes nothing → still None.
    await _sent_issue(
        session, run_date=date(2026, 8, 20),
        draft_snapshot={"subject": "s", "items": [
            {"title": "Big model launch", "url": "http://sent/2026-08-20",
             "source_name": "Anthropic", "blurb": "b", "position": 0}]},
    )
    assert await build_reviewer_rejections_context(session) is None


async def test_rejections_context_lists_dropped_draft_items(session):
    # The 2026-08-19/08-21 shape: a drafted story the reviewer removed. The
    # shipped item must NOT appear; the dropped one must, fenced, with its date.
    await _sent_issue(
        session, run_date=date(2026, 8, 19),
        draft_snapshot={"subject": "s", "items": [
            {"title": "Big model launch", "url": "http://sent/2026-08-19",
             "source_name": "Anthropic", "blurb": "b", "position": 0},
            {"title": "Preparedness team wound down", "url": "http://tnw/prep",
             "source_name": "TNW", "blurb": "b", "position": 1}]},
    )
    ctx = await build_reviewer_rejections_context(session)
    assert ctx is not None and "STORIES DROPPED IN REVIEW" in ctx
    assert "(2026-08-19)" in ctx
    assert _fence("Preparedness team wound down", limit=300) in ctx
    assert _fence("http://tnw/prep", limit=400) in ctx
    assert "Big model launch" not in ctx  # shipped → not a rejection


async def test_rejections_context_dedups_repeat_rejections_newest_first(session):
    # The same story rejected in two editions renders once, under the NEWER
    # edition's date (issues are walked newest-first).
    for d in (date(2026, 8, 17), date(2026, 8, 19)):
        await _sent_issue(
            session, run_date=d,
            draft_snapshot={"subject": "s", "items": [
                {"title": "Big model launch", "url": f"http://sent/{d.isoformat()}",
                 "source_name": "Anthropic", "blurb": "b", "position": 0},
                {"title": "Disputed story", "url": "http://tnw/disputed",
                 "source_name": "TNW", "blurb": "b", "position": 1}]},
        )
    ctx = await build_reviewer_rejections_context(session)
    assert ctx.count(_fence("http://tnw/disputed", limit=400)) == 1
    assert "(2026-08-19)" in ctx and "(2026-08-17)" not in ctx


async def test_rejections_context_excludes_story_demoted_to_card(session):
    # The revise pass can DEMOTE a drafted story to a quote card: it leaves
    # issue.items but ships in issue.quick_takes. That's a routing change, not
    # a rejection — labelling it "did NOT ship" would be false.
    issue = await _sent_issue(
        session, run_date=date(2026, 8, 19),
        draft_snapshot={"subject": "s", "items": [
            {"title": "Big model launch", "url": "http://sent/2026-08-19",
             "source_name": "Anthropic", "blurb": "b", "position": 0},
            {"title": "Notable take", "url": "http://x.com/a/status/1",
             "source_name": "X", "blurb": "b", "position": 1}]},
    )
    issue.quick_takes = [{"title": "Notable take", "url": "http://x.com/a/status/1",
                          "quote": "q", "blurb": None, "source_name": "X",
                          "author": None, "affiliation": None}]
    await session.flush()
    assert await build_reviewer_rejections_context(session) is None


async def test_rejections_context_lists_cut_cards_and_skips_shipped_ones(session):
    # 2026-09-11: the Kerbal card cut on 09-04 was re-carded on 09-06 — a cut
    # card's item stays SCORED in the pool and the block only read draft
    # items. Drafted cards ride the snapshot now: a cut one lists as [card];
    # one that shipped (as a card here) does not; a legacy snapshot without
    # the key still works.
    issue = await _sent_issue(
        session, run_date=date(2026, 9, 4),
        draft_snapshot={"subject": "s", "items": [
            {"title": "Big model launch", "url": "http://sent/2026-09-04",
             "source_name": "Anthropic", "blurb": "b", "position": 0}],
            "quick_takes": [
            {"title": "Kerbal demo", "url": "http://x.com/googledevs/status/1",
             "author": "@googledevs"},
            {"title": "Kept take", "url": "http://x.com/kept/status/2",
             "author": "@kept"}]},
    )
    issue.quick_takes = [{"title": "Kept take", "url": "http://x.com/kept/status/2",
                          "quote": "q", "blurb": None, "source_name": "X",
                          "author": "@kept", "affiliation": None}]
    await session.flush()
    ctx = await build_reviewer_rejections_context(session)
    assert ctx is not None
    assert "(2026-09-04) [card] " + _fence("Kerbal demo", limit=300) in ctx
    assert "http://x.com/kept/status/2" not in ctx
    assert "Big model launch" not in ctx
    assert "A line marked [card]" in ctx


async def test_rejections_context_keys_cards_on_tweet_id_not_url_spelling(session):
    """#629 review: a card drafted-and-cut on day N and legitimately re-carded
    on day N+1 under another spelling of the same tweet (twitter.com host, a
    ?s=20 share tail) is not a rejection — the same false positive the story
    path's run-in-a-later-edition test guards, keyed the way the card dedup
    keys (`assemble.quick_take_dedup_key`)."""
    await _sent_issue(
        session, run_date=date(2026, 9, 4),
        draft_snapshot={"subject": "s", "items": [], "quick_takes": [
            {"title": "Kerbal demo", "url": "https://twitter.com/googledevs/status/1?s=20",
             "author": "@googledevs"},
            {"title": "Still cut", "url": "https://x.com/other/status/7",
             "author": "@other"}]},
    )
    later = await _sent_issue(session, run_date=date(2026, 9, 5))
    later.quick_takes = [{"title": "Kerbal demo", "url": "https://x.com/googledevs/status/1",
                          "quote": "q", "blurb": None, "source_name": "X",
                          "author": "@googledevs", "affiliation": None}]
    await session.flush()
    ctx = await build_reviewer_rejections_context(session)
    assert ctx is not None
    assert "Kerbal demo" not in ctx
    assert "(2026-09-04) [card] " + _fence("Still cut", limit=300) in ctx


async def test_rejections_context_excludes_story_run_in_later_edition(session):
    # Dropped day N, legitimately run day N+1: the URL shipped inside the
    # lookback window, so listing it as a rejection would contradict the
    # de-dup list's "we published this" in the same prompt.
    await _sent_issue(
        session, run_date=date(2026, 8, 19),
        draft_snapshot={"subject": "s", "items": [
            {"title": "Big model launch", "url": "http://sent/2026-08-19",
             "source_name": "Anthropic", "blurb": "b", "position": 0},
            {"title": "Held story", "url": "http://sent/2026-08-20",
             "source_name": "TNW", "blurb": "b", "position": 1}]},
    )
    # The next edition ships that URL (the helper's item URL embeds run_date).
    await _sent_issue(session, run_date=date(2026, 8, 20))
    assert await build_reviewer_rejections_context(session) is None


async def test_rejections_context_lookback_bound(session, monkeypatch):
    # A rejection older than REVIEW_REJECTED_LOOKBACK_ISSUES editions must NOT
    # appear — the block is a bounded memory, not a permanent blacklist.
    monkeypatch.setattr(config, "REVIEW_REJECTED_LOOKBACK_ISSUES", 2)
    await _sent_issue(
        session, run_date=date(2026, 8, 17),
        draft_snapshot={"subject": "s", "items": [
            {"title": "Old rejection", "url": "http://tnw/old",
             "source_name": "TNW", "blurb": "b", "position": 0}]},
    )
    for d in (date(2026, 8, 18), date(2026, 8, 19)):
        await _sent_issue(
            session, run_date=d,
            draft_snapshot={"subject": "s", "items": [
                {"title": "Fresh rejection", "url": "http://tnw/fresh",
                 "source_name": "TNW", "blurb": "b", "position": 0}]},
        )
    ctx = await build_reviewer_rejections_context(session)
    assert _fence("http://tnw/fresh", limit=400) in ctx
    assert "http://tnw/old" not in ctx


async def test_rejections_context_caps_lines_and_says_so(session):
    # >20 rejections: the block truncates at 20 lines and states the overflow
    # instead of silently swallowing the tail.
    await _sent_issue(
        session, run_date=date(2026, 8, 19),
        draft_snapshot={"subject": "s", "items": [
            {"title": f"Rejected {i}", "url": f"http://tnw/rej-{i}",
             "source_name": "TNW", "blurb": "b", "position": i}
            for i in range(25)]},
    )
    ctx = await build_reviewer_rejections_context(session)
    assert _fence("http://tnw/rej-19", limit=400) in ctx
    assert "http://tnw/rej-20" not in ctx
    assert "(+5 older rejections not shown)" in ctx


async def test_assemble_feeds_rejections_block(session):
    # A rejection two editions back still reaches the assembly prompt slot —
    # the gap the single-edition PREVIOUS EDITION block could never cover.
    await _sent_issue(
        session, run_date=config.editorial_today() - timedelta(days=2),
        draft_snapshot={"subject": "s", "items": [
            {"title": "Rejected two editions ago", "url": "http://tnw/prep",
             "source_name": "TNW", "blurb": "b", "position": 0}]},
    )
    await _sent_issue(session, run_date=config.editorial_today() - timedelta(days=1))
    session.add(Item(url="http://cand/1", title="New safety eval", summary="a",
                     source_label="DeepMind", status=ItemStatus.SCORED,
                     relevance_score=90, categories={}))
    await session.flush()

    prov = _MemoProvider()
    await assemble_issue(session, provider=prov)
    assert "STORIES DROPPED IN REVIEW" in prov.assemble_prev
    assert _fence("Rejected two editions ago", limit=300) in prov.assemble_prev
    # The previous-edition arc still rides the same slot, ahead of it.
    assert "PREVIOUS EDITION" in prov.assemble_prev


# --- distill_recent_feedback ------------------------------------------------


class _Recorder(StubProvider):
    """Captures the replies handed to the distiller and returns a canned memo."""

    def __init__(self, memo="- prefer primary sources"):
        self.seen = None
        self.window = None
        self.memo = memo

    async def distill_editorial_notes(self, replies, *, window_days):
        self.seen = list(replies)
        self.window = window_days
        return self.memo


async def test_distill_recent_feedback_none_when_no_replies(session):
    rec = _Recorder()
    assert await distill_recent_feedback(session, rec) is None
    assert rec.seen is None  # provider not consulted when there's nothing to distil


async def test_distill_recent_feedback_windows_and_returns_memo(session):
    today = config.editorial_today()
    window = config.EDITORIAL_NOTES_WINDOW_DAYS
    in_issue = await _sent_issue(session, run_date=today, title="recent")
    old_issue = await _sent_issue(
        session, run_date=today - timedelta(days=window + 5), title="old",
    )
    session.add(ReviewComment(issue_id=in_issue.id, sender="m@x", body="in-window reply"))
    session.add(ReviewComment(issue_id=old_issue.id, sender="m@x", body="stale reply"))
    await session.flush()

    rec = _Recorder(memo="- keep blurbs tight")
    memo = await distill_recent_feedback(session, rec)
    assert memo == "- keep blurbs tight"
    assert rec.window == window
    assert "in-window reply" in rec.seen
    assert "stale reply" not in rec.seen  # outside the window, excluded


async def test_distill_recent_feedback_swallows_provider_failure(session):
    """A distillation failure returns None (the run proceeds), never propagates."""
    await _sent_issue(session, run_date=config.editorial_today())
    issue = (await session.execute(select(Issue))).scalars().first()
    session.add(ReviewComment(issue_id=issue.id, sender="m@x", body="prefer primary sources"))
    await session.flush()

    class _Boom(StubProvider):
        async def distill_editorial_notes(self, replies, *, window_days):
            raise RuntimeError("model exploded")

    assert await distill_recent_feedback(session, _Boom()) is None


async def test_distill_recent_feedback_swallows_gather_query_failure():
    """The step is best-effort end to end: a failure in the *gather query*
    itself (not just the distill call) is swallowed too, so the daily run
    proceeds without a memo rather than aborting."""
    class _BoomSession:
        async def execute(self, *a, **k):
            raise RuntimeError("db hiccup during gather")

    class _MustNotDistil(StubProvider):
        async def distill_editorial_notes(self, replies, *, window_days):
            raise AssertionError("distiller must not run when the gather query fails")

    assert await distill_recent_feedback(_BoomSession(), _MustNotDistil()) is None


async def test_distill_recent_feedback_blank_memo_becomes_none(session):
    await _sent_issue(session, run_date=config.editorial_today())
    issue = (await session.execute(select(Issue))).scalars().first()
    session.add(ReviewComment(issue_id=issue.id, sender="m@x", body="looks good"))
    await session.flush()
    # StubProvider.distill_editorial_notes returns "" → treated as no memo.
    assert await distill_recent_feedback(session, StubProvider()) is None


# --- the memo's length limit ------------------------------------------------


def test_clip_memo_leaves_a_memo_under_the_limit_alone(monkeypatch):
    from ai_news import anomalies
    from ai_news.llm.provider import _clip_memo

    anomalies.drain_anomalies()
    monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", 3000)
    memo = "- prefer primary sources\n- keep blurbs tight"
    assert _clip_memo(f"  {memo}\n") == memo
    assert anomalies.drain_anomalies() == []


def test_clip_memo_drops_whole_bullets_and_says_so(monkeypatch):
    """A memo over the limit loses bullets from the end, never part of one.

    Until 2026-12-04 the limit was a bare ``[:2000]``: 22 of 28 memos were
    cut mid-word, and one morning's memo ended in the line "- B"."""
    from ai_news import anomalies
    from ai_news.llm.provider import _clip_memo

    anomalies.drain_anomalies()
    monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", 200)
    bullets = [f"- preference number {n}: " + "word " * 12 for n in range(1, 6)]
    bullets = [b.strip() for b in bullets]
    memo = "\n".join(bullets)
    assert len(memo) > 200
    out = _clip_memo(memo)
    assert len(out) <= 200
    kept = out.split("\n")
    assert kept == bullets[:len(kept)]  # whole bullets, in order, from the top
    assert 0 < len(kept) < len(bullets)
    notes = anomalies.drain_anomalies()
    assert [(n["stage"], n["count"]) for n in notes] == [("memo", 1)]
    assert "lost its last lines" in notes[0]["message"]


def test_clip_memo_cuts_one_overlong_line_at_a_word(monkeypatch):
    from ai_news import anomalies
    from ai_news.llm.provider import _clip_memo

    anomalies.drain_anomalies()
    monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", 200)
    out = _clip_memo("- " + "preference " * 60)
    assert 0 < len(out) <= 200
    assert out.endswith("preference")
    assert len(anomalies.drain_anomalies()) == 1


def test_clip_memo_keeps_a_wrapped_bullet_whole(monkeypatch):
    """A bullet the distiller wrapped onto a second line is kept or dropped
    as one: a cut at the last whole LINE would keep the bullet's first line
    and lose its tail (#1172 auto-review)."""
    from ai_news import anomalies
    from ai_news.llm.provider import _clip_memo

    anomalies.drain_anomalies()
    monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", 200)
    first = "- prefer primary sources over write-ups, " + "word " * 10 + "end"
    opening = "- name the lab behind a model, " + "word " * 8 + "and"
    second = f"{opening}\n  say what it released, " + "word " * 12 + "end"
    # The second bullet's first line alone would fit; the whole bullet does not.
    assert len(first) + 1 + len(opening) <= 200 < len(first) + 1 + len(second)
    assert _clip_memo(f"{first}\n{second}") == first
    assert len(anomalies.drain_anomalies()) == 1


def test_clip_memo_keeps_a_wrapped_bullet_that_fits(monkeypatch):
    from ai_news import anomalies
    from ai_news.llm.provider import _clip_memo

    anomalies.drain_anomalies()
    monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", 200)
    first = "- one preference that runs\n  onto a second line"
    rest = ["- preference " + "word " * 25 + "end" for _ in range(3)]
    out = _clip_memo("\n".join([first, *rest]))
    assert out == f"{first}\n{rest[0]}"
    assert len(out) <= 200


def test_clip_memo_cuts_an_unbulleted_memo_between_lines(monkeypatch):
    """A distiller that ignored the "- " format still gets a whole-line cut,
    not one block cut at a word."""
    from ai_news import anomalies
    from ai_news.llm.provider import _clip_memo

    anomalies.drain_anomalies()
    monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", 200)
    lines = [f"Preference {n}: " + "word " * 12 + "end" for n in range(1, 6)]
    kept = _clip_memo("\n".join(lines)).split("\n")
    assert kept == lines[:len(kept)] and 0 < len(kept) < len(lines)
    anomalies.drain_anomalies()


def _memo_prompt_numbers() -> tuple[int, int]:
    import re

    from ai_news.llm import prompts

    p = prompts.editorial_notes_system_prompt()
    assert "{" not in p
    limit = int(re.search(r"hard limit is ([\d,]+) characters", p)
                .group(1).replace(",", ""))
    words = int(re.search(r"under about (\d+) words", p).group(1))
    return words, limit


def test_distiller_prompt_states_the_limit_the_code_enforces(monkeypatch):
    """The distiller wrote to no stated length and the slice cut what it
    wrote. The prompt states the limit ``_clip_memo`` enforces, read from the
    knob at call time, and a word budget that lands clear of it (the window's
    memos ran 6.3 characters a word)."""
    monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", 3000)
    assert _memo_prompt_numbers() == (400, 3000)


def test_distiller_prompt_follows_the_knob(monkeypatch):
    """Setting ``AI_EDITORIAL_NOTES_MAX_CHARS`` moves the prompt with the
    clip. With "3,000" written into the prompt, a knob of 2000 left the
    distiller writing to 3,000 and the clip dropping bullets most mornings
    (#1172 auto-review)."""
    for cap in (200, 2000, 3000, 4500):
        monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", cap)
        words, limit = _memo_prompt_numbers()
        assert limit == cap
        assert 0 < words * 7 < cap


async def test_distiller_call_sends_the_filled_prompt(monkeypatch):
    """The wire call carries the filled prompt, not the template."""
    from ai_news.llm import prompts
    from ai_news.llm.provider import ClaudeProvider

    monkeypatch.setattr(config, "EDITORIAL_NOTES_MAX_CHARS", 2000)
    p = ClaudeProvider.__new__(ClaudeProvider)
    p.editorial_notes_model = "claude-sonnet-5-6"
    seen: list[str] = []

    async def complete(model, system, user, **kw):
        seen.append(system)
        return "- prefer primary sources"

    p._complete = complete
    assert await p.distill_editorial_notes(["keep it short"], window_days=14) == (
        "- prefer primary sources")
    assert seen == [prompts.editorial_notes_system_prompt()]
    assert "hard limit is 2,000 characters" in seen[0]


# --- wiring into assemble / revise ------------------------------------------


class _MemoProvider(StubProvider):
    """Stub that distils a memo and records what assemble received."""

    def __init__(self):
        self.assemble_memo = "unset"
        self.assemble_prev = "unset"

    async def distill_editorial_notes(self, replies, *, window_days):
        return "- keep blurbs tight"

    async def assemble(self, candidates, recent, target, trend_context=None,
                       *, quick_take_candidates=None, recent_quick_take_urls=None,
                       recent_quick_take_authors=None,
                       editorial_memo=None, yesterday_context=None, toolkit=None,
                       **kwargs):
        self.assemble_memo = editorial_memo
        self.assemble_prev = yesterday_context
        return await super().assemble(candidates, recent, target)


async def test_assemble_wires_memory_and_captures_draft_snapshot(session):
    # A prior SENT edition (→ previous-edition context) with a reply in-window
    # (→ a distilled memo), plus a fresh candidate to assemble.
    prev = await _sent_issue(session, run_date=config.editorial_today() - timedelta(days=1))
    session.add(ReviewComment(issue_id=prev.id, sender="m@x", body="prefer primary sources"))
    session.add(Item(url="http://cand/1", title="New safety eval", summary="alignment",
                     source_label="DeepMind", status=ItemStatus.SCORED,
                     relevance_score=90, categories={}))
    await session.flush()

    prov = _MemoProvider()
    issue = await assemble_issue(session, provider=prov)

    # The memo + previous-edition block actually reached the provider...
    assert prov.assemble_memo == "- keep blurbs tight"
    assert prov.assemble_prev is not None and "PREVIOUS EDITION" in prov.assemble_prev
    # ...the memo is stored on the issue (so revise reuses it)...
    assert issue.editorial_memo == "- keep blurbs tight"
    # ...and the draft was snapshotted before any revise could overwrite it.
    snap = issue.draft_snapshot
    assert isinstance(snap, dict) and snap["items"]
    first = snap["items"][0]
    assert {"title", "url", "blurb", "position"} <= set(first)


class _ReviseSpy(StubProvider):
    def __init__(self):
        self.seen_memo = "unset"

    async def revise(self, data, *, toolkit=None):
        self.seen_memo = data.editorial_memo
        return await super().revise(data)


async def test_revise_receives_stored_memo(session):
    issue = Issue(run_date=config.editorial_today(), status=IssueStatus.IN_REVIEW,
                  subject="Digest: x", intro="i", item_count=1,
                  editorial_memo="- prefer primary sources")
    session.add(issue)
    await session.flush()
    session.add(Item(url="http://cur/1", title="Current", blurb="b",
                     status=ItemStatus.INCLUDED, issue_id=issue.id, position=0,
                     relevance_score=80, categories={}))
    comment = ReviewComment(issue_id=issue.id, sender="m@x", body="tighten it")
    session.add(comment)
    await session.flush()

    spy = _ReviseSpy()
    await apply_feedback(session, issue, spy, [comment])
    assert spy.seen_memo == "- prefer primary sources"


# --- prompt rendering + effort gating ---------------------------------------


def test_assembly_prompt_renders_memory_blocks():
    out = format_assembly_user_prompt(
        [], [], 5, None,
        editorial_memo="- prefer primary sources",
        yesterday_context="PREVIOUS EDITION (2026-06-20) — trusted internal data",
    )
    assert "STANDING EDITORIAL NOTES" in out
    assert "prefer primary sources" in out
    assert "PREVIOUS EDITION (2026-06-20)" in out


def test_assembly_prompt_omits_blocks_when_absent():
    out = format_assembly_user_prompt([], [], 5, None)
    assert "STANDING EDITORIAL NOTES" not in out
    assert "PREVIOUS EDITION" not in out


def test_revise_prompt_renders_memo():
    out = format_revise_user_prompt(
        "s", [], [], [], "do x", None, "- keep blurbs tight",
    )
    assert "STANDING EDITORIAL NOTES" in out
    assert "keep blurbs tight" in out


def test_effort_config_is_model_gated():
    assert _effort_config("claude-fable-5", "xhigh") == {"output_config": {"effort": "xhigh"}}
    assert _effort_config("claude-opus-4-8", "xhigh") == {"output_config": {"effort": "xhigh"}}
    assert _effort_config("claude-sonnet-4-6", "high") == {"output_config": {"effort": "high"}}
    assert _effort_config("claude-sonnet-5", "xhigh") == {"output_config": {"effort": "xhigh"}}
    assert _effort_config("claude-sonnet-5-5", "high") == {"output_config": {"effort": "high"}}
    assert _effort_config("claude-sonnet-5-6", "high") == {"output_config": {"effort": "high"}}
    assert _effort_config("claude-opus-5-6", "xhigh") == {"output_config": {"effort": "xhigh"}}
    # Haiku 5.5 is the first Haiku with effort (default medium, so pin it).
    assert _effort_config("claude-haiku-5-5", "high") == {"output_config": {"effort": "high"}}
    # Haiku 4.5 / older Sonnet 400 on the param → omitted; empty/None → disabled.
    assert _effort_config("claude-haiku-4-5-20251001", "xhigh") == {}
    assert _effort_config("claude-fable-5", "") == {}
    assert _effort_config("claude-fable-5", None) == {}
