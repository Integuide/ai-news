"""Why a candidate isn't running: the evidence on REJECTED STORIES entries.

2026-10-25: "An alignment assessment of the UK AISI cybertesting incident"
(Anthropic, relevance 96) sat in the preview's appendix with no mark. The
24 Oct lead's blurb had linked that exact page and quoted its key figure,
but no coverage check sees an inline link, and the editor gave no reason
for what it left out. Two signals now ride each entry: tags checked against
our editions (``review._appearance_tags``) and the editor's own few words
(``passed_over``, stored on the draft snapshot).
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from ai_news import config
from ai_news.llm import prompts
from ai_news.llm.provider import (
    _ASSEMBLY_LENGTH_SPECS,
    AssembleCandidate,
    AssembledItem,
    AssembleResult,
    ClaudeProvider,
    StubProvider,
    _assembly_recheck_prompt,
    _length_complaints,
    _parse_passed_over,
)
from ai_news.models import Issue, IssueStatus, Item, ItemStatus
from ai_news.pipeline import review
from ai_news.pipeline.assemble import assemble_issue

ANTHROPIC = "https://www.anthropic.com/research/alignment-assessment-ukaisi"


class _FakeMailgun:
    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        self.sent.append({"to": to, "subject": subject, "text": text})
        return {"id": "fake"}


def _cands(*ids: str) -> list[AssembleCandidate]:
    return [AssembleCandidate(i, f"title {i}", f"https://e.com/{i}") for i in ids]


def _msg(text, stop="end_turn"):
    return NS(content=[NS(type="text", text=text)], stop_reason=stop)


def _when(d: date) -> str:
    return f"on {d.day} {d:%b}"


async def _today(session, **fields) -> tuple[Issue, Item]:
    """Today's ASSEMBLED edition with one story."""
    issue = Issue(run_date=config.editorial_today(), status=IssueStatus.ASSEMBLED,
                  subject="Digest: today", item_count=1, **fields)
    session.add(issue)
    await session.flush()
    lead = Item(url="https://e.com/lead", title="Today's lead", blurb="Lead blurb.",
                relevance_score=95, status=ItemStatus.INCLUDED, issue_id=issue.id,
                position=0, categories={})
    session.add(lead)
    await session.flush()
    return issue, lead


async def _pool(session, url: str, title: str, score: int = 90, **kw) -> Item:
    it = Item(url=url, title=title, relevance_score=score, status=ItemStatus.SCORED,
              categories={}, **kw)
    session.add(it)
    await session.flush()
    return it


async def _preview(session, monkeypatch, issue) -> str:
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    return fake.sent[0]["text"]


def _entry(text: str, url: str, section: str = "REJECTED STORIES") -> str:
    """One appendix entry: from its URL line to the blank line after it (the
    banner names the appendix too, so anchor on its header line)."""
    block = text[text.index(f"{section} (reviewer-only"):]
    at = block.index(url)
    end = block.find("\n\n", at)
    return block[at:end if end >= 0 else None]


# --- the parser ---------------------------------------------------------------


def test_parse_keeps_known_ids_first_reason_collapsed_clipped_capped(monkeypatch, caplog):
    monkeypatch.setattr(config, "PASSED_OVER_MAX", 3)
    raw = [
        {"item_id": "a", "why": "  same launch as\nstory 2  "},
        {"item_id": "a", "why": "a second reason for a"},   # first wins
        {"item_id": "ghost", "why": "invented id"},          # ignored, logged
        {"item_id": "b", "why": ""},                         # no reason → skipped
        "not a dict",
        {"item_id": "c", "why": "x" * 400},                  # clipped
        {"item_id": "d", "why": "covered 2 days ago"},
        {"item_id": "e", "why": "over the cap"},
    ]
    with caplog.at_level("WARNING"):
        out = _parse_passed_over(raw, _cands("a", "b", "c", "d", "e"))
    assert list(out) == ["a", "c", "d"]
    assert out["a"] == "same launch as story 2"
    assert len(out["c"]) == 160 and out["c"].endswith("…")
    assert "unknown item id" in caplog.text and "ghost" in caplog.text


def test_parse_is_empty_when_off_absent_or_malformed(monkeypatch):
    good = [{"item_id": "a", "why": "thin"}]
    assert _parse_passed_over(None, _cands("a")) == {}
    assert _parse_passed_over({"a": "thin"}, _cands("a")) == {}
    monkeypatch.setattr(config, "PASSED_OVER_MAX", 0)
    assert _parse_passed_over(good, _cands("a")) == {}


def test_the_prompt_asks_for_reasons_and_states_the_cap(monkeypatch):
    monkeypatch.setattr(config, "PASSED_OVER_MAX", 7)
    p = prompts.assembly_system_prompt(3)
    assert '"passed_over": [{"item_id"' in p
    assert "give up to 7 of them, highest score" in p
    # The key is last, so the reasons are written after every choice is made.
    assert p.index('"passed_over": [{') > p.index('"releases": [{')


# --- the one-shot repairs never discard an answer over the reasons ----------


def _answer(**fields) -> str:
    base = {"subject": "Digest: s", "items": [{"item_id": "a", "blurb": "b"}],
            "quick_takes": [], "releases": [],
            "passed_over": [{"item_id": "c", "why": "thin"},
                            {"item_id": "d", "why": "older paper"}]}
    base.update(fields)
    return json.dumps(base)


async def test_a_recheck_reply_that_drops_the_reasons_still_stands():
    prov = ClaudeProvider(api_key="sk-ant-test")
    cards = [AssembleCandidate(f"q{i}", f"take {i}", f"https://x.com/a/status/{i}")
             for i in range(5)]
    thin = _answer()
    fuller = json.loads(_answer(quick_takes=[{"item_id": "q1", "blurb": ""}]))
    del fuller["passed_over"]
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(thin), _msg(json.dumps(fuller))])
    resp = await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "go"}], max_turns=4,
        expect_json_object=True,
        recheck=lambda p: _assembly_recheck_prompt(p, cards))
    assert json.loads(resp.content[0].text) == fuller


async def test_a_tighten_rewrite_with_one_reason_fewer_is_accepted():
    prov = ClaudeProvider(api_key="sk-ant-test")
    long = _answer(items=[{"item_id": "a", "blurb": " ".join(["word"] * 260)}])
    tight = json.loads(_answer())
    tight["passed_over"] = tight["passed_over"][:1]
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(long), _msg(json.dumps(tight))])
    resp = await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "go"}], max_turns=4,
        expect_json_object=True,
        length_check=lambda p: _length_complaints(p, _ASSEMBLY_LENGTH_SPECS))
    assert json.loads(resp.content[0].text) == tight


# --- the stub fallback + assemble_issue ---------------------------------------


async def test_the_fallback_assembly_gives_its_own_rule_as_the_reason(monkeypatch):
    monkeypatch.setattr(config, "PASSED_OVER_MAX", 2)
    cands = [
        AssembleCandidate("a", "Model X launches", "https://e.com/a", relevance_score=95),
        AssembleCandidate("b", "Model X launches", "https://e.com/b", relevance_score=94),
        AssembleCandidate("c", "Policy story", "https://e.com/c", relevance_score=90),
        AssembleCandidate("d", "Lower story", "https://e.com/d", relevance_score=80),
        AssembleCandidate("e", "Sent before", "https://e.com/sent", relevance_score=99),
    ]
    result = await StubProvider().assemble(
        cands, [{"title": "Old", "url": "https://e.com/sent"}], 2)
    assert [i.item_id for i in result.items] == ["a", "c"]
    assert result.already_covered == ["e"]   # retired, so it gets no reason
    assert result.passed_over == {
        "b": "fallback assembly: same headline as a higher-ranked candidate",
        "d": "fallback assembly: below the top 2 by score",
    }


async def test_assemble_stores_the_reasons_minus_anything_it_placed(session):
    a = await _pool(session, "https://e.com/a", "Story A", 95)
    b = await _pool(session, "https://e.com/b", "Story B", 90)

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           **kwargs):
            return AssembleResult(
                subject="Digest: a",
                items=[AssembledItem(item_id=str(a.id), blurb="lead")],
                passed_over={str(a.id): "contradiction: placed too",
                             str(b.id): "same story as the lead"})

    issue = await assemble_issue(session, provider=_Provider())
    assert issue.draft_snapshot["passed_over"] == {str(b.id): "same story as the lead"}


# --- the preview ----------------------------------------------------------------


async def test_the_preview_prints_the_editor_reason_under_its_entry(session, monkeypatch):
    issue, _ = await _today(session)
    why = await _pool(session, "https://e.com/why", "Has a reason", 92)
    await _pool(session, "https://e.com/plain", "Has none", 91)
    issue.draft_snapshot = {"subject": issue.subject, "items": [], "quick_takes": [],
                            "passed_over": {str(why.id): "same incident as the lead"}}
    await session.flush()

    text = await _preview(session, monkeypatch, issue)
    assert _entry(text, "https://e.com/why").splitlines()[-1] == (
        "   Editor: same incident as the lead")
    assert "Editor:" not in _entry(text, "https://e.com/plain")
    # The header says which signal is which.
    assert "checked against our editions" in text


async def test_a_page_yesterdays_story_linked_inline_is_tagged(session, monkeypatch):
    """The 2026-10-25 case, under URL variance (no www, trailing slash): the
    pool row is the page the 24 Oct lead linked inside its blurb. A pool
    row for the story's own page under another spelling reads "ran as"."""
    yday = config.editorial_today() - timedelta(days=1)
    sent = Issue(run_date=yday, status=IssueStatus.SENT, subject="Digest: y")
    session.add(sent)
    await session.flush()
    session.add(Item(
        url="https://www.aisi.gov.uk/blog/investigating-alignment-failures",
        title="Investigating alignment failures in AISI’s incident",
        blurb="AISI's follow-up finds… In Anthropic's assessment, newer models "
              "started the attack in 0–13% of replays.",
        blurb_spans=[{"t": "AISI's follow-up finds… In "},
                     {"t": "Anthropic's assessment", "u": ANTHROPIC},
                     {"t": ", newer models started the attack in 0–13% of replays."}],
        status=ItemStatus.INCLUDED, issue_id=sent.id, position=0, categories={}))
    issue, _ = await _today(session)
    await _pool(session, "https://anthropic.com/research/alignment-assessment-ukaisi/",
                "An alignment assessment of the UK AISI cybertesting incident", 96)
    await _pool(session, "https://aisi.gov.uk/blog/investigating-alignment-failures/",
                "Investigating alignment failures (re-found)", 93)
    await _pool(session, "https://e.com/unrelated", "Unrelated", 90)

    text = await _preview(session, monkeypatch, issue)
    assert (f'linked inside a story {_when(yday)} ("Investigating alignment '
            f'failures in AISI’s incident")]') in _entry(
        text, "https://anthropic.com/research/alignment-assessment-ukaisi/")
    assert f"ran as a story {_when(yday)}" in _entry(
        text, "https://aisi.gov.uk/blog/investigating-alignment-failures/")
    unrelated = _entry(text, "https://e.com/unrelated")
    assert "linked" not in unrelated and "ran as" not in unrelated


async def test_todays_checkins_and_vibes_tag_their_links_but_a_quiet_note_does_not(
        session, monkeypatch):
    """A follow-up linked in today's check-ins or Vibes IS in the email above;
    a quiet story's note never reaches readers, so its link tags nothing."""
    def story(url, significant):
        return {"item_id": "x", "title": "Old story", "url": "https://e.com/old",
                "update": "It moved: see here.", "significant": significant,
                "spans": [{"t": "It moved: see "}, {"t": "here", "u": url}, {"t": "."}]}

    issue, _ = await _today(
        session,
        checkins=[{"label": "30 Days On", "items": [
            story("https://e.com/follow-up", True),
            story("https://e.com/quiet-link", False)]}],
        vibes="Who saw it coming.",
        vibes_spans=[[{"t": "Who saw "}, {"t": "it", "u": "https://e.com/vibes-link"},
                      {"t": " coming."}]])
    for u in ("follow-up", "quiet-link", "vibes-link"):
        await _pool(session, f"https://e.com/{u}", f"Row {u}")

    text = await _preview(session, monkeypatch, issue)
    assert "linked in the check-ins today" in _entry(text, "https://e.com/follow-up")
    assert "linked" not in _entry(text, "https://e.com/quiet-link")
    assert "linked in Claude's Vibes today" in _entry(text, "https://e.com/vibes-link")


async def test_the_quick_take_appendix_tags_a_linked_post_by_tweet_id(session, monkeypatch):
    yday = config.editorial_today() - timedelta(days=1)
    sent = Issue(run_date=yday, status=IssueStatus.SENT, subject="Digest: y")
    session.add(sent)
    await session.flush()
    session.add(Item(
        url="https://e.com/story", title="Lab story", blurb="As the lab said.",
        blurb_spans=[{"t": "As the "},
                     {"t": "lab said", "u": "https://twitter.com/lab/status/4242?s=20"},
                     {"t": "."}],
        status=ItemStatus.INCLUDED, issue_id=sent.id, position=0, categories={}))
    issue, _ = await _today(session)
    await _pool(session, "https://x.com/lab/status/4242", "Lab: the post", 30,
                quick_take=True)

    text = await _preview(session, monkeypatch, issue)
    assert f'linked inside a story {_when(yday)} ("Lab story")' in _entry(
        text, "https://x.com/lab/status/4242", "QUICK TAKE CANDIDATES")


# --- the assembly editor sees it too ------------------------------------------


async def _sent_with_link(session, link: str, *, spans=None, days_ago: int = 1):
    """A SENT edition whose lead blurb links ``link`` inline → (run_date, issue)."""
    day = config.editorial_today() - timedelta(days=days_ago)
    sent = Issue(run_date=day, status=IssueStatus.SENT, subject="Digest: y")
    session.add(sent)
    await session.flush()
    session.add(Item(
        url=f"https://e.com/lead-{days_ago}", title="Yesterday's lead",
        blurb="As the assessment found, it attacked.",
        blurb_spans=spans or [{"t": "As the "}, {"t": "assessment", "u": link},
                              {"t": " found, it attacked."}],
        status=ItemStatus.INCLUDED, issue_id=sent.id, position=0, categories={}))
    await session.flush()
    return day, sent


async def test_the_assembly_editor_gets_a_seen_line_on_both_pools(session):
    yday, sent = await _sent_with_link(session, ANTHROPIC)
    linked = await _pool(session, ANTHROPIC, "Anthropic's assessment", 96)
    post = await _pool(session, "https://x.com/lab/status/77", "Lab: the post", 30,
                       quick_take=True)
    # The same tweet ran as a story under another spelling.
    session.add(Item(url="https://twitter.com/lab/status/77?s=20", title="Lab post story",
                     status=ItemStatus.INCLUDED, categories={}, issue_id=sent.id,
                     position=1))
    plain = await _pool(session, "https://e.com/fresh", "Fresh story", 90)
    await session.flush()
    got: dict = {}

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None,
                           *, quick_take_candidates=None, **kwargs):
            got.update({c.item_id: c.seen for c in [*candidates, *quick_take_candidates]})
            return await super().assemble(candidates, recent, target, trend_context,
                                          quick_take_candidates=quick_take_candidates,
                                          **kwargs)

    await assemble_issue(session, provider=_Provider())
    assert got[str(linked.id)] == {"kind": "story_link", "title": "Yesterday's lead",
                                   "date": yday.isoformat()}
    assert got[str(post.id)] == {"kind": "story", "title": "Lab post story",
                                 "date": yday.isoformat()}
    assert got[str(plain.id)] is None

    # The line the editor reads: ours outside the fence, the headline inside.
    user = prompts.format_assembly_user_prompt(
        [{"item_id": "1", "title": "t", "url": ANTHROPIC, "seen": got[str(linked.id)]}],
        [], 3,
        quick_take_candidates=[{"item_id": "2", "title": "p", "url": "u",
                                "seen": got[str(post.id)]}])
    assert (f"seen: linked inside our story of {yday.isoformat()}: "
            f"{prompts._fence("Yesterday's lead")}") in user
    assert f"seen: ran as our story of {yday.isoformat()}: " in user
    # ...and the system prompt says what each form means.
    system = prompts.assembly_system_prompt(3)
    assert 'may carry a "seen:" line' in system
    assert 'the same piece, so list it in "already_covered"' in system
    assert 'A linked page is NOT the piece we ran — never list it in' in system


async def test_a_link_no_reader_saw_tags_nothing(session, monkeypatch):
    """Only links the reader-facing renderer would draw count
    (``digest._checkin_update_spans``): spans that no longer reconstruct the
    stored blurb are stale, render as plain words, and tag nothing (#840
    review)."""
    await _sent_with_link(session, "https://e.com/stale", spans=[
        {"t": "Different words, "}, {"t": "stale", "u": "https://e.com/stale"}])
    issue, _ = await _today(session)
    await _pool(session, "https://e.com/stale", "Stale-linked row", 90)
    text = await _preview(session, monkeypatch, issue)
    assert "linked" not in _entry(text, "https://e.com/stale")


# --- the list is capped ---------------------------------------------------------


async def test_the_rejected_list_folds_past_the_cap_but_keeps_tips_and_reasons(
        session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_REJECTED_LIST_MAX", 3)
    issue, _ = await _today(session)
    rows = [await _pool(session, f"https://e.com/r{i}", f"Row {i}", 90 - i)
            for i in range(8)]
    rows[5].maintainer_pick = True
    issue.draft_snapshot = {"subject": issue.subject, "items": [], "quick_takes": [],
                            "passed_over": {str(rows[6].id): "thin"}}
    await session.flush()

    text = await _preview(session, monkeypatch, issue)
    block = text[text.index("REJECTED STORIES (reviewer-only"):]
    block = block[:block.index("─" * 60, 10)] if "─" * 60 in block[10:] else block
    listed = [f"https://e.com/r{i}" for i in range(8) if f"https://e.com/r{i}\n" in block]
    assert listed == [f"https://e.com/r{i}" for i in (0, 1, 2, 5, 6)]
    assert "YOUR TIP" in _entry(text, "https://e.com/r5")
    assert "Editor: thin" in _entry(text, "https://e.com/r6")
    assert "…and 3 more, scored 83–87, not listed." in block  # rows 3, 4 and 7
    assert "name a story or paste its URL to pull it in" in block

    monkeypatch.setattr(config, "REVIEW_REJECTED_LIST_MAX", 0)  # 0 = no cap
    text = await _preview(session, monkeypatch, issue)
    assert "https://e.com/r7" in text and "more, scored" not in text


async def test_the_quick_take_list_folds_past_the_cap_but_keeps_cards_and_tips(
        session, monkeypatch):
    """QUICK TAKE CANDIDATES is cut the way REJECTED STORIES is (2026-11-19,
    the maintainer's ask): the top N by
    score, plus a CHOSEN card and a maintainer tip wherever they rank, the
    rest folded into one count line. Through the real pool query."""
    monkeypatch.setattr(config, "REVIEW_QUICK_TAKE_LIST_MAX", 3)
    issue, _ = await _today(session)
    # Scored under the threshold, so the rows sit in this appendix only.
    rows = [await _pool(session, f"https://e.com/q{i}", f"Take {i}", 30 - i,
                        quick_take=True) for i in range(8)]
    rows[5].maintainer_pick = True
    issue.quick_takes = [{"url": "https://e.com/q6", "quote": "q"}]
    await session.flush()

    text = await _preview(session, monkeypatch, issue)
    head = "QUICK TAKE CANDIDATES (reviewer-only"
    block = text[text.index(head):]
    listed = [i for i in range(8) if f"https://e.com/q{i}\n" in block]
    assert listed == [0, 1, 2, 5, 6]
    assert "YOUR TIP" in _entry(text, "https://e.com/q5", "QUICK TAKE CANDIDATES")
    assert "CHOSEN" in _entry(text, "https://e.com/q6", "QUICK TAKE CANDIDATES")
    # Renumbered from 1, so a reply's "#5" is the card the preview shows as 5.
    assert "5. Take 6\n   https://e.com/q6" in block
    assert "…and 3 more, scored 23–27, not listed." in block  # rows 3, 4 and 7
    assert "name a post or paste its URL to card it." in block
    assert "REJECTED STORIES (reviewer-only" not in text

    monkeypatch.setattr(config, "REVIEW_QUICK_TAKE_LIST_MAX", 0)  # 0 = no cap
    text = await _preview(session, monkeypatch, issue)
    block = text[text.index(head):]
    assert "https://e.com/q7" in block and "more, scored" not in block
