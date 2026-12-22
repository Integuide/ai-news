"""Updates to a past release (``Issue.release_updates``).

A release a past edition listed is never listed again, and a sent edition's
lines never change. When an editor learns something new about such a release
(a score or price published since, a correction), it gives an update: an entry
marked ``"update": true`` naming the past line, saying what changed and where
it read it. The update is stored on the edition being made, and /releases
shows it under the past line once that edition is visible. No other surface
reads it.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

from ai_news import config
from ai_news.anomalies import drain_anomalies
from ai_news.digest import render_issue_html, render_issue_text
from ai_news.llm import prompts
from ai_news.llm.provider import (
    ReleasePick,
    ReviseInput,
    ReviseResult,
    StubProvider,
    _parse_releases,
)
from ai_news.models import Issue, IssueStatus, Item, ItemStatus, ReviewComment
from ai_news.pipeline import review
from ai_news.pipeline.assemble import (
    UpdateTargets,
    _attach_releases,
    release_update_key,
    release_update_targets,
    update_is_new,
)
from server import archive_routes

BLOG = "https://lab.example/blog/model-3-1"
THREAD = "https://x.com/lab/status/123456"
AA = "https://artificialanalysis.ai/models/model-3-1"
LISTED = date(2026, 12, 10)
TODAY = date(2026, 12, 20)


def _line(**kw) -> dict:
    d = {"name": "Model 3.1 Pro", "url": BLOG, "thread_url": THREAD,
         "aa_score": "", "cost": "$0.30 / $3 / $15 per MTok", "kind": "frontier",
         "note": "Pushes the frontier on agentic coding.", "source_name": "Example Lab"}
    d.update(kw)
    return d


def _raw_update(**kw) -> dict:
    d = {"update": True, "name": "Model 3.1 Pro", "url": BLOG, "source": AA,
         "aa_score": "AA Intelligence Index 71", "note": "Artificial Analysis has now scored it."}
    d.update(kw)
    return d


def _pick(**kw) -> ReleasePick:
    d = dict(item_id=None, name="Model 3.1 Pro", url=BLOG,
             note="Artificial Analysis has now scored it.",
             aa_score="AA Intelligence Index 71", update=True, source_url=AA)
    d.update(kw)
    return ReleasePick(**d)


def _messages() -> str:
    return " | ".join(n["message"] for n in drain_anomalies())


async def _edition(session, run_date, *, status=IssueStatus.SENT, **cols) -> Issue:
    issue = Issue(run_date=run_date, status=status, subject="An edition", item_count=0,
                  sent_at=(datetime(run_date.year, run_date.month, run_date.day, 13,
                                    tzinfo=timezone.utc)
                           if status == IssueStatus.SENT else None), **cols)
    session.add(issue)
    await session.flush()
    return issue


def _targets(*lines, shown=None) -> UpdateTargets:
    return UpdateTargets(lines=list(lines), shown=dict(shown or {}))


# --- the grammar --------------------------------------------------------------


def test_an_update_parses_beside_the_lines_and_never_against_their_cap(monkeypatch):
    monkeypatch.setattr(config, "RELEASES_MAX", 1)
    monkeypatch.setattr(config, "RELEASE_UPDATES_MAX", 2)
    drain_anomalies()
    picks = _parse_releases([
        _raw_update(source=AA + "?utm_source=x&utm_medium=y"),
        {"name": "New A", "url": "https://a.example/a", "note": "new"},
        {"name": "New B", "url": "https://b.example/b", "note": "new"},
        _raw_update(name="Other", url="https://c.example/c"),
        _raw_update(name="Third", url="https://d.example/d"),
    ], [])
    assert [(p.name, p.update) for p in picks] == [
        ("Model 3.1 Pro", True), ("New A", False), ("Other", True)]
    assert picks[0].source_url == AA  # tracking params shed at the door
    assert picks[0].aa_score == "AA Intelligence Index 71" and picks[0].cost is None
    msgs = _messages()
    assert "over the 1-entry cap" in msgs and "an update over the 2-update cap" in msgs


def test_an_update_without_what_it_needs_is_dropped_and_said(monkeypatch):
    monkeypatch.setattr(config, "RELEASE_UPDATES_MAX", 9)
    drain_anomalies()
    picks = _parse_releases([
        _raw_update(name=""),
        _raw_update(name="B", url="javascript:alert(1)"),
        _raw_update(name="C", url="https://c.example/c", note=""),
        _raw_update(name="D", url="https://d.example/d", source="not a url"),
        _raw_update(name="E", url="https://e.example/e"),
        _raw_update(name="e", url="https://e.example/e"),  # the same release twice
    ], [])
    assert [p.name for p in picks] == ["E"]
    notes = drain_anomalies()
    assert [n["count"] for n in notes
            if n["message"].endswith("an update without the past line's url and name")] == [2]
    msgs = " | ".join(n["message"] for n in notes)
    assert "an update without a note saying what changed" in msgs
    assert "an update without the page it was read on (source)" in msgs
    assert "an update duplicates another update" in msgs


def test_only_a_true_update_flag_makes_an_update(monkeypatch):
    # "true" as text is a line like any other: the grammar is strict.
    picks = _parse_releases([_raw_update(update="true")], [])
    assert len(picks) == 1 and not picks[0].update


def test_updates_are_off_with_their_cap(monkeypatch):
    monkeypatch.setattr(config, "RELEASE_UPDATES_MAX", 0)
    drain_anomalies()
    assert _parse_releases([_raw_update()], []) == []
    assert "an update over the 0-update cap" in _messages()


# --- matching a past line --------------------------------------------------------


def test_an_update_is_stored_under_the_past_lines_own_name_and_url():
    issue = Issue(run_date=TODAY, subject="x")
    drain_anomalies()
    _attach_releases(issue, [_pick(name="model 3.1 PRO", url=THREAD + "?s=20")], {}, {},
                     targets=_targets((LISTED, _line())))
    assert issue.releases is None  # an update is never a line
    assert issue.release_updates == [{
        "name": "Model 3.1 Pro", "url": BLOG, "listed_on": "2026-12-10",
        "aa_score": "AA Intelligence Index 71", "cost": None, "kind": None,
        "note": "Artificial Analysis has now scored it.", "source_url": AA,
    }]
    assert _messages() == ""  # on assembly the preview shows it; no note


def test_an_update_from_a_pool_row_reads_its_page():
    row = Item(url=AA + "?utm_source=feed", title="AA scores Model 3.1", categories={})
    issue = Issue(run_date=TODAY, subject="x")
    _attach_releases(issue, [_pick(source_url=None, item_id="row1")], {"row1": row}, {},
                     targets=_targets((LISTED, _line())))
    assert issue.release_updates[0]["source_url"] == AA


def test_updates_it_cannot_place_are_dropped_and_said():
    issue = Issue(run_date=TODAY, subject="x")
    drain_anomalies()
    _attach_releases(issue, [
        _pick(name="Unknown", url="https://nowhere.example/x"),
        _pick(item_id="missing"),
        _pick(source_url="https://other.example/read"),
        _pick(source_url="https://third.example/read"),  # a second update to one line
        _pick(name="Sol", url="https://sol.example/s", source_url=AA),
    ], {}, {}, targets=_targets((LISTED, _line()),
                                (LISTED, _line(name="Sol", url="https://sol.example/s"))))
    assert [u["source_url"] for u in issue.release_updates] == [
        "https://other.example/read", AA]
    msgs = _messages()
    assert ("no line a past edition shows matches it; a release no edition listed is a "
            "new line, not an update (nowhere.example)") in msgs
    assert "it named an item id outside the pool" in msgs
    assert "it is a second update to one line (lab.example)" in msgs


# THE rule (update_is_new): an update must change what /releases already
# shows for its line. The line launched with a score of 71 and a price.
_LAUNCH = _line(aa_score="AA Intelligence Index 71", cost="$0.30 / $3 / $15 per MTok",
                kind="frontier")
_RULE = [
    # (what earlier sent updates showed, the update, is it new?)
    ({}, {"aa_score": "AA Index: 71"}, False),               # the launch score, reworded
    ({}, {"aa_score": "AA Intelligence Index 73"}, True),    # a new score
    ({}, {"cost": "$0.3 / $3.00 / $15"}, False),             # the launch price, respelled
    ({}, {"cost": "$0.20 / $2 / $10"}, True),                # a price cut
    ({}, {"kind": "Frontier"}, False),
    ({}, {"kind": "open weights"}, True),
    ({"figures": {"aa_score": "73"}}, {"aa_score": "73"}, False),  # repeats an update
    ({"figures": {"aa_score": "73"}}, {"aa_score": "71"}, True),   # back to the old score
    ({"figures": {"aa_score": "73"}}, {"aa_score": "73", "cost": "$0.30 / $3 / $15"}, False),
    ({"pages": {"artificialanalysis.ai/models/model-3-1"}}, {}, False),  # words, same page
    ({"pages": {"artificialanalysis.ai/models/model-3-1"}},
     {"source_url": "https://lab.example/errata"}, True),                # words, new page
    ({}, {}, True),                                                      # words, first time
]


def test_an_update_is_new_only_when_it_changes_what_the_page_shows():
    for shown, given, new in _RULE:
        update = {"source_url": AA, **given}
        assert update_is_new(_LAUNCH, update, shown) is new, (shown, given)


def test_a_refused_repeat_says_why():
    shown = {"figures": {"aa_score": "71"}, "pages": {"artificialanalysis.ai/models/model-3-1"}}
    drain_anomalies()
    issue = Issue(run_date=TODAY, subject="x")
    _attach_releases(issue, [_pick(aa_score="aa intelligence  index: 71")], {}, {},
                     targets=_targets((LISTED, _line()),
                                      shown={release_update_key(_line()): shown}))
    assert issue.release_updates is None
    assert ("it changes nothing /releases already shows for that line (the same figures, "
            "or a page an earlier update was read on)") in _messages()


def test_an_update_to_a_sibling_model_never_lands_on_the_listed_one():
    # One post announced Pro and Flash; an edition listed only Pro.
    issue = Issue(run_date=TODAY, subject="x")
    drain_anomalies()
    _attach_releases(issue, [_pick(name="Model 3.1 Flash", cost="$0.01 / $0.10 / $0.40",
                                   note="Flash's price is now published.")],
                     {}, {}, targets=_targets((LISTED, _line())))
    assert issue.release_updates is None
    assert "no line a past edition shows matches it" in _messages()


def test_odd_shapes_from_the_model_are_dropped_not_raised(monkeypatch):
    monkeypatch.setattr(config, "RELEASE_UPDATES_MAX", 9)
    drain_anomalies()
    picks = _parse_releases([
        _raw_update(source=[AA, "https://lab.example/pricing"]),
        _raw_update(name="B", url=["https://b.example/b"]),
        {"name": "Line", "url": 123, "note": "n"},
    ], [])
    assert picks == []
    msgs = _messages()
    assert "an update without the page it was read on (source)" in msgs
    assert "an update without the past line's url and name" in msgs
    assert "entry without a real http(s) URL" in msgs

def test_with_no_targets_every_update_is_refused():
    issue = Issue(run_date=TODAY, subject="x")
    drain_anomalies()
    _attach_releases(issue, [_pick()], {}, {})
    assert issue.release_updates is None
    assert "no line a past edition shows matches it" in _messages()


def test_a_refused_relist_says_an_update_is_the_way():
    issue = Issue(run_date=TODAY, subject="x")
    drain_anomalies()
    listed = {k: LISTED for k in __import__("ai_news.pipeline.assemble", fromlist=["x"])
              .release_line_keys(_line())}
    _attach_releases(issue, [ReleasePick(None, "Model 3.1 Pro", BLOG, "again")], {}, listed)
    assert issue.releases is None
    assert ("our 2026-12-10 edition already listed that release (lab.example); what has "
            "changed since can go in as an update to that line") in _messages()


async def test_targets_are_visible_lines_and_sent_updates(session, monkeypatch):
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 12, 1), raising=False)
    await _edition(session, date(2026, 11, 30), releases=[_line(name="Hidden")])
    await _edition(session, LISTED, releases=[_line()])
    await _edition(session, date(2026, 12, 11), status=IssueStatus.IN_REVIEW,
                   releases=[_line(name="Draft")])
    made = {"name": "Model 3.1 Pro", "url": BLOG, "listed_on": "2026-12-10",
            "note": "n", "source_url": AA}
    await _edition(session, date(2026, 12, 12), release_updates=[dict(made, aa_score="73")])
    await _edition(session, date(2026, 12, 14), release_updates=[dict(made, aa_score="75")])
    await _edition(session, date(2026, 12, 13), status=IssueStatus.IN_REVIEW,
                   release_updates=[dict(made, source_url="https://other.example/r")])
    targets = await release_update_targets(session)
    assert [(d, e["name"]) for d, e in targets.lines] == [(LISTED, "Model 3.1 Pro")]
    # Only SENT editions' updates count as shown, the later figure winning.
    assert targets.shown == {release_update_key(made): {
        "figures": {"aa_score": "75"}, "pages": {"artificialanalysis.ai/models/model-3-1"}}}


# --- revise ----------------------------------------------------------------------------


class _Patch(StubProvider):
    def __init__(self, patch):
        super().__init__()
        self._patch, self.seen = patch, None

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        self.seen = data
        res = await super().revise(data, toolkit=toolkit)
        res.releases = self._patch
        return res


async def test_revise_adds_keeps_and_drops_an_update(session):
    await _edition(session, LISTED, releases=[_line()])
    today_line = _line(name="Vid 2", url="https://v.example/vid", kind="video")
    issue = await _edition(session, TODAY, status=IssueStatus.ASSEMBLED, releases=[today_line])
    c = ReviewComment(issue_id=issue.id, body="Artificial Analysis scored 3.1 Pro: add it")
    session.add_all([c, Item(url="http://e/0", title="Item 0", blurb="b", relevance_score=90,
                             status=ItemStatus.INCLUDED, issue_id=issue.id, position=0,
                             categories={})])
    await session.flush()
    relist = ReleasePick(None, None, "https://v.example/vid", None)

    await review.apply_feedback(session, issue, _Patch({"items": [relist, _pick()]}), [c])
    assert [e["name"] for e in issue.releases] == ["Vid 2"]
    assert [u["listed_on"] for u in issue.release_updates] == ["2026-12-10"]
    notes = " ".join(n["message"] for n in issue.ops_notes or [])
    assert ("a release update was added to our 2026-12-10 edition's line (lab.example); "
            "/releases shows it under that line once this edition is sent") in notes

    # The next revise sees it, and keeping the field out of the reply keeps it.
    c.processed = False
    provider = _Patch(None)
    await review.apply_feedback(session, issue, provider, [c])
    assert provider.seen.release_updates == issue.release_updates
    assert len(issue.release_updates) == 1

    # A replacement that leaves it out drops it, and says so.
    c.processed = False
    await review.apply_feedback(session, issue, _Patch({"items": [relist]}), [c])
    assert issue.release_updates is None and [e["name"] for e in issue.releases] == ["Vid 2"]
    notes = " ".join(n["message"] for n in issue.ops_notes or [])
    assert ("1 release update this edition had for /releases is not in the revised list "
            "(left out, or refused as noted), so /releases will not show it") in notes

    # Dropping the section drops its updates too.
    c.processed = False
    await review.apply_feedback(session, issue, _Patch({"items": [relist, _pick()]}), [c])
    c.processed = False
    await review.apply_feedback(session, issue, _Patch({"drop": True}), [c])
    assert issue.releases is None and issue.release_updates is None


async def test_a_relisted_update_keeps_the_figures_it_omits(session):
    await _edition(session, LISTED, releases=[_line()])
    issue = await _edition(session, TODAY, status=IssueStatus.ASSEMBLED,
                           releases=[_line(name="Vid 2", url="https://v.example/vid")])
    c = ReviewComment(issue_id=issue.id, body="tighten the releases")
    session.add_all([c, Item(url="http://e/0", title="Item 0", blurb="b", relevance_score=90,
                             status=ItemStatus.INCLUDED, issue_id=issue.id, position=0,
                             categories={})])
    await session.flush()
    relist = ReleasePick(None, None, "https://v.example/vid", None)
    await review.apply_feedback(session, issue, _Patch({"items": [relist, _pick(cost="$1 / $2")]}),
                                [c])
    drain_anomalies()
    issue.ops_notes = None

    # Re-listed with no figures and the same note: kept whole, and no note.
    c.processed = False
    bare = _pick(aa_score=None)
    await review.apply_feedback(session, issue, _Patch({"items": [relist, bare]}), [c])
    assert issue.release_updates[0]["aa_score"] == "AA Intelligence Index 71"
    assert issue.release_updates[0]["cost"] == "$1 / $2"
    assert "a release update was" not in " ".join(n["message"] for n in issue.ops_notes or [])

    # Read on another page, it replaces the update: the old page's figures
    # are not carried over, and the note says so.
    c.processed = False
    other = _pick(aa_score=None, source_url="https://lab.example/pricing", cost="$1 / $3")
    await review.apply_feedback(session, issue, _Patch({"items": [relist, other]}), [c])
    assert issue.release_updates[0]["aa_score"] is None
    assert issue.release_updates[0]["cost"] == "$1 / $3"
    assert ("a release update was replaced, from another page (its figures not carried "
            "over), on our 2026-12-10 edition's line") in " ".join(
        n["message"] for n in issue.ops_notes or [])
    c.processed = False
    await review.apply_feedback(session, issue, _Patch({"items": [relist, _pick(cost="$1 / $2")]}),
                                [c])

    # A figure given as "" is taken off, and the change is noted.
    c.processed = False
    await review.apply_feedback(session, issue, _Patch({"items": [relist, _pick(aa_score=None,
                                                                                 cost="")]}), [c])
    assert issue.release_updates[0]["cost"] is None
    assert issue.release_updates[0]["aa_score"] == "AA Intelligence Index 71"
    assert ("a release update was changed on our 2026-12-10 edition's line (lab.example)"
            in " ".join(n["message"] for n in issue.ops_notes or []))


def test_the_revise_prompt_lists_the_current_updates():
    update = {"name": "Model 3.1 Pro", "url": BLOG, "listed_on": "2026-12-10",
              "aa_score": "AA Intelligence Index 71", "note": "Artificial Analysis has now scored it.",
              "source_url": AA}
    text = prompts.format_revise_user_prompt("s", [], [], [], "fb", release_updates=[update])
    assert "CURRENT NOTABLE AI RELEASES" in text
    assert "1. update: true (to the line our 2026-12-10 edition listed)" in text
    assert "note: Artificial Analysis has now scored it." in text
    shown = text.split("1. update: true")[1].split("note:")[0]
    assert shown.count("<external_content>") == 6  # every third-party span fenced


# --- the reviewer ------------------------------------------------------------------


def test_the_preview_shows_each_update_the_email_does_not_carry():
    issue = Issue(run_date=TODAY, subject="Digest: x", releases=[_line(name="Vid 2")],
                  release_updates=[{
                      "name": "Model 3.1 Pro", "url": BLOG, "listed_on": "2026-12-10",
                      "aa_score": "AA Intelligence Index 71", "cost": None, "kind": None,
                      "note": "Artificial Analysis has now scored it.", "source_url": AA}])
    _, text = review.render_preview(
        issue, [], deadline=datetime(2026, 12, 19, 22, tzinfo=timezone.utc),
        subscriber_count=1, token="tok")
    block = text[text.index("RELEASE UPDATES (for /releases only"):]
    assert "1. Model 3.1 Pro (listed 2026-12-10)" in block
    assert "What changed: Artificial Analysis has now scored it." in block
    assert "Score: AA Intelligence Index 71" in block and f"Read on: {AA}" in block
    assert "Artificial Analysis has now scored it." not in render_issue_text(issue, [])


# --- /releases ----------------------------------------------------------------------


def _made(**kw) -> dict:
    d = {"name": "Model 3.1 Pro", "url": BLOG, "listed_on": "2026-12-10",
         "aa_score": "AA Intelligence Index 71", "cost": None, "kind": None,
         "note": "Artificial Analysis has now scored it.", "source_url": AA}
    d.update(kw)
    return d


async def _page(session) -> str:
    resp = await archive_routes.releases(session)
    assert resp.status_code == 200
    return resp.body.decode("utf-8")


async def test_the_page_shows_an_update_once_the_edition_that_made_it_is_visible(session):
    await _edition(session, LISTED, releases=[_line()])
    later = await _edition(session, TODAY, status=IssueStatus.IN_REVIEW,
                           release_updates=[_made()])
    html = await _page(session)
    assert "Artificial Analysis has now scored it." not in html  # not yet sent

    later.status = IssueStatus.SENT
    await session.flush()
    html = await _page(session)
    block = html[html.index('<article class="rel">'):]
    block = block[:block.index("</article>")]
    assert '<div class="rel-update"><span class="rel-label">Updated 20 Dec</span>' in block
    assert '<p class="rel-note">Artificial Analysis has now scored it.</p>' in block
    assert '<span class="rel-label">Score</span> AA Index 71' in block
    assert f'<a class="rel-thread" href="{AA}" target="_blank"' in block
    # The launch-day facts stand above it, as that edition sent them.
    assert block.index("$0.30") < block.index("Updated 20 Dec")
    # The edition that made it doesn't carry it, nor does the one it updates.
    for issue in (later,):
        assert "Artificial Analysis has now scored it." not in render_issue_html(issue, [], "")


async def test_an_update_goes_under_its_own_line_only(session):
    await _edition(session, LISTED, releases=[_line(), _line(name="Sol", url="https://sol.example/s")])
    await _edition(session, date(2026, 12, 11), releases=[_line(name="Model 3.1 Pro",
                                                                  url="https://re.example/r")])
    await _edition(session, TODAY, release_updates=[
        _made(), _made(listed_on="2026-12-09", note="Under no line on the 9th.")])
    html = await _page(session)
    assert html.count("Updated 20 Dec") == 1 and "Under no line" not in html
    blocks = html.split('<article class="rel">')[1:]
    holding = [b for b in blocks if "Updated 20 Dec" in b.split("</article>")[0]]
    assert len(holding) == 1 and f'href="{BLOG}"' in holding[0]


async def test_an_update_escapes_its_text_and_never_links_an_unsafe_source(session):
    await _edition(session, LISTED, releases=[_line()])
    await _edition(session, TODAY, release_updates=[
        _made(note="<script>x</script> now open", kind="open weights",
              source_url="javascript:alert(1)")])
    html = await _page(session)
    assert "<script>x</script>" not in html and "&lt;script&gt;x&lt;/script&gt; now open" in html
    assert "javascript:" not in html and ">Source<" not in html
    assert '<span class="rel-kind">open weights</span>' in html


async def test_an_update_from_a_later_year_says_its_year(session):
    await _edition(session, LISTED, releases=[_line()])
    await _edition(session, date(2027, 1, 3), release_updates=[_made()])
    html = await _page(session)
    assert '<span class="rel-label">Updated 3 Jan 2027</span>' in html


async def test_a_stored_update_nobody_wrote_cannot_break_the_page(session):
    await _edition(session, LISTED, releases=[_line()])
    await _edition(session, TODAY, release_updates=[
        "not a dict", {"listed_on": "2026-12-10", "url": ["x"], "name": 5},
        _made(note=["a", "list"]),
        _made(source_url=["https://x.example"]),
    ])
    html = await _page(session)
    assert html.count('<div class="rel-update">') == 2  # the two naming the line
    assert ">Source<" not in html.split('<div class="rel-update">')[2]
