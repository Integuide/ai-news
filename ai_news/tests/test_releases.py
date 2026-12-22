"""Notable AI Releases — the one-line release register (``Issue.releases``).

Every release in the candidate window as a standardised line — the name linked
to its announcement, the launch thread, the Artificial Analysis score and the
cached/in/out cost where read, a one-clause note — rendered between the news
and the Quick Takes, hidden when empty. Display-only snapshots like the cards;
a release any SENT edition listed is never listed again, while the same day's
stories and cards may cover it in depth.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select

from ai_news import config, digest
from ai_news.anomalies import drain_anomalies
from ai_news.archive_search import build_edition_doc, search
from ai_news.archive_tools import archive_toolkit, render_edition_block
from ai_news.editorial_memory import build_reviewer_rejections_context
from ai_news.llm import prompts
from ai_news.llm.provider import (
    AssembleCandidate,
    AssembledItem,
    AssembleResult,
    ReleasePick,
    ReviseInput,
    ReviseResult,
    StubProvider,
    _parse_releases,
    _parse_revise_releases,
    _RELEASE_NOTE_MAX,
)
from ai_news.models import (
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    Source,
)
from ai_news.pipeline import review
from ai_news.pipeline.assemble import (
    _attach_releases,
    _recent_issue_items,
    assemble_issue,
    exclude_sent_snapshots,
    listed_release_keys,
    mark_carded_items_included,
    match_release_line,
    release_keys,
    release_line_keys,
    sent_snapshot_keys,
    snapshot_keys,
)
from server import archive_routes

BLOG = "https://lab.example/blog/model-3-1"
THREAD = "https://x.com/lab/status/123456"


def _line(**kw) -> dict:
    d = {"name": "Model 3.1 Pro", "url": BLOG, "thread_url": THREAD,
         "aa_score": "AA Intelligence Index 68",
         "cost": "$0.30 / $3 / $15 per MTok", "kind": "frontier",
         "note": "Pushes the frontier on agentic coding.", "source_name": "Example Lab"}
    d.update(kw)
    return d


def _messages() -> str:
    return " | ".join(n["message"] for n in drain_anomalies())


async def _source(session, key="rel_src"):
    src = (await session.execute(select(Source).where(Source.key == key))).scalars().first()
    if src is None:
        src = Source(key=key, name="Feed", type="rss", url="http://feed")
        session.add(src)
        await session.flush()
    return src


async def _sent_issue(session, run_date: date, *, urls=(), **cols) -> Issue:
    issue = Issue(run_date=run_date, status=IssueStatus.SENT, subject="Sent",
                  sent_at=datetime(run_date.year, run_date.month, run_date.day,
                                   tzinfo=timezone.utc),
                  item_count=len(urls), **cols)
    session.add(issue)
    await session.flush()
    for pos, url in enumerate(urls):
        session.add(Item(url=url, title=f"Story {pos}", blurb="b", relevance_score=90,
                         categories={}, status=ItemStatus.INCLUDED,
                         issue_id=issue.id, position=pos))
    await session.flush()
    return issue


# --- keys ----------------------------------------------------------------------


def test_release_keys_cover_announcement_and_thread_under_any_spelling():
    keys = release_keys(_line())
    assert "lab.example/blog/model-3-1" in keys
    # The thread keys by tweet id too, so twitter.com / ?s=20 re-spellings match.
    assert keys & release_keys({"url": "https://twitter.com/lab/status/123456?s=20"})
    assert release_keys({"url": "", "thread_url": None}) == set()


# --- parsers ------------------------------------------------------------------


def test_parse_releases_validates_dedupes_and_caps(monkeypatch):
    monkeypatch.setattr(config, "RELEASES_MAX", 2)
    cands = [AssembleCandidate(item_id="1", title="Lab post", url=BLOG)]
    raw = [
        # A pool reference: the row supplies the url at attach.
        {"item_id": "1", "name": "Model 3.1 Pro", "note": "frontier", "kind": "frontier",
         "thread_url": "not-a-url", "aa_score": " AA  Intelligence Index 68 "},
        {"item_id": "9", "name": "Ghost", "url": "https://g", "note": "n"},   # unknown id
        {"item_id": None, "name": "No url", "note": "n"},                     # no url
        {"item_id": None, "url": "https://v.example/x", "note": "n"},         # no name
        {"item_id": None, "name": "No note", "url": "https://v.example/y"},   # no note
        {"item_id": None, "name": "Vid 2", "url": "https://v.example/vid", "note": "best video",
         "cost": "$0.35 per second", "kind": "video"},
        # The same release again — same name however spelled, same page.
        {"item_id": None, "name": "vid-2", "url": "https://v.example/vid?utm_source=x",
         "note": "dup"},
        {"item_id": None, "name": "Third", "url": "https://v.example/3", "note": "over cap"},
        "junk",
    ]
    out = _parse_releases(raw, cands)
    assert [(p.item_id, p.name, p.url) for p in out] == [
        ("1", "Model 3.1 Pro", None), (None, "Vid 2", "https://v.example/vid"),
    ]
    assert not out[0].thread_url                          # bad thread dropped from the line only
    assert out[0].aa_score == "AA Intelligence Index 68"  # whitespace collapsed
    assert out[1].cost == "$0.35 per second" and out[1].kind == "video"
    msgs = _messages()
    for reason in ("unknown item id", "without a real http(s) URL", "without a model name",
                   "without a note", "duplicates another entry", "over the 2-entry cap",
                   "not an object"):
        assert reason in msgs, reason

    # Malformed / null → [] (the usual day); switched off → [] quietly.
    assert _parse_releases(None, cands) == [] and _parse_releases("x", cands) == []
    monkeypatch.setattr(config, "RELEASES_MAX", 0)
    assert _parse_releases(raw, cands) == []


def test_parse_releases_clamps_the_note_and_sweeps_link_markup():
    raw = [{"item_id": None, "name": "Long", "url": "https://l.example/p",
            "note": "word " * 120}]
    (pick,) = _parse_releases(raw, [])
    assert len(pick.note) <= _RELEASE_NOTE_MAX + 1 and pick.note.endswith("…")
    # A reader never sees raw markdown: link markup degrades to its words and
    # a multi-line note collapses to one line (2026-09-22 auto-review).
    raw = [{"item_id": None, "name": "Linky", "url": "https://l.example/q",
            "note": "Cheapest at its tier —\nsee the [pricing page](https://l.example/pricing)."}]
    (pick,) = _parse_releases(raw, [])
    assert pick.note == "Cheapest at its tier — see the pricing page."


def test_parse_releases_dedupes_a_blog_post_and_its_thread_as_one_release():
    raw = [
        {"item_id": None, "name": "M", "url": "https://l.example/m", "note": "n",
         "thread_url": THREAD},
        {"item_id": None, "name": "m", "url": THREAD, "note": "n"},
    ]
    assert len(_parse_releases(raw, [])) == 1
    assert "duplicates another entry" in _messages()


def test_parse_revise_releases_is_tristate_and_accepts_relists():
    data = ReviseInput(
        subject="s", current_items=[{"item_id": "a"}], candidates=[], recent=[],
        feedback="fb", reply_links=[{"item_id": "x", "url": "https://x.com/l/status/1"}],
        releases=[_line()],
    )
    assert _parse_revise_releases(None, data) is None
    assert _parse_revise_releases("junk", data) is None
    assert _parse_revise_releases({"drop": True}, data) == {"drop": True}
    assert _parse_revise_releases({"items": "junk"}, data) is None
    # A replacement validating to nothing is no opinion, never a wipe.
    assert _parse_revise_releases({"items": [{"item_id": "zz", "name": "n"}]}, data) is None
    out = _parse_revise_releases({"items": [
        {"url": BLOG + "/", "cost": "$0.25 / $2.50 / $12 per MTok"},   # re-list, one field
        {"item_id": "x", "name": "Thread model", "note": "from the reply link"},
        {"item_id": "a", "name": "Kept story's model", "note": "a current item"},
    ]}, data)
    picks = out["items"]
    assert [p.url for p in picks][0] == BLOG + "/"
    assert picks[0].name is None and picks[0].note is None      # tri-state: kept at attach
    assert picks[0].cost == "$0.25 / $2.50 / $12 per MTok"
    assert picks[0].aa_score is None                            # absent → kept
    assert [p.item_id for p in picks[1:]] == ["x", "a"]
    # Present-and-empty CLEARS a figure ("take the score off"); a re-list by
    # the line's THREAD matches too (the attach step's two identities).
    out = _parse_revise_releases({"items": [{"url": THREAD, "aa_score": ""}]}, data)
    (p,) = out["items"]
    assert p.aa_score == "" and p.cost is None and p.name is None


# --- attach ---------------------------------------------------------------------


def test_attach_releases_refuses_listed_and_keeps_relist_fields():
    issue = Issue(run_date=date(2026, 6, 2), status=IssueStatus.DRAFT)
    listed = {k: date(2026, 6, 1)
              for k in release_line_keys({"url": "https://ran.example/m", "name": "Ran"})}
    picks = [
        ReleasePick(None, "Ran", "https://ran.example/m", "note"),
        # Listed by its THREAD under another spelling: refused too.
        ReleasePick(None, "Ran", "https://other.example/m", "note",
                    thread_url="https://twitter.com/x/status/1"),
        ReleasePick(None, "Fresh", "https://fresh.example/m", "note", kind="video"),
        ReleasePick(None, "fresh", "https://www.fresh.example/m/", "note"),
    ]
    listed.update({k: date(2026, 5, 30) for k in release_line_keys(
        {"url": "https://x.com/x/status/1", "name": "Ran"})})
    _attach_releases(issue, picks, {}, listed)
    assert [e["name"] for e in issue.releases] == ["Fresh"]
    msgs = _messages()
    assert "our 2026-06-01 edition already listed that release (ran.example)" in msgs
    assert "our 2026-05-30 edition already listed that release (other.example)" in msgs

    # Revise re-list: every omitted field is kept; a given one replaces; an
    # empty one CLEARS.
    issue.releases[0]["aa_score"] = "AA Intelligence Index 61"
    issue.releases[0]["thread_url"] = "https://x.com/f/status/5"
    previous = issue.releases
    _attach_releases(issue, [ReleasePick(None, None, "https://fresh.example/m", None,
                                         cost="$1 / $2 / $3 per MTok", aa_score="")],
                     {}, listed, stage="revise", previous=previous)
    (e,) = issue.releases
    assert e["name"] == "Fresh" and e["note"] == "note" and e["kind"] == "video"
    assert e["cost"] == "$1 / $2 / $3 per MTok"
    assert e["aa_score"] is None and e["thread_url"] == "https://x.com/f/status/5"
    # A re-list by the line's thread url resolves the same line.
    _attach_releases(issue, [ReleasePick(None, None, "https://x.com/f/status/5", None)],
                     {}, listed, stage="revise", previous=issue.releases)
    (e,) = issue.releases
    assert e["name"] == "Fresh" and e["url"] == "https://fresh.example/m"
    assert e["thread_url"] == "https://x.com/f/status/5"


def test_attach_releases_names_an_intra_list_duplicate_it_collapses():
    """The parser dedups entries AS WRITTEN, but attach resolves a re-list to
    the stored line — so a revise reply that re-lists one line twice, by its
    announcement AND by its thread, each with a different figure, collapses
    to one line here and the second correction is lost. The reviewer is told
    (#677 review: this was the one silent drop in the section)."""
    issue = Issue(run_date=date(2026, 6, 2), status=IssueStatus.DRAFT)
    previous = [_line()]
    _attach_releases(issue, [
        ReleasePick(None, None, BLOG, None, cost="$1 / $2 / $3 per MTok"),
        ReleasePick(None, None, THREAD, None, aa_score="AA Intelligence Index 70"),
    ], {}, {}, stage="revise", previous=previous)
    (e,) = issue.releases
    assert e["cost"] == "$1 / $2 / $3 per MTok"
    assert e["aa_score"] == "AA Intelligence Index 68"  # the second entry's edit was not applied
    msgs = _messages()
    assert "already on this edition's list (lab.example)" in msgs
    assert "only the first was applied" in msgs

    # Assembly: two pool picks whose rows resolve to one release (the blog
    # and its thread as separate ids) collapse the same visible way.
    issue = Issue(run_date=date(2026, 6, 2), status=IssueStatus.DRAFT)
    blog = Item(id=1, url=BLOG, title="Introducing Model 3.1", source_label="Example Lab")
    tweet = Item(id=2, url=THREAD, title="Post on X", source_label="X @lab")
    _attach_releases(issue, [
        ReleasePick("1", "Model 3.1 Pro", None, "frontier", thread_url=THREAD),
        ReleasePick("2", "Model 3.1 Pro", None, "frontier"),
    ], {"1": blog, "2": tweet}, {})
    assert [e["url"] for e in issue.releases] == [BLOG]
    assert "already on this edition's list (x.com)" in _messages()


def test_attach_releases_pool_pick_reads_the_row_and_never_drops_silently():
    issue = Issue(run_date=date(2026, 6, 2), status=IssueStatus.DRAFT)
    blog = Item(id=1, url=BLOG, title="Introducing Model 3.1", source_label="Example Lab")
    tweet = Item(id=2, url=THREAD, title="Post on X", source_label="X @lab")
    _attach_releases(issue, [
        ReleasePick("1", "Model 3.1 Pro", None, "frontier",
                    thread_url="https://x.com/lab/status/111"),
        # The pool row IS the launch thread and no announcement url was given:
        # the name links to the thread, which is also recorded as the thread.
        ReleasePick("2", "Thread-only model", None, "open weights", kind="open weights"),
        ReleasePick("7", "Ghost", None, "outside the pool"),
    ], {"1": blog, "2": tweet}, {})
    a, b = issue.releases
    assert a["url"] == BLOG and a["thread_url"] == "https://x.com/lab/status/111"
    assert a["source_name"] == "Example Lab"
    assert b["url"] == THREAD and b["thread_url"] == THREAD
    assert "named an item id outside the pool" in _messages()


# --- one post, several releases (2026-09-23) -----------------------------------------

DUO = "https://openai.example/index/introducing-sol-and-luna/"


def _sol(**kw) -> dict:
    return _line(**{"name": "GPT-6 Sol", "url": DUO, "thread_url": None, "kind": "mid-tier",
                    "cost": "— / $2 / $10 per MTok",
                    "note": "Half the price of its predecessor.", **kw})


def test_one_announcement_releasing_two_models_is_two_lines():
    """OpenAI announced GPT-6 Sol AND Luna in one post. Keyed on the url
    alone, Luna's line was a "duplicate" of Sol's — dropped at assembly, and
    again after the reviewer asked for it by name. The name tells them apart;
    the same name however spelled is still one release."""
    raw = [
        {"item_id": None, "name": "GPT-6 Sol", "url": DUO, "note": "mid-tier"},
        {"item_id": None, "name": "GPT-6 Luna", "url": DUO, "note": "budget tier"},
        {"item_id": None, "name": "gpt 6 sol", "url": DUO + "?utm_source=x", "note": "dup"},
    ]
    assert [p.name for p in _parse_releases(raw, [])] == ["GPT-6 Sol", "GPT-6 Luna"]
    assert "duplicates another entry" in _messages()

    issue = Issue(run_date=date(2026, 9, 23), status=IssueStatus.DRAFT)
    _attach_releases(issue, _parse_releases(raw, []), {}, {})
    assert [e["name"] for e in issue.releases] == ["GPT-6 Sol", "GPT-6 Luna"]
    assert all(e["url"] == DUO for e in issue.releases)


def test_revise_adds_a_second_release_from_a_post_already_on_the_list():
    """The 2026-09-23 reply: "add Luna as a standalone launch". The editor
    re-listed Sol (url + name, figures omitted) and added Luna from the same
    url; both must survive the parser AND the attach step, Sol keeping every
    stored field."""
    data = ReviseInput(subject="s", current_items=[], candidates=[], recent=[],
                       feedback="add Luna", releases=[_sol()])
    out = _parse_revise_releases({"items": [
        {"url": DUO, "name": "GPT-6 Sol"},
        {"url": DUO, "name": "GPT-6 Luna", "kind": "small/cheap",
         "cost": "$0.01 / $0.10 / $0.50 per MTok", "note": "Output price down 60%."},
    ]}, data)
    sol, luna = out["items"]
    assert sol.note is None and luna.note == "Output price down 60%."
    issue = Issue(run_date=date(2026, 9, 23), status=IssueStatus.ASSEMBLED)
    _attach_releases(issue, out["items"], {}, {}, stage="revise", previous=[_sol()])
    assert [(e["name"], e["cost"]) for e in issue.releases] == [
        ("GPT-6 Sol", "— / $2 / $10 per MTok"),
        ("GPT-6 Luna", "$0.01 / $0.10 / $0.50 per MTok"),
    ]
    assert issue.releases[0]["note"] == "Half the price of its predecessor."
    assert not _messages()


def test_the_once_ever_rule_refuses_the_same_release_not_its_sibling():
    """Keyed as ``listed_release_keys`` keys it — line keys refuse, bare post
    keys only notice: Sol again is refused; Luna from Sol's post is kept, but
    NOTED, since the same release under a new name would land there too."""
    issue = Issue(run_date=date(2026, 9, 24), status=IssueStatus.DRAFT)
    listed = {k: date(2026, 9, 23)
              for k in release_line_keys(_sol()) | release_keys(_sol())}
    _attach_releases(issue, [
        ReleasePick(None, "GPT-6 Sol", DUO, "again"),
        ReleasePick(None, "GPT-6 Luna", DUO, "first listing"),
    ], {}, listed)
    assert [e["name"] for e in issue.releases] == ["GPT-6 Luna"]
    msgs = _messages()
    assert "our 2026-09-23 edition already listed that release" in msgs
    assert ("shares its announcement with a line our 2026-09-23 edition listed "
            "under another name (openai.example)") in msgs
    assert "drop it by reply if it is the same one" in msgs


def test_revise_rename_keeps_the_figures_and_a_rewrite_reports_the_loss():
    """A rename with no note is the same line, end to end — every figure kept.
    A new name WITH a note is a new line (it has the shape of "drop Sol, add
    Luna", which must not inherit Sol's cost), so the old line's figures are
    gone — and the reviewer is told, not left to notice a blank (#684 review)."""
    data = ReviseInput(subject="s", current_items=[], candidates=[], recent=[],
                       feedback="fb", releases=[_sol()])
    out = _parse_revise_releases({"items": [{"url": DUO, "name": "GPT-6 Sol (API)"}]}, data)
    issue = Issue(run_date=date(2026, 9, 23), status=IssueStatus.ASSEMBLED)
    _attach_releases(issue, out["items"], {}, {}, stage="revise", previous=[_sol()])
    (e,) = issue.releases
    assert e["name"] == "GPT-6 Sol (API)"
    assert (e["cost"], e["kind"], e["note"]) == (
        "— / $2 / $10 per MTok", "mid-tier", "Half the price of its predecessor.")
    assert not _messages()

    out = _parse_revise_releases({"items": [
        {"url": DUO, "name": "GPT-6 Sol (API)", "note": "API-only for now."}]}, data)
    _attach_releases(issue, out["items"], {}, {}, stage="revise", previous=[_sol()])
    (e,) = issue.releases
    assert e["note"] == "API-only for now." and e["cost"] is None
    msgs = _messages()
    assert ("replaced by a differently-named line from the same announcement "
            "(openai.example)") in msgs
    assert "were not carried over" in msgs


def test_match_release_line_renames_the_only_line_and_refuses_to_guess():
    sol, luna = _sol(), _sol(name="GPT-6 Luna")
    # Same post, same name (any spelling) → that line; another name with a
    # note → a new release; no name → the post's only line.
    assert match_release_line({"url": DUO, "name": "gpt-6 sol"}, [sol, luna]) is sol
    assert match_release_line({"url": DUO, "name": "GPT-6 Astra", "note": "n"}, [sol]) is None
    assert match_release_line({"url": DUO}, [sol]) is sol
    # A new name and NO note on a post with one line is a rename.
    assert match_release_line({"url": DUO, "name": "OpenAI GPT-6 Sol"}, [sol]) is sol
    # Unnamed over two lines is ambiguous: no match, so the parser drops it
    # for want of a name instead of editing the wrong line.
    assert match_release_line({"url": DUO}, [sol, luna]) is None
    data = ReviseInput(subject="s", current_items=[], candidates=[], recent=[],
                       feedback="fb", releases=[sol, luna])
    assert _parse_revise_releases({"items": [{"url": DUO, "cost": "$1"}]}, data) is None
    assert "without a model name" in _messages()


# --- assembly wiring --------------------------------------------------------------


async def test_assemble_lists_releases_beside_their_story_and_refuses_relists(session):
    await _sent_issue(session, date(2026, 6, 1), releases=[_line(url="https://ran.example/m",
                                                                 name="Ran", thread_url=None)])
    src = await _source(session)
    news = Item(source_id=src.id, url=BLOG, title="Introducing Model 3.1",
                status=ItemStatus.SCORED, relevance_score=90, categories={})
    thread = Item(source_id=src.id, url=THREAD, title="Post on X", quick_take=True,
                  status=ItemStatus.SCORED, relevance_score=40, categories={})
    session.add_all([news, thread])
    await session.flush()

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, **kw):
            return AssembleResult(
                subject="Digest: model 3.1",
                items=[AssembledItem(item_id=str(news.id), blurb="lead")],
                releases=[
                    ReleasePick(str(news.id), "Model 3.1 Pro", None, "frontier",
                                thread_url=THREAD, aa_score="AA Intelligence Index 68"),
                    ReleasePick(None, "Ran", "https://ran.example/m", "listed yesterday"),
                    ReleasePick(None, "Vid 2", "https://v.example/vid", "best video",
                                kind="video"),
                ],
            )

    issue = await assemble_issue(session, provider=_Provider())
    assert issue.item_count == 1  # register lines are NOT counted as news
    assert [e["name"] for e in issue.releases] == ["Model 3.1 Pro", "Vid 2"]
    # The lead story's own release shares the day — no one-appearance drop.
    assert issue.releases[0]["url"] == BLOG and issue.releases[0]["thread_url"] == THREAD
    assert "our 2026-06-01 edition already listed that release (ran.example)" in _messages()

    # The preview's appendices TAG the thread row (it is in the email as the
    # register line) rather than hiding it — still promotable to a card.
    listed = review._issue_release_keys(issue)
    assert review._release_tag(listed, thread.url) == review._LISTED_RELEASE_TAG
    assert review._release_tag(listed, "https://elsewhere.example/p") == ""
    assert review._uncarded(issue, [thread]) == [thread]

    # Once sent, the lines are "published": the dedup list, the once-ever
    # map, the pool filter and the INCLUDED sweep all see them (the thread
    # row too — the register mentioned it).
    issue.status = IssueStatus.SENT
    await session.flush()
    recent = await _recent_issue_items(session, 5)
    assert {"title": "Vid 2", "url": "https://v.example/vid"} in recent
    listed = await listed_release_keys(session)
    assert listed[release_line_keys(
        {"url": "https://v.example/vid", "name": "Vid 2"}).pop()] == issue.run_date
    cards, pieces = snapshot_keys(issue)
    assert release_keys({"url": THREAD}) <= pieces
    marked = await mark_carded_items_included(session, issue)
    assert thread in marked
    await session.flush()
    await session.refresh(thread)
    assert thread.status == ItemStatus.INCLUDED and thread.issue_id is None
    again = Item(source_id=src.id, url="https://twitter.com/lab/status/123456?s=20",
                 title="Post on X", quick_take=True, status=ItemStatus.SCORED,
                 relevance_score=40, categories={})
    session.add(again)
    await session.flush()
    keys = await sent_snapshot_keys(session, 5)
    assert exclude_sent_snapshots([again], *keys) == []


# --- revise wiring ----------------------------------------------------------------


class _PatchProvider(StubProvider):
    def __init__(self, patch, items=None):
        super().__init__()
        self._patch, self._items = patch, items

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        assert data.releases is not None  # the lines reach the editor
        res = await super().revise(data, toolkit=toolkit)
        res.releases = self._patch
        if self._items is not None:
            res.items = self._items
        return res


async def _issue_with_line(session):
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.ASSEMBLED,
                  subject="AI News — test", item_count=1, releases=[_line()])
    session.add(issue)
    await session.flush()
    it = Item(url="http://e/0", title="Item 0", blurb="Blurb 0", relevance_score=90,
              status=ItemStatus.INCLUDED, issue_id=issue.id, position=0, categories={})
    c = ReviewComment(issue_id=issue.id, body="about the releases")
    session.add_all([it, c])
    await session.flush()
    return issue, it, c


async def test_apply_feedback_replaces_relists_drops_and_preserves_releases(session):
    issue, _, c = await _issue_with_line(session)
    patch = {"items": [
        ReleasePick(None, None, BLOG, None, cost="$0.25 / $2.50 / $12 per MTok"),
        ReleasePick(None, "Vid 2", "https://v.example/vid", "best video", kind="video"),
    ]}
    await review.apply_feedback(session, issue, _PatchProvider(patch), [c])
    assert [e["name"] for e in issue.releases] == ["Model 3.1 Pro", "Vid 2"]
    assert issue.releases[0]["cost"] == "$0.25 / $2.50 / $12 per MTok"
    assert issue.releases[0]["note"] == "Pushes the frontier on agentic coding."

    c.processed = False
    await review.apply_feedback(session, issue, _PatchProvider(None), [c])
    assert len(issue.releases) == 2  # no opinion

    c.processed = False
    await review.apply_feedback(session, issue, _PatchProvider({"drop": True}), [c])
    assert issue.releases is None


async def test_apply_feedback_release_replacement_lost_to_the_listed_check_keeps_previous(session):
    await _sent_issue(session, date(2026, 4, 2),
                      releases=[_line(url="https://ran.example/m", name="Ran")])
    issue, _, c = await _issue_with_line(session)
    ran = ReleasePick(None, "Ran", "https://ran.example/m", "note")
    await review.apply_feedback(session, issue, _PatchProvider({"items": [ran]}), [c])
    assert [e["url"] for e in issue.releases] == [BLOG]  # previous line kept
    assert "our 2026-04-02 edition already listed that release (ran.example)" in " ".join(
        n["message"] for n in (issue.ops_notes or []))


# --- rendering ----------------------------------------------------------------------


def _issue_for_render(**kw):
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.ASSEMBLED,
                  subject="AI News — test")
    items = [Item(url="https://e.com/1", title="Scheming evals", blurb="Why.",
                  relevance_score=92, categories={})]
    for k, v in kw.items():
        setattr(issue, k, v)
    return issue, items


def test_digest_renders_releases_between_news_and_quick_takes():
    issue, items = _issue_for_render(
        vibes="The column.",
        quick_takes=[{"title": "t", "url": "https://x.com/a/status/1", "quote": "A take.",
                      "blurb": None, "source_name": None, "author": "@a", "affiliation": None}],
        releases=[_line(), _line(name="Vid 2", url="https://v.example/vid", thread_url=None,
                                 aa_score=None, cost="$0.35 per second", kind="video",
                                 note="Best open video model.")],
        icymi=[{"title": "Old", "url": "https://old.example/p", "blurb": "why",
                "published": ""}],
    )
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert (text.index("Scheming evals") < text.index("NOTABLE AI RELEASES")
            < text.index("QUICK TAKES") < text.index("IN CASE YOU MISSED IT")
            < text.index("CLAUDE'S VIBES"))
    assert ("- Model 3.1 Pro · frontier · AA Intelligence Index 68 · $0.30 cached / $3 in / $15 out per MTok"
            " — Pushes the frontier on agentic coding.") in text
    assert f"  {BLOG}\n  Thread: {THREAD}" in text
    assert "- Vid 2 · video · $0.35 per second — Best open video model." in text
    assert "Thread:" in text.split("Vid 2")[0] and text.count("Thread:") == 1
    assert (html.index("Scheming evals") < html.index("Notable AI releases")
            < html.index("Quick takes") < html.index("In case you missed it"))
    assert f'<a href="{BLOG}"' in html and f'<a href="{THREAD}"' in html and ">thread</a>" in html
    assert "AA Intelligence Index 68" in html and "— Pushes the frontier" in html


def test_digest_releases_absent_when_unset_and_unsafe_urls_never_link():
    issue, items = _issue_for_render()
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "NOTABLE AI RELEASES" not in text and "Notable AI releases" not in html

    issue, items = _issue_for_render(releases=[
        _line(url="javascript:alert(1)", thread_url="javascript:alert(2)", name="Unsafe <b>"),
        "junk", {"name": "no url"},
    ])
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "Unsafe &lt;b&gt;" in html and "javascript" not in html.split("Unsafe")[1][:400]
    assert 'href="javascript' not in html and "no url" not in html


async def test_archive_issue_renders_releases(session):
    issue = await _sent_issue(session, date(2026, 6, 5), urls=["https://e/1"],
                              vibes="The closing column.",
                              quick_takes=[{"title": "t", "url": "https://x.example/status/1",
                                            "quote": "A one-liner.", "blurb": None,
                                            "source_name": None, "author": None,
                                            "affiliation": None}],
                              releases=[_line(), _line(name="Unsafe", url="javascript:alert(1)",
                                                       thread_url=None)])
    resp = await archive_routes.archive_issue(str(issue.id), session)
    html = resp.body.decode("utf-8")
    assert (html.index("Story 0") < html.index("Notable AI releases")
            < html.index("Quick takes") < html.index("Claude"))
    assert f'href="{BLOG}"' in html and "Model 3.1 Pro" in html
    assert f'href="{THREAD}"' in html and 'class="rel-thread"' in html
    assert "AA Intelligence Index 68" in html and "$0.30 cached / $3 in / $15 out per MTok" in html
    assert "Pushes the frontier on agentic coding." in html
    assert "Unsafe" in html and "javascript:alert" not in html
    # An absent / unsafe thread gets no "thread" link; the unsafe name is unlinked.
    assert html.count('class="rel-thread"') == 1
    assert '<span class="rel-name">Unsafe</span>' in html


# --- prompts + archive tools + search + memory ---------------------------------------


def test_prompts_carry_the_section():
    p = prompts.ASSEMBLY_SYSTEM_PROMPT
    assert '"releases"' in p and "{releases_max}" in p
    assert "Notable AI Releases" in p
    # The standardised line and its every field are spelled out.
    for field in ('"name"', '"url"', '"thread_url"', '"aa_score"', '"cost"', '"kind"',
                  '"note"'):
        assert field in p, field
    assert "artificialanalysis.ai" in p and "per \\\nMTok" in p or "per MTok" in p
    # Figures are read, never recalled; the note cap is the code's.
    assert "from memory is a fabrication" in p
    assert f"{_RELEASE_NOTE_MAX} characters" in p
    # A release shares the day with its own story — the one-appearance rule is waived.
    assert "STILL \\\ngets its line here" in p or "STILL gets its line here" in p
    r = prompts.REVISE_SYSTEM_PROMPT
    assert "CURRENT NOTABLE AI RELEASES" in r and '"releases"' in r
    assert "from memory is a fabrication" in r
    # The revise user prompt carries the block only when there are lines.
    kw = dict(subject="Digest: x", current_items=[], candidates=[], recent=[],
              feedback="fb")
    assert "CURRENT NOTABLE AI RELEASES" not in prompts.format_revise_user_prompt(**kw)
    user = prompts.format_revise_user_prompt(**kw, releases=[_line()])
    assert "CURRENT NOTABLE AI RELEASES" in user
    assert BLOG in user and THREAD in user  # fenced third-party spans
    assert "$0.30 / $3 / $15 per MTok" in user
    assert "note: Pushes the frontier on agentic coding." in user


async def test_archive_tools_search_and_memory_see_release_lines(session):
    issue = await _sent_issue(session, date(2026, 6, 3), urls=["https://e/1"],
                              releases=[_line(), "junk-entry"])
    kit = archive_toolkit(session)
    out = await kit.dispatch["search_archive"]({"query": "Model 3.1"})
    assert "notable release:" in out and "Model 3.1 Pro" in out and "2026-06-03" in out
    block = render_edition_block(issue, items=[])
    assert "Notable release: " in block and "Model 3.1 Pro" in block  # spans fenced
    assert "frontier · AA Intelligence Index 68" in block
    assert "thread: " in block and THREAD in block
    # The reader search indexes the line as its own passage kind.
    doc = build_edition_doc(issue, [])
    (p,) = [p for p in doc.passages if p.kind == "release"]
    assert p.heading == "Model 3.1 Pro" and "Intelligence Index 68" in p.meta
    assert search([doc], "agentic coding").total == 1
    # A drafted story the reviewer cut, but which shipped as a register line,
    # is not a rejection.
    issue.draft_snapshot = {"subject": "s", "items": [{"title": "Model 3.1", "url": BLOG}]}
    await session.flush()
    ctx = await build_reviewer_rejections_context(session)
    assert BLOG not in (ctx or "")



def test_release_cost_is_labelled_and_an_unknown_slot_dropped():
    """The editor writes "$cached / $in / $out per MTok" with "—" for an
    unknown price; "— / $2 / $10 per MTok" was undecodable for a reader."""
    from ai_news.digest import _release_figures, release_cost_text

    assert release_cost_text("— / $1.36 / $4.18 per MTok") == "$1.36 in / $4.18 out per MTok"
    assert release_cost_text("$0.10 / $2 / $10 per MTok") == "$0.10 cached / $2 in / $10 out per MTok"
    assert release_cost_text("free (open weights)") == "free (open weights)"
    assert release_cost_text("— / — / — per MTok") == ""
    assert _release_figures({"kind": "frontier", "cost": "— / $2 / $10 per MTok"}) == [
        "frontier", "$2 in / $10 out per MTok"]


def test_release_cost_outside_the_three_slot_form_passes_through():
    from ai_news.digest import release_cost_text

    assert release_cost_text("$3 / $15 per MTok") == "$3 / $15 per MTok"
    assert release_cost_text("Free") == "Free"
    assert release_cost_text("") == ""


def test_both_prompts_say_how_a_past_release_is_brought_up_to_date():
    # The editor may act on what it reads, but a past edition's line stays as
    # sent: an update goes to /releases alone, and both prompts say so (and
    # state the cap the parser holds them to) rather than leaving the editor
    # to find the refusal.
    from ai_news import config
    from ai_news.llm import prompts

    revise = " ".join(prompts.revise_system_prompt(2, 2).split())
    assembly = " ".join(prompts.assembly_system_prompt(5).split())
    assert "or when something you read today shows one of today's lines is wrong" in revise
    for text in (revise, assembly):
        assert '{"update": true, "name": "<the line\'s name as that edition listed it>"' in text
        assert '"source": "<the page you read the change on>"' in text
        assert f"at most {config.RELEASE_UPDATES_MAX}" in text
        assert "{updates_max}" not in text
    assert ("/releases shows it under that edition's line once this edition is sent, and "
            "nothing else does") in revise
