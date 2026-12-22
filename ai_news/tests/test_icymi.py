"""In Case You Missed It — the rare older-piece section (``Issue.icymi``).

An OLDER piece whose salience has risen since it was published and which no
edition has ever covered: display-only snapshots like the Quick Take cards,
rendered between the quick takes and the check-ins, hidden on the usual day.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select

from ai_news import config, digest
from ai_news.anomalies import drain_anomalies
from ai_news.archive_tools import archive_toolkit, render_edition_block
from ai_news.llm import prompts
from ai_news.llm.provider import (
    AssembleCandidate,
    AssembledItem,
    AssembleResult,
    IcymiPick,
    ReviseInput,
    ReviseResult,
    RevisedItem,
    StubProvider,
    _parse_icymi,
    _parse_revise_icymi,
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
    _attach_icymi,
    _recent_issue_items,
    assemble_issue,
    coverage_key,
    covered_urls,
)
from server import archive_routes

OLD_URL = "https://lab.example/research/selection-models"


def _entry(**kw) -> dict:
    d = {"title": "Personal selection models", "url": OLD_URL,
         "blurb": "What it established, and why it is back.", "blurb_spans": None,
         "source_name": "Example Lab", "author": None, "affiliation": None,
         "published": "February 2026"}
    d.update(kw)
    return d


def _messages() -> str:
    return " | ".join(n["message"] for n in drain_anomalies())


async def _source(session, key="icymi_src"):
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


# --- coverage key -------------------------------------------------------------


def test_coverage_key_normalises_the_obvious_variants():
    base = coverage_key("https://lab.example/research/paper")
    assert base == "lab.example/research/paper"
    assert coverage_key("http://www.lab.example/research/paper/#abstract") == base
    assert coverage_key("https://lab.example/research/paper?utm_source=x") == base
    # arXiv: the pdf link and a version suffix are the same paper as /abs/.
    assert (coverage_key("https://arxiv.org/pdf/2602.01234v2")
            == coverage_key("https://arxiv.org/abs/2602.01234")
            == "arxiv.org/abs/2602.01234")
    # A query that IS the identity stays.
    assert coverage_key("https://youtube.com/watch?v=abc") == "youtube.com/watch?v=abc"
    assert coverage_key("") == "" and coverage_key(None) == ""


# --- parsers ------------------------------------------------------------------


def test_parse_icymi_validates_dedupes_and_caps(monkeypatch):
    monkeypatch.setattr(config, "ICYMI_MAX", 2)
    cands = [AssembleCandidate(item_id="1", title="Tipped paper", url="https://t.example/p")]
    quick = [AssembleCandidate(item_id="q", title="Take", url="https://x.com/a/status/1")]
    raw = [
        {"item_id": "1", "blurb": "why now", "published": "Feb 2026"},
        {"item_id": "zzz", "blurb": "invented id"},
        {"item_id": None, "url": "https://p.example/paper", "title": "Paper",
         "source_name": "Lab", "blurb": "cited in [the new post](https://r.example/post)"},
        {"item_id": None, "url": "https://p.example/paper", "title": "Dup", "blurb": "b"},
        {"item_id": None, "url": "not-a-url", "title": "t", "blurb": "b"},
        {"item_id": None, "url": "https://p.example/notitle", "blurb": "b"},
        {"item_id": None, "url": "https://p.example/nonote", "title": "t"},
        {"item_id": "q", "blurb": "third — over the cap"},
    ]
    out = _parse_icymi(raw, cands, quick)
    assert [(p.item_id, p.url) for p in out] == [("1", None), (None, "https://p.example/paper")]
    assert out[0].published == "Feb 2026" and out[0].blurb == "why now"
    assert out[1].title == "Paper" and out[1].source_name == "Lab"
    # The why-now note keeps its inline link as spans (the blurb contract).
    assert out[1].blurb == "cited in the new post"
    assert [s.get("u") for s in out[1].blurb_spans if s.get("u")] == ["https://r.example/post"]
    msgs = _messages()
    for reason in ("unknown item id", "duplicates another entry",
                   "without a real http(s) URL", "without a title",
                   "without a why-now note", "over the 2-entry cap"):
        assert reason in msgs, reason
    # Malformed / absent → no section, no noise.
    assert _parse_icymi(None, cands) == []
    assert _parse_icymi({"item_id": "1"}, cands) == []
    # 0 turns the section off — quietly: an operator who switched it off must
    # not get OPERATIONAL NOTES about entries "over the 0-entry cap".
    monkeypatch.setattr(config, "ICYMI_MAX", 0)
    assert _parse_icymi(raw[:1], cands) == []
    assert _messages() == ""


def test_parse_revise_icymi_is_tristate_and_accepts_relists():
    data = ReviseInput(
        subject="S", current_items=[{"item_id": "a"}], candidates=[{"item_id": "c"}],
        recent=[], feedback="", icymi=[_entry()],
        quick_takes=[{"item_id": "card", "url": "https://x.com/a/status/1"}],
    )
    assert _parse_revise_icymi(None, data) is None
    assert _parse_revise_icymi("x", data) is None
    assert _parse_revise_icymi({}, data) is None
    assert _parse_revise_icymi({"items": "junk"}, data) is None
    assert _parse_revise_icymi({"drop": True}, data) == {"drop": True}
    # A current entry re-listed by url needs neither title nor note (tri-state
    # note: absent keeps the stored one).
    out = _parse_revise_icymi({"items": [{"url": OLD_URL}]}, data)
    assert out["items"][0].url == OLD_URL and out["items"][0].blurb is None
    # Any id the revise call saw validates — a candidate, a current item, a card.
    out = _parse_revise_icymi(
        {"items": [{"item_id": "c", "blurb": "n"}, {"item_id": "card", "blurb": "n"},
                   {"item_id": "a", "blurb": "n"}]}, data)
    assert [p.item_id for p in out["items"]] == ["c", "card", "a"]
    # A replacement validating to nothing is no opinion, never a wipe.
    assert _parse_revise_icymi({"items": [{"item_id": "nope", "blurb": "n"}]}, data) is None
    assert "unknown item id" in _messages()


# --- attach ---------------------------------------------------------------------


def test_attach_icymi_keeps_a_named_repeat_and_refuses_a_double_appearance():
    """A piece an edition already ran is kept (since 2026-10-25 — the
    maintainer: "allow anything there, even if we've covered it before, but
    a really high bar"), with the edition named to the reviewer; the same
    piece twice in ONE edition is still refused."""
    issue = Issue(run_date=date(2026, 9, 8), status=IssueStatus.DRAFT)
    covered = {coverage_key("https://ran.example/p"): date(2026, 6, 1)}
    picks = [
        IcymiPick(None, "note", url="https://www.ran.example/p/", title="Ran before"),
        IcymiPick(None, "note", url="https://today.example/story", title="Today's story"),
        IcymiPick(None, "why now", url="https://new.example/paper", title="New",
                  source_name="Lab", published="February 2026"),
        IcymiPick(None, "again", url="https://new.example/paper?utm_source=a", title="Dup"),
    ]
    _attach_icymi(issue, picks, {}, covered, {"https://today.example/story"})
    assert [e["url"] for e in issue.icymi] == [
        "https://www.ran.example/p/", "https://new.example/paper"]
    assert issue.icymi[1] == {
        "title": "New", "url": "https://new.example/paper", "blurb": "why now",
        "blurb_spans": None, "source_name": "Lab", "author": None,
        "affiliation": None, "published": "February 2026",
    }
    msgs = _messages()
    assert ("repeats a piece our 2026-06-01 edition already ran (www.ran.example)"
            " — kept") in msgs
    assert "already runs in this edition as a story or quote card" in msgs


def test_attach_icymi_pool_pick_reads_the_row_and_relist_keeps_the_note():
    issue = Issue(run_date=date(2026, 9, 8), status=IssueStatus.DRAFT)
    row = Item(url="https://t.example/paper", title="Tipped paper", categories={},
               author="Grace et al.", author_affiliation="UK AISI",
               source_label="arXiv", published_at=datetime(2026, 2, 10, tzinfo=timezone.utc))
    _attach_icymi(issue, [IcymiPick("r", "why now")], {"r": row}, {}, set())
    (e,) = issue.icymi
    assert e["title"] == "Tipped paper" and e["author"] == "Grace et al."
    assert e["affiliation"] == "UK AISI" and e["source_name"] == "arXiv"
    assert e["published"] == "February 2026"  # derived from the row's date

    # Revise re-list: the entry keeps everything it doesn't restate.
    previous = [_entry(blurb="kept note", published="2025")]
    _attach_icymi(issue, [IcymiPick(None, None, url=OLD_URL)], {}, {}, set(),
                  stage="revise", previous=previous)
    assert issue.icymi[0]["blurb"] == "kept note"
    assert issue.icymi[0]["title"] == "Personal selection models"
    assert issue.icymi[0]["published"] == "2025"
    _attach_icymi(issue, [IcymiPick(None, "new note", url=OLD_URL, published="Feb 2025")],
                  {}, {}, set(), stage="revise", previous=previous)
    assert issue.icymi[0]["blurb"] == "new note" and issue.icymi[0]["published"] == "Feb 2025"
    # Nothing usable → None (no section), never [].
    _attach_icymi(issue, [], {}, {}, set())
    assert issue.icymi is None


def test_attach_icymi_never_drops_silently():
    """The apply-side pool and the parser's id set are built separately; a
    miss, or a note-less entry, lands in OPERATIONAL NOTES rather than
    vanishing under a revise note that says it shipped."""
    issue = Issue(run_date=date(2026, 9, 8), status=IssueStatus.DRAFT)
    _attach_icymi(issue, [IcymiPick("nope", "why now")], {}, {}, set(), stage="revise")
    assert issue.icymi is None
    assert "the editor named an item id outside the pool" in _messages()

    # An explicit "" on a re-list is "no new note", not a clear.
    previous = [_entry(blurb="kept note")]
    _attach_icymi(issue, [IcymiPick(None, "", url=OLD_URL)], {}, {}, set(),
                  stage="revise", previous=previous)
    assert issue.icymi[0]["blurb"] == "kept note"
    assert _messages() == ""

    # A note-less entry that is not a re-list is dropped in the open.
    _attach_icymi(issue, [IcymiPick(None, " ", url="https://new.example/p", title="New")],
                  {}, {}, set())
    assert issue.icymi is None
    assert "it carried no why-now note (new.example)" in _messages()


# --- assembly wiring --------------------------------------------------------------


async def test_assemble_attaches_editor_found_entries_and_names_a_repeat(session):
    await _sent_issue(session, date(2026, 6, 1), urls=["https://ran.example/paper"])
    src = await _source(session)
    news = Item(source_id=src.id, url="http://x/news", title="Real news",
                status=ItemStatus.SCORED, relevance_score=90, categories={})
    session.add(news)
    await session.flush()

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, **kw):
            return AssembleResult(
                subject="Digest: real news",
                items=[AssembledItem(item_id=str(news.id), blurb="lead")],
                icymi=[
                    IcymiPick(None, "why now", url="https://ran.example/paper", title="Ran"),
                    IcymiPick(None, "why now", url="https://old.example/paper",
                              title="Old paper", source_name="Lab", published="February 2026"),
                ],
            )

    issue = await assemble_issue(session, provider=_Provider())
    assert issue.item_count == 1  # entries are NOT counted as news
    assert [e["url"] for e in issue.icymi] == [
        "https://ran.example/paper", "https://old.example/paper"]
    assert "repeats a piece our 2026-06-01 edition already ran" in _messages()

    # Once sent, the entry is "published" for the dedup list too.
    issue.status = IssueStatus.SENT
    await session.flush()
    recent = await _recent_issue_items(session, 5)
    assert {"title": "Old paper", "url": "https://old.example/paper"} in recent
    # …and the whole-history covered map knows it.
    assert coverage_key("https://old.example/paper") in await covered_urls(session)

    # Day 2: the same piece turns up in the pool again (say, tipped again,
    # ingested as the pdf variant). Since 2026-09-17 the standing pool filter
    # (assemble.exclude_sent_snapshots, keyed by coverage_key for ICYMI) keeps
    # it out of every pool: the editor never sees it, and neither does the
    # reviewer's REJECTED STORIES appendix — no retirement needed. The row
    # itself is left alone (SCORED, unattached).
    again = Item(source_id=src.id, url="https://old.example/paper?utm=x", title="Old paper",
                 status=ItemStatus.SCORED, relevance_score=90, categories={})
    again.url = "https://www.old.example/paper"  # a www. re-spelling — coverage_key folds it
    session.add(again)
    await session.flush()
    seen: list[str] = []

    class _Day2(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, **kw):
            seen.extend(c.url for c in candidates)
            return await super().assemble(candidates, recent, target, trend_context, **kw)

    day2 = await assemble_issue(session, provider=_Day2(),
                                run_date=issue.run_date + timedelta(days=1))
    assert day2.icymi is None
    assert "https://www.old.example/paper" not in seen
    assert again not in await review._candidate_items(session)
    await session.refresh(again)
    assert again.status == ItemStatus.SCORED and again.issue_id is None


async def test_assemble_pool_pick_stays_unattached_and_leaves_the_rejected_list(session):
    src = await _source(session)
    news = Item(source_id=src.id, url="http://x/news", title="Real news",
                status=ItemStatus.SCORED, relevance_score=90, categories={})
    tipped = Item(source_id=src.id, url="https://t.example/paper", title="Tipped paper",
                  status=ItemStatus.SCORED, relevance_score=95, maintainer_pick=True,
                  categories={}, published_at=datetime(2026, 2, 10, tzinfo=timezone.utc))
    session.add_all([news, tipped])
    await session.flush()

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, **kw):
            assert {c.item_id for c in candidates} == {str(news.id), str(tipped.id)}
            return AssembleResult(
                subject="Digest: real news",
                items=[AssembledItem(item_id=str(news.id), blurb="lead")],
                icymi=[IcymiPick(str(tipped.id), "an older paper, newly cited")],
            )

    issue = await assemble_issue(session, provider=_Provider())
    (e,) = issue.icymi
    assert e["url"] == "https://t.example/paper" and e["published"] == "February 2026"
    assert e["source_name"] == "Feed"
    await session.refresh(tipped)
    assert tipped.issue_id is None and tipped.status == ItemStatus.SCORED
    # The preview's REJECTED STORIES must not list a piece that IS in the email.
    assert review._uncarded(issue, [tipped, news]) == [news]


# --- revise wiring ----------------------------------------------------------------


class _IcymiPatchProvider(StubProvider):
    def __init__(self, patch, items=None):
        super().__init__()
        self._patch, self._items = patch, items

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        assert data.icymi is not None  # the entries reach the editor
        res = await super().revise(data, toolkit=toolkit)
        res.icymi = self._patch
        if self._items is not None:
            res.items = self._items
        return res


async def _issue_with_entry(session):
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.ASSEMBLED,
                  subject="AI News — test", item_count=1, icymi=[_entry()])
    session.add(issue)
    await session.flush()
    it = Item(url="http://e/0", title="Item 0", blurb="Blurb 0", relevance_score=90,
              status=ItemStatus.INCLUDED, issue_id=issue.id, position=0, categories={})
    c = ReviewComment(issue_id=issue.id, body="about the older piece")
    session.add_all([it, c])
    await session.flush()
    return issue, it, c


async def test_apply_feedback_replaces_drops_and_preserves_icymi(session):
    issue, _, c = await _issue_with_entry(session)
    new = IcymiPick(None, "why now", url="https://new.example/essay", title="Essay",
                    source_name="Blog", published="2024")
    await review.apply_feedback(session, issue, _IcymiPatchProvider({"items": [new]}), [c])
    assert [e["url"] for e in issue.icymi] == ["https://new.example/essay"]

    c.processed = False
    await review.apply_feedback(session, issue, _IcymiPatchProvider(None), [c])
    assert [e["url"] for e in issue.icymi] == ["https://new.example/essay"]  # no opinion

    c.processed = False
    await review.apply_feedback(session, issue, _IcymiPatchProvider({"drop": True}), [c])
    assert issue.icymi is None


async def test_apply_feedback_icymi_replacement_names_a_repeat_or_keeps_previous(session):
    await _sent_issue(session, date(2026, 4, 2), urls=["https://ran.example/p"])
    issue, _, c = await _issue_with_entry(session)
    # A replacement whose every entry dies at attach keeps the previous list.
    lost = IcymiPick("not-in-any-pool", "note")
    await review.apply_feedback(session, issue, _IcymiPatchProvider({"items": [lost]}), [c])
    assert [e["url"] for e in issue.icymi] == [OLD_URL]  # previous entry kept
    # A piece an edition already ran replaces it, named to the reviewer —
    # apply-time anomalies land on the issue's ledger (the post-revise drain).
    c.processed = False
    ran = IcymiPick(None, "note", url="https://ran.example/p", title="Ran")
    await review.apply_feedback(session, issue, _IcymiPatchProvider({"items": [ran]}), [c])
    assert [e["url"] for e in issue.icymi] == ["https://ran.example/p"]
    assert "repeats a piece our 2026-04-02 edition already ran (ran.example)" in " ".join(
        n["message"] for n in (issue.ops_notes or []))


async def test_apply_feedback_reply_link_to_a_binned_row_reaches_icymi(session, monkeypatch):
    """The section's likeliest input: "put the older paper I sent in In Case
    You Missed It", where we ingested and binned that paper weeks ago. The
    row is DROPPED, so it is in no revise pool — the reply-link materialiser
    announces its real id to the editor, and the apply side must honour it."""
    async def fake_meta(u):
        raise AssertionError("must not fetch a page we already have a row for")

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    url = "https://arxiv.org/abs/2502.01234"
    binned = Item(url=url, title="Older paper", status=ItemStatus.DROPPED,
                  relevance_score=12, categories={}, author="Grace et al.",
                  fetched_at=datetime.now(timezone.utc) - timedelta(days=40))
    session.add(binned)
    await session.flush()

    issue, _, c = await _issue_with_entry(session)
    c.body = f"put {url} in In Case You Missed It — it's what today's story builds on"
    await session.flush()
    pick = IcymiPick(str(binned.id), "why now: today's lead builds on it")
    await review.apply_feedback(session, issue, _IcymiPatchProvider({"items": [pick]}), [c])
    assert [e["url"] for e in issue.icymi] == [url]
    assert issue.icymi[0]["title"] == "Older paper"
    assert binned.status == ItemStatus.DROPPED  # announced, never mutated


async def test_apply_feedback_story_promotion_removes_the_entry(session):
    """One appearance per piece: the reviewer runs the ICYMI paper as a full
    story, so the entry leaves the section (with a reviewer-visible note)."""
    issue, it, c = await _issue_with_entry(session)
    items = [
        RevisedItem(item_id=str(it.id), blurb="kept"),
        RevisedItem(item_id=None, url=OLD_URL, title="Personal selection models",
                    summary="", blurb="now a story"),
    ]
    await review.apply_feedback(session, issue, _IcymiPatchProvider(None, items), [c])
    assert issue.icymi is None
    assert issue.item_count == 2
    assert "runs as a story or quote card (one appearance per piece)" in " ".join(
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


def test_digest_renders_icymi_between_quick_takes_and_checkins():
    issue, items = _issue_for_render(
        vibes="The column.",
        quick_takes=[{"title": "t", "url": "https://x.com/a/status/1", "quote": "A take.",
                      "blurb": None, "source_name": None, "author": "@a", "affiliation": None}],
        icymi=[_entry(blurb="Cited in the new post.",
                      blurb_spans=[{"t": "Cited in "}, {"t": "the new post",
                                                         "u": "https://r.example/post"},
                                   {"t": "."}]),
               _entry(url="https://old.example/undated", title="Undated piece", published="")],
        checkins=[{"kind": "30d", "label": "30 Days On", "target_issue_id": None,
                   "target_run_date": "2026-05-01",
                   "items": [{"title": "Old story", "url": "https://e.com/old",
                              "update": "Something happened.", "links": []}]}],
    )
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert (text.index("QUICK TAKES") < text.index("IN CASE YOU MISSED IT")
            < text.index("Old story") < text.index("CLAUDE'S VIBES"))
    assert "Personal selection models — Example Lab" in text
    assert OLD_URL in text
    assert "Cited in the new post (https://r.example/post)." in text
    # The first-published kicker sits ABOVE the headline, not under the blurb.
    assert (text.index("IN CASE YOU MISSED IT") < text.index("First published February 2026")
            < text.index("Personal selection models — Example Lab"))
    # An entry with no date gets no kicker — the tag appears once, for the dated one.
    assert text.count("First published") == 1 and "Undated piece" in text
    assert (html.index("Quick takes") < html.index("In case you missed it")
            < html.index("Old story") < html.index("Claude"))
    assert f'<a href="{OLD_URL}"' in html
    assert '<a href="https://r.example/post"' in html
    assert (html.index("In case you missed it") < html.index("First published February 2026")
            < html.index(f'<a href="{OLD_URL}"'))
    assert html.count("First published") == 1 and "Undated piece" in html


def test_digest_icymi_absent_when_unset_and_unsafe_url_never_links():
    issue, items = _issue_for_render()
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "IN CASE YOU MISSED IT" not in text and "In case you missed it" not in html

    issue, items = _issue_for_render(icymi=[_entry(url="javascript:alert(1)", title="Unsafe")])
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "Unsafe" in html and 'href="javascript' not in html


async def test_archive_issue_renders_icymi(session):
    issue = await _sent_issue(session, date(2026, 6, 5), urls=["https://e/1"],
                              vibes="The closing column.",
                              quick_takes=[{"title": "t", "url": "https://x.example/status/1",
                                            "quote": "A one-liner.", "blurb": None,
                                            "source_name": None, "author": None,
                                            "affiliation": None}],
                              icymi=[_entry(), _entry(url="javascript:alert(1)",
                                                      title="Unsafe entry", published="")])
    resp = await archive_routes.archive_issue(str(issue.id), session)
    html = resp.body.decode("utf-8")
    assert html.index("Quick takes") < html.index("In case you missed it") < html.index("Claude")
    assert f'href="{OLD_URL}"' in html and "Personal selection models" in html
    assert "What it established, and why it is back." in html
    assert (html.index("In case you missed it") < html.index("First published February 2026")
            < html.index(f'href="{OLD_URL}"'))
    assert html.count("First published") == 1  # the undated entry gets no kicker
    assert "Unsafe entry" in html and "javascript:alert" not in html


# --- prompts + archive tools ------------------------------------------------------------


def test_prompts_carry_the_section():
    assert '"icymi"' in prompts.ASSEMBLY_SYSTEM_PROMPT
    assert "{icymi_max}" in prompts.ASSEMBLY_SYSTEM_PROMPT
    assert "In Case You Missed It" in prompts.REVISE_SYSTEM_PROMPT
    assert "worth an In Case You Missed It" in " ".join(prompts.TIPS_EXTRACT_SYSTEM_PROMPT.split())
    out = prompts.format_revise_user_prompt(
        "S", [], [], [], "fb",
        icymi=[_entry(blurb="Cited in the new post.",
                      blurb_spans=[{"t": "Cited in "},
                                   {"t": "the new post", "u": "https://r.example/post"},
                                   {"t": "."}])],
    )
    assert "CURRENT IN CASE YOU MISSED IT" in out
    assert OLD_URL in out and "published: " in out
    # The note is shown in writable markdown so a rewrite keeps its link.
    assert "note: Cited in [the new post](https://r.example/post)." in out
    assert "CURRENT IN CASE YOU MISSED IT" not in prompts.format_revise_user_prompt(
        "S", [], [], [], "fb")


async def test_archive_tools_see_icymi_entries(session):
    issue = await _sent_issue(session, date(2026, 6, 3), urls=["https://e/1"],
                              icymi=[_entry(), "junk-entry"])
    kit = archive_toolkit(session)
    out = await kit.dispatch["search_archive"]({"query": "selection models"})
    # Third-party spans are fenced in the tool result; the kind label is ours.
    assert "in case you missed it:" in out and "Personal selection models" in out
    assert "2026-06-03" in out and OLD_URL in out
    block = render_edition_block(issue, items=[])
    assert "In case you missed it:" in block
    assert "Personal selection models" in block and "Example Lab" in block
    assert "note: What it established, and why it is back." in block
