"""Funding and Fellowships: the revise editor's changes (docs/funding.md,
"The editor's changes").

The ``funding`` patch's grammar (``remove``, ``read``, ``edit``), the reads it
asks for (through the daily step's own fetch, model call and grammar, so a
date still comes only from the page), the rewording of a row's words, what
each does to this edition's lines, to ``/grants`` and to a sent edition, and
the notes the ack shows. SQLite, a fake fetch and a fake read model: no
network, no model.
"""

from __future__ import annotations

import logging
import uuid
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from ai_news import config, funding
from ai_news.anomalies import drain_anomalies
from ai_news.llm import prompts
from ai_news.llm.provider import ReviseInput, ReviseResult, _parse_revise_funding
from ai_news.models import FundingLead, FundingOpportunity, IssueStatus
from ai_news.pipeline import funding as step
from ai_news.pipeline import review
from tests.test_funding_pipeline import _ABOUT, _Reader, _Web
from tests.test_funding_pipeline import _answer as read_answer
from tests.test_funding_surfaces import (
    TODAY,
    _announced,
    _edition,
    _entry,
    _grants,
    _reply,
    _row,
    _send_to_a_reader,
)
from ai_news.pipeline import itemops

LATER = TODAY + timedelta(days=40)
NEXT_YEAR = TODAY.year + 1


def _day(d: date) -> str:
    return f"{d.day} {d:%B %Y}"


def _html(name: str, sentence: str) -> str:
    return (f"<html><body><h1>{name}</h1><p>The Example Foundation funds interpretability "
            f"research.</p>{_ABOUT}<p>{sentence}</p></body></html>")


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    monkeypatch.setattr(config, "FUNDING_ENABLED", True)  # conftest switches it off
    monkeypatch.setattr(config, "FUNDING_MAX_READS", 12)
    monkeypatch.setattr(config, "FUNDING_PAGE_CHARS", 24000)
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", None, raising=False)


@pytest.fixture
def web(monkeypatch):
    w = _Web()
    monkeypatch.setattr(itemops, "_fetch_page", w)
    return w


class _Editor(_Reader):
    """The stub editor answering with ``patch`` as its funding field, and the
    fake read model behind the pages it asks for."""

    def __init__(self, patch):
        super().__init__()
        self._patch = patch

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        res = await super().revise(data, toolkit=toolkit)
        res.funding = self._patch
        return res


def _notes(issue) -> list[str]:
    return [f"{n['stage']}: {n['message']}" for n in issue.ops_notes or []]


async def _in_review(session, *rows):
    issue = await _edition(session, TODAY, status=IssueStatus.IN_REVIEW,
                           entries=[_entry(r) for r in rows] or None)
    return issue, await _reply(session, issue, "see the funding lines")


async def _apply(session, issue, comment, patch, web=None, pages=None, answers=None):
    editor = _Editor(_parse_revise_funding(patch, ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[], feedback="x",
        funding=issue.funding)))
    for url, html in (pages or {}).items():
        web.pages[url] = html
    editor.answers.update(answers or {})
    drain_anomalies()
    await review.apply_feedback(session, issue, editor, [comment])
    return editor


# --- The grammar -------------------------------------------------------------------------


def _data(*ids) -> ReviseInput:
    return ReviseInput(subject="s", current_items=[], candidates=[], recent=[], feedback="x",
                       funding=[{"opportunity_id": i, "name": "n", "url": "https://f"}
                                for i in ids])


def test_the_patch_keeps_reads_and_edits_that_pass_and_refuses_the_rest_with_a_note():
    known, other = str(uuid.uuid4()), str(uuid.uuid4())
    drain_anomalies()
    fenced = f"{prompts._FENCE_OPEN}https://fund.example.org/a{prompts._FENCE_CLOSE}"
    got = _parse_revise_funding({
        "remove": [known],
        "read": [fenced, "https://fund.example.org/a", "javascript:alert(1)", "not a url", 7],
        "edit": [{"id": known, "note": "for founders", "kind": "grant"},
                 {"url": "https://fund.example.org/b", "name": "Example Security School"},
                 {"id": other, "note": "for anyone; apply by 1 February 2027"},
                 {"id": other, "url": "https://fund.example.org/c", "name": "x"},
                 {"id": other, "deadline": "2027-01-01"},
                 {"id": known, "name": "Second change to the same row"},
                 {"id": other, "kind": "loan"}, {"id": other}, "edit it"],
        "rewrite": True,
    }, _data(known))
    assert got == {
        "remove": [known],
        "read": ["https://fund.example.org/a"],
        "edit": [{"id": known, "note": "for founders", "kind": "grant"},
                 {"url": "https://fund.example.org/b", "name": "Example Security School"}],
    }
    notes = [n for n in drain_anomalies()]
    assert {n["stage"] for n in notes} == {"funding"}
    text = " ".join(n["message"] for n in notes)
    for why in ("outside remove, read and edit", "not a web address",
                "holds a date or an address", "by its id or by its page, not both",
                "key(s) it may not change", "the same opportunity", "kind is not one of",
                "nothing to change", "change 9 (not an object)"):
        assert why in text, why
    # Three bad pages to read (one note, counted three times), one extra key,
    # seven bad changes.
    assert sum(n["count"] for n in notes) == 11 and len(notes) == 9


def test_nothing_kept_is_no_opinion_and_the_caps_hold():
    drain_anomalies()
    for keep in (None, "read it", ["x"], {}, {"read": []}, {"edit": []}, {"read": None}):
        assert _parse_revise_funding(keep, _data()) is None, keep
    drain_anomalies()
    assert _parse_revise_funding({"read": "https://a.example/x"}, _data()) is None
    assert "a read that is not a list" in drain_anomalies()[0]["message"]
    urls = [f"https://fund.example.org/{i}" for i in range(5)]
    assert _parse_revise_funding({"read": urls}, _data())["read"] == urls[:3]
    edits = [{"id": str(uuid.uuid4()), "note": f"for group {i}"} for i in range(7)]
    assert len(_parse_revise_funding({"edit": edits}, _data())["edit"]) == 5


@pytest.mark.parametrize("key, value, ok", [
    ("name", "Example Security School (ESS)", True), ("name", "", False),
    ("name", "x" * 121, False), ("name", "ESS at ess.example", False),
    ("funder", "Example Impact", True), ("funder", "Fund\x00", False),
    ("note", "", True), ("note", "for senior security professionals entering AI security",
                         True),
    ("note", "for anyone, until the end of 2026", False), ("note", "x" * 201, False),
    ("kind", "programme", True), ("kind", "Programme", False), ("note", 7, False),
    # A closing word alone is ordinary text ("close collaboration"): the
    # prompt, not a word list, keeps a closing time out (2026-12-19 review).
    ("note", "for researchers in close collaboration with a frontier lab", True),
])
def test_editor_text_holds_the_reads_own_rules(key, value, ok):
    text, why = funding.editor_text(key, value)
    assert (why is None) == ok, (key, value, why)
    if ok:
        assert text == " ".join(value.split())


# --- Reading a page we hold again: today's case --------------------------------------------


async def test_an_announced_undated_row_read_again_is_dated_on_grants_only(session, web):
    # An edition announced it undated; its page gives its date only as the
    # end of a year. The editor asks for the page to be read again.
    url = "https://fund.example.org/orientation"
    row, sent = await _announced(session, "Orientation Fund", url=url, deadline=None,
                                 deadline_quote=None)
    issue, c = await _in_review(session)
    html = ('<html><body><h1>Orientation Fund</h1>' + _ABOUT +
            '<dl><div><dt><span>Open until</span></dt>'
            f'<dd>The end of {NEXT_YEAR}</dd></div></dl>'
            f'<p>We will close applications at the end of {NEXT_YEAR}.</p></body></html>')
    editor = await _apply(session, issue, c, {"read": [url]}, web, {url: html},
                          {url: read_answer("Orientation Fund",
                                            deadline=f"{NEXT_YEAR}-12-31")})

    assert editor.reads == [url]
    assert row.deadline == date(NEXT_YEAR, 12, 31)
    assert row.deadline_quote == f"Open until The end of {NEXT_YEAR}"
    # It ran once already: no new line today, and the sent edition keeps its own.
    assert issue.funding is None
    assert sent.funding[0]["deadline"] == ""
    page = await _grants(session)
    assert "Orientation Fund" in page and f"31 Dec {NEXT_YEAR}" in page
    (note,) = [n for n in _notes(issue) if "funding read 1" in n]
    assert note.startswith("funding: the revise editor's funding read 1: opportunity "
                           f"{row.id} read open (closes 31 December {NEXT_YEAR})")
    assert "An edition already announced it, so it gets no line today" in note
    assert "Orientation" not in " ".join(_notes(issue))
    # The row's date moved after its announcement: the read's own note says so.
    assert any("closing date moved from no date to" in n for n in _notes(issue))


async def test_a_listed_lines_reread_rewrites_its_line_from_the_row(session, web):
    row = await _row(session, "Alpha Fellowship", url="https://fund.example.org/alpha",
                     deadline=LATER)
    issue, c = await _in_review(session, row)
    moved = LATER + timedelta(days=14)
    await _apply(session, issue, c, {"read": [row.url]}, web,
                 {row.url: _html("Alpha Fellowship", f"Applications close {_day(moved)}.")},
                 {row.url: read_answer("Alpha Fellowship", deadline=moved.isoformat(),
                                       size_quote=None)})
    assert row.deadline == moved
    (line,) = issue.funding
    assert line["deadline"] == moved.isoformat() and line["why"] == "new"
    assert line["deadline_quote"] == f"Applications close {_day(moved)}."
    assert any("its line in this edition shows the row as it now stands" in n
               for n in _notes(issue))


async def test_a_read_that_finds_a_listed_row_closed_takes_its_line_out_only_here(session, web):
    row = await _row(session, "Alpha Fellowship", url="https://fund.example.org/alpha")
    other = await _edition(session, TODAY - timedelta(days=1), status=IssueStatus.IN_REVIEW,
                           entries=[_entry(row)])
    issue, c = await _in_review(session, row)
    await _apply(session, issue, c, {"read": [row.url]}, web,
                 {row.url: _html("Alpha Fellowship", "Applications for this round have closed.")},
                 {row.url: read_answer("Alpha Fellowship", deadline=None, status="closed")})
    assert row.closed_reason == "page_closed" and row.dismissed_at is None
    assert issue.funding is None
    assert len(other.funding) == 1  # not a removal: the held edition is its own
    assert any("is closed: its page reads as closed, so its line left this edition" in n
               for n in _notes(issue))


async def test_a_failed_reread_leaves_the_row_and_its_line_as_they_were(session, web):
    row = await _row(session, "Alpha Fellowship", url="https://fund.example.org/alpha")
    issue, c = await _in_review(session, row)
    before = dict(issue.funding[0])
    await _apply(session, issue, c, {"read": [row.url]}, web)  # the fetch fails
    assert issue.funding == [before] and row.deadline == LATER
    assert any("page gave no read our code could use (unreadable), so the row and any "
               "line of it stand as they were" in n for n in _notes(issue))


# --- Reading a new page ------------------------------------------------------------------


async def test_a_new_page_that_reads_open_is_listed_today_and_stamped_when_sent(session, web):
    url = "https://fund.example.org/free-systems"
    issue, c = await _in_review(session)
    await _apply(session, issue, c, {"read": [url]}, web,
                 {url: _html("Winter Grants", f"Applications close {_day(LATER)}.")},
                 {url: read_answer("Winter Grants", deadline=LATER.isoformat())})
    (row,) = (await session.execute(select(FundingOpportunity))).scalars().all()
    assert row.url == url and row.deadline == LATER
    (line,) = issue.funding
    assert line["opportunity_id"] == str(row.id) and line["why"] == "new"
    lead = (await session.execute(select(FundingLead))).scalar_one()
    assert lead.source == "reviewer" and lead.outcome == "open"
    assert any(f"opportunity {row.id} read open" in n and "listed in this edition as a "
               "first listing" in n for n in _notes(issue))
    issue.status = IssueStatus.ASSEMBLED
    sent = await _send_to_a_reader(session, issue)
    assert "Winter Grants" in sent[0]["text"]
    assert row.announced_issue_id == issue.id


async def test_a_first_listing_goes_before_the_reminders(session, web):
    url = "https://fund.example.org/new"
    soon = await _row(session, "Closing Grant", url="https://fund.example.org/soon",
                      deadline=TODAY + timedelta(days=2))
    issue, c = await _in_review(session)
    issue.funding = [_entry(soon, why="closing")]
    await _apply(session, issue, c, {"read": [url]}, web,
                 {url: _html("New Grant", f"Applications close {_day(LATER)}.")},
                 {url: read_answer("New Grant", deadline=LATER.isoformat())})
    assert [e["why"] for e in issue.funding] == ["new", "closing"]


@pytest.mark.parametrize("verdict, says", [
    ({"page": "not_opportunity"}, "no opportunity in scope"),
    ({"status": "closed", "deadline": None}, "the page reads as closed"),
    (None, "the read failed at the model call"),
])
async def test_a_new_page_that_does_not_read_open_lists_nothing(session, web, verdict, says):
    url = "https://fund.example.org/x"
    issue, c = await _in_review(session)
    if verdict is None:
        answer = RuntimeError("model down")
    elif verdict.get("page") == "not_opportunity":
        answer = {k: (None if k not in ("page", "official_urls", "rolling", "remote") else v)
                  for k, v in read_answer("X").items()}
        answer.update(page="not_opportunity", official_urls=[], rolling=False, remote=False)
    else:
        answer = read_answer("X", **verdict)
    await _apply(session, issue, c, {"read": [url]}, web,
                 {url: _html("X", "Applications have closed.")}, {url: answer})
    assert issue.funding is None
    assert not (await session.execute(select(FundingOpportunity))).scalars().all()
    assert any(says in n and "nothing was listed or changed" in n for n in _notes(issue))


async def test_a_removed_opportunitys_page_is_never_read_or_listed(session, web):
    gone = await _row(session, "Gone Fellowship", url="https://fund.example.org/gone",
                      dismissed_at=datetime.now(timezone.utc))
    issue, c = await _in_review(session)
    await _apply(session, issue, c, {"read": [gone.url]}, web)
    assert web.fetched == [] and issue.funding is None
    assert any(f"opportunity {gone.id}'s, which was removed earlier" in n
               for n in _notes(issue))


async def test_a_page_pointing_elsewhere_has_its_official_page_read_within_the_cap(
        session, web, monkeypatch):
    news, official = "https://news.example/item", "https://fund.example.org/official"
    issue, c = await _in_review(session)
    pointing = read_answer("N")
    pointing.update(page="points_elsewhere", official_urls=[official], same_as=None,
                    name=None, funder=None, kind=None, note=None, status=None,
                    deadline=None)
    html = _html("News", "A new fellowship.").replace(
        "</body>", f'<a href="{official}">Apply</a></body>')
    await _apply(session, issue, c, {"read": [news]}, web,
                 {news: html, official: _html("Official", f"Applications close {_day(LATER)}.")},
                 {news: pointing, official: read_answer("Official", deadline=LATER.isoformat())})
    assert [e["name"] for e in issue.funding] == ["Official"]
    # The cap counts the pages a read pointed at too.
    monkeypatch.setattr(step, "EDITOR_PAGES_MAX", 1)
    issue2 = await _edition(session, TODAY + timedelta(days=1), status=IssueStatus.IN_REVIEW)
    c2 = await _reply(session, issue2)
    await _apply(session, issue2, c2, {"read": ["https://news.example/other"]}, web,
                 {"https://news.example/other": html.replace(official, official + "2")},
                 {"https://news.example/other": {**pointing,
                                                 "official_urls": [official + "2"]}})
    assert any("not read (over the 1-page limit" in n for n in _notes(issue2))


async def test_a_fault_in_our_code_costs_that_page_and_says_so(session, web, monkeypatch):
    url = "https://fund.example.org/x"
    issue, c = await _in_review(session)

    async def boom(*a, **k):
        raise TypeError("ours")

    monkeypatch.setattr(funding, "record_read", boom)
    await _apply(session, issue, c, {"read": [url]}, web,
                 {url: _html("X", f"Applications close {_day(LATER)}.")},
                 {url: read_answer("X", deadline=LATER.isoformat())})
    assert issue.funding is None
    assert any("our code faulted on the page and undid its writes" in n for n in _notes(issue))
    assert any("failed in our code (TypeError)" in n for n in _notes(issue))


# --- Rewording -----------------------------------------------------------------------------


async def test_an_edit_rewords_the_row_and_todays_line_and_never_a_sent_edition(
        session, caplog):
    row, sent = await _announced(session, "ESS", funder="fiscally sponsored by Example Impact",
                                 note="for security people")
    issue, c = await _in_review(session, row)
    with caplog.at_level(logging.INFO, logger="ai_news.funding"):
        await _apply(session, issue, c, {"edit": [{
            "id": str(row.id), "name": "Example Security School (ESS)", "funder": "ESS",
            "note": "for senior security professionals entering AI security"}]})
    assert (row.name, row.funder, row.note) == (
        "Example Security School (ESS)", "ESS",
        "for senior security professionals entering AI security")
    (line,) = issue.funding
    assert line["name"] == "Example Security School (ESS)" and line["funder"] == "ESS"
    assert sent.funding[0]["name"] == "ESS"
    assert "Example Security School (ESS)" in await _grants(session)
    (note,) = [n for n in _notes(issue) if "reworded" in n]
    assert note == (f"funding: opportunity {row.id}'s name and funder and note reworded by "
                    "the revise editor: /grants shows the new words, and so does this "
                    "edition's line, and the editions already sent keep theirs")
    # The way back: the journal holds the old words.
    assert "from 'fiscally sponsored by Example Impact' to 'ESS'" in caplog.text


async def test_an_edit_by_page_reaches_a_row_todays_edition_does_not_list(session):
    row, _ = await _announced(session, "Old Name", url="https://fund.example.org/old")
    issue, c = await _in_review(session)
    await _apply(session, issue, c, {"edit": [{"url": "https://www.fund.example.org/old/",
                                               "name": "New Name"}]})
    assert row.name == "New Name" and issue.funding is None
    assert any("/grants shows the new words, and the editions already sent keep theirs" in n
               for n in _notes(issue))


async def test_an_edit_to_a_removed_or_unknown_row_changes_nothing(session):
    gone = await _row(session, "Gone", dismissed_at=datetime.now(timezone.utc))
    issue, c = await _in_review(session)
    await _apply(session, issue, c, {"edit": [{"id": str(gone.id), "name": "Back"},
                                              {"id": str(uuid.uuid4()), "name": "Who"}]})
    assert gone.name == "Gone"
    notes = " ".join(_notes(issue))
    assert "change 1 was not made" in notes and "removed earlier" in notes
    assert "change 2 was not made: it names no opportunity we hold" in notes


async def test_remove_read_and_edit_in_one_reply_and_the_ack_blames_no_story(
        session, web, monkeypatch):
    a = await _row(session, "Alpha Fellowship", url="https://fund.example.org/alpha")
    b = await _row(session, "Beta Grant", url="https://fund.example.org/beta")
    issue, c = await _in_review(session, a, b)
    new = "https://fund.example.org/gamma"
    await _apply(session, issue, c, {"remove": [str(b.id)], "read": [new],
                                     "edit": [{"id": str(a.id), "note": "for anyone"}]}, web,
                 {new: _html("Gamma Prize", f"Entries close {_day(LATER)}.")},
                 {new: read_answer("Gamma Prize", deadline=LATER.isoformat(), kind="prize")})
    assert [e["name"] for e in issue.funding] == ["Alpha Fellowship", "Gamma Prize"]
    assert issue.funding[0]["note"] == "for anyone" and b.dismissed_at is not None
    notes = _notes(issue)
    assert all(n.startswith("funding: ") for n in notes if "funding" in n)
    # The ack's "a dropped story is NOT in today's edition" follows a revise
    # note only; none of these is one.
    assert not any(n.startswith("revise: ") for n in notes)


# --- After review (2026-12-19) ---------------------------------------------------------------


_ODD = ("https://fund.example.org/winter grants", "https://fund.example.org/a\nb",
        "https://fund.example.org/a\u200bb", "https://fund.example.org/a\tb",
        "https://fund.example.org/grant?id=\ue000", "https://fund.example.org/a\u0378b",
        "https://fund.example.org/a\ufffeb", "https://fund.example.org/a\ud800b",
        "https://fund.example.org/?x=\U000f0000", "https://fund.example.org/a\u2028b",
        "https://fund.example.org/a\u00a0b", "https://fund.example.org/a\x7fb")


def test_a_page_is_read_only_at_an_address_every_surface_would_print():
    # One rule, funding.printable_url, for both: the 2026-12-19 reviews found
    # a space, then a private-use character, that the read took and the
    # surfaces' gate dropped, so a line was listed that no reader saw.
    from ai_news.digest import funding_entries

    drain_anomalies()
    good = ("https://fund.example.org/a", "https://fund.example.org/caf%C3%A9",
            "https://fund.example.org/café")
    for url in good + _ODD:
        printed = funding_entries([{"name": "X", "url": url}]) != []
        assert funding.is_lead_url(url) == printed == (url in good), repr(url)
    for bad in _ODD:
        assert _parse_revise_funding({"read": [bad]}, _data()) is None
        assert _parse_revise_funding({"edit": [{"url": bad, "name": "X"}]}, _data()) is None
    assert funding.is_lead_url("  https://fund.example.org/a  ")


def test_a_patch_that_is_not_an_object_says_so_and_refusals_stay_few():
    drain_anomalies()
    assert _parse_revise_funding("remove line 2", _data()) is None
    assert "was not an object" in drain_anomalies()[0]["message"]
    many = [{"id": str(uuid.uuid4()), "kind": "loan"} for _ in range(300)]
    many += [{"id": str(uuid.uuid4()), "note": f"for group {i}"} for i in range(300)]
    assert len(_parse_revise_funding({"edit": many}, _data())["edit"]) == 5
    notes = drain_anomalies()
    assert len(notes) == 2, [n["message"] for n in notes]
    assert any("changes 1, 2, 3" in n["message"] and "and 290 more" in n["message"]
               for n in notes)


async def test_with_the_section_switched_off_the_editor_reads_and_rewords_nothing(
        session, web, monkeypatch):
    monkeypatch.setattr(config, "FUNDING_ENABLED", False)
    row = await _row(session, "Alpha Fellowship")
    issue, c = await _in_review(session)
    url = "https://fund.example.org/new"
    await _apply(session, issue, c, {"read": [url], "edit": [{"id": str(row.id),
                                                              "name": "Renamed"}]}, web,
                 {url: _html("New Grant", f"Applications close {_day(LATER)}.")},
                 {url: read_answer("New Grant", deadline=LATER.isoformat())})
    assert web.fetched == [] and issue.funding is None and row.name == "Alpha Fellowship"
    assert any("Funding and Fellowships is switched off" in n for n in _notes(issue))


async def test_no_page_is_read_when_the_parser_fails_its_self_check(session, web, monkeypatch):
    monkeypatch.setattr(step, "parser_reads_like_a_browser", lambda: False)
    issue, c = await _in_review(session)
    url = "https://fund.example.org/new"
    await _apply(session, issue, c, {"read": [url]}, web,
                 {url: _html("New Grant", f"Applications close {_day(LATER)}.")},
                 {url: read_answer("New Grant", deadline=LATER.isoformat())})
    assert web.fetched == [] and issue.funding is None
    assert any("fails the funding parser self-check" in n for n in _notes(issue))


async def test_a_reminder_whose_date_moved_out_of_its_days_leaves_this_edition(session, web):
    soon = TODAY + timedelta(days=2)
    row, _ = await _announced(session, "Alpha Fellowship", url="https://fund.example.org/alpha",
                              deadline=soon)
    issue, c = await _in_review(session)
    issue.funding = [_entry(row, why="closing")]
    await _apply(session, issue, c, {"read": [row.url]}, web,
                 {row.url: _html("Alpha Fellowship", f"Applications close {_day(LATER)}.")},
                 {row.url: read_answer("Alpha Fellowship", deadline=LATER.isoformat())})
    assert row.deadline == LATER and issue.funding is None
    assert any("its new date is not in the three days before it closes, where its reminder "
               "runs, so its line left this edition" in n for n in _notes(issue))
    # Not stamped as reminded at the send: its reminder is still to come.
    issue.status = IssueStatus.ASSEMBLED
    await _send_to_a_reader(session, issue)
    assert row.reminded_issue_id is None


def _past_due(**kw):
    """A row an edition announced, closed by its date alone two days ago, its
    last look not yet taken."""
    long_ago = datetime.now(timezone.utc) - timedelta(days=10)
    return dict(url="https://fund.example.org/alpha", deadline=TODAY - timedelta(days=2),
                first_seen_at=long_ago, last_read_at=long_ago, **kw)


async def test_a_row_closed_by_its_date_takes_its_last_look_and_an_extension_reopens_it(
        session, web):
    row, _ = await _announced(session, "Alpha Fellowship", **_past_due())
    assert funding.last_look_due(row, datetime.now(timezone.utc))
    issue, c = await _in_review(session)
    later = TODAY + timedelta(days=20)
    await _apply(session, issue, c, {"read": [row.url]}, web,
                 {row.url: _html("Alpha Fellowship", f"Extended: applications close "
                                                     f"{_day(later)}.")},
                 {row.url: read_answer("Alpha Fellowship", deadline=later.isoformat())})
    rows = (await session.execute(select(FundingOpportunity))).scalars().all()
    assert rows == [row] and row.deadline == later
    assert funding.state(row, funding.today_anywhere()) == "open"
    assert issue.funding is None  # announced already: /grants shows the new date


async def test_a_new_round_on_a_closed_rows_page_is_a_row_of_its_own_once_its_last_look_is_spent(
        session, web):
    row, _ = await _announced(session, "Alpha Fellowship", **_past_due())
    issue, c = await _in_review(session)
    next_round = TODAY + timedelta(days=200)
    editor = await _apply(
        session, issue, c, {"read": [row.url]}, web,
        {row.url: _html("Alpha Fellowship", f"Next round: applications close "
                                            f"{_day(next_round)}.")},
        {row.url: read_answer("Alpha Fellowship", deadline=next_round.isoformat())})
    assert editor.reads == [row.url, row.url]  # the last look, then the lead
    rows = (await session.execute(select(FundingOpportunity))).scalars().all()
    new = next(r for r in rows if r.id != row.id)
    assert len(rows) == 2 and new.deadline == next_round and row.deadline < TODAY
    assert not funding.last_look_due(row, datetime.now(timezone.utc))
    assert [e["opportunity_id"] for e in issue.funding] == [str(new.id)]


async def test_one_row_named_twice_by_id_and_by_page_changes_once(session):
    row = await _row(session, "Alpha Fellowship", url="https://fund.example.org/alpha")
    issue, c = await _in_review(session)
    await _apply(session, issue, c, {"edit": [{"id": str(row.id), "name": "First"},
                                              {"url": row.url, "name": "Second"}]})
    assert row.name == "First"
    assert any("change 2 was not made: it is a second change to opportunity" in n
               for n in _notes(issue))


async def test_a_page_whose_last_look_is_spent_is_a_lead_and_its_new_round_runs(session, web):
    # Closed by its date a month ago, its last look taken since: a new round
    # on its page is a row of its own, announced as new, never read as an
    # "extension" of the old row (2026-12-19, the fix's review).
    long_ago = datetime.now(timezone.utc) - timedelta(days=40)
    old_deadline = TODAY - timedelta(days=30)
    row, _ = await _announced(
        session, "Alpha Fellowship", url="https://fund.example.org/alpha",
        deadline=old_deadline, first_seen_at=long_ago, last_read_at=long_ago,
        last_attempt_at=datetime.now(timezone.utc) - timedelta(days=20))
    assert not funding.last_look_due(row, datetime.now(timezone.utc))
    issue, c = await _in_review(session)
    round2 = TODAY + timedelta(days=10)
    editor = await _apply(session, issue, c, {"read": [row.url]}, web,
                          {row.url: _html("Alpha Fellowship", f"Round 2: applications close "
                                                              f"{_day(round2)}.")},
                          {row.url: read_answer("Alpha Fellowship",
                                                deadline=round2.isoformat())})
    assert editor.reads == [row.url]
    assert row.deadline == old_deadline
    new = next(r for r in (await session.execute(select(FundingOpportunity))).scalars()
               if r.id != row.id)
    assert new.deadline == round2
    assert [(e["opportunity_id"], e["why"]) for e in issue.funding] == [(str(new.id), "new")]


async def test_a_held_editions_reminder_stays_when_a_reread_finds_its_date_unchanged(
        session, web):
    run_date = TODAY - timedelta(days=1)
    soon = TODAY + timedelta(days=1)
    row = await _row(session, "Alpha Fellowship", url="https://fund.example.org/alpha",
                     deadline=soon)
    held = await _edition(session, run_date, status=IssueStatus.IN_REVIEW,
                          entries=[_entry(row, why="closing")])
    row.announced_issue_id = (await _edition(session, TODAY - timedelta(days=9),
                                             entries=[_entry(row)])).id
    c = await _reply(session, held)
    await _apply(session, held, c, {"read": [row.url]}, web,
                 {row.url: _html("Alpha Fellowship", f"Applications close {_day(soon)}.")},
                 {row.url: read_answer("Alpha Fellowship", deadline=soon.isoformat())})
    assert [(e["opportunity_id"], e["why"]) for e in held.funding] == [(str(row.id), "closing")]
    assert any("its line in this edition shows the row as it now stands" in n
               for n in _notes(held))


async def test_with_two_rounds_due_a_last_look_the_latest_takes_the_extension(session, web):
    # The fix's third review: the oldest due row took the look, the newer
    # round's extension became a third row, listed "new".
    long_ago = datetime.now(timezone.utc) - timedelta(days=100)
    old = await _row(session, "Alpha Fellowship", url="https://fund.example.org/alpha",
                     deadline=TODAY - timedelta(days=60), first_seen_at=long_ago,
                     last_read_at=long_ago)
    recent = await _row(session, "Alpha Fellowship", url="https://fund.example.org/alpha",
                        deadline=TODAY - timedelta(days=2),
                        first_seen_at=datetime.now(timezone.utc) - timedelta(days=30),
                        last_read_at=datetime.now(timezone.utc) - timedelta(days=10))
    now = datetime.now(timezone.utc)
    assert funding.last_look_due(old, now) and funding.last_look_due(recent, now)
    issue, c = await _in_review(session)
    later = TODAY + timedelta(days=20)
    await _apply(session, issue, c, {"read": [recent.url]}, web,
                 {recent.url: _html("Alpha Fellowship", f"Extended: applications close "
                                                        f"{_day(later)}.")},
                 {recent.url: read_answer("Alpha Fellowship", deadline=later.isoformat())})
    rows = (await session.execute(select(FundingOpportunity))).scalars().all()
    assert len(rows) == 2 and recent.deadline == later
    assert old.deadline == TODAY - timedelta(days=60)
