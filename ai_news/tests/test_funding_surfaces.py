"""Funding and Fellowships beyond the pipeline (docs/funding.md, "Surfaces").

``/grants`` and the ways in to it, the reader's email and the edition page
under hostile text, the review preview's id-and-sentence appendix, removal by
reply (revise) and by correction, the reader search, the MCP edition text and
the look-only admin table. SQLite + the stub editor, no network.
"""

from __future__ import annotations

import json
import re
import uuid
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi import Request, Response
from sqlalchemy import func, select

from ai_news import archive_search, config, digest, funding
from ai_news.anomalies import drain_anomalies
from ai_news.digest import (
    FUNDING_HEADING,
    funding_entries,
    render_issue_html,
    render_issue_text,
    send_issue,
)
from ai_news.llm import prompts
from ai_news.llm.provider import (
    CorrectionInput,
    ReviseInput,
    ReviseResult,
    StubProvider,
    _parse_correction_result,
    _parse_revise_funding,
)
from ai_news.models import (
    FundingLead,
    FundingOpportunity,
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    Subscriber,
    SubscriberStatus,
)
from ai_news.pipeline import corrections, review
from server import admin, archive_routes, mcp_tools, templates
from tests.test_review import _FakeMailgun

TODAY = date.today()
QUOTE = "Applications close 27 January 2027 at 23:59 AoE."
HOSTILE_NAME = '<script>alert("n")</script> Fellowship'
HOSTILE_NOTE = '<img src=x onerror=alert("note")> for anyone'
HOSTILE_QUOTE = '"><b onmouseover=alert("q")>Closes</b> 27 January 2027'
HOSTILE_URL = "javascript:alert(document.cookie)"


@pytest.fixture(autouse=True)
def _no_floor(monkeypatch):
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", None, raising=False)


# --- helpers ------------------------------------------------------------------------------


async def _row(session, name="Example Fellowship", **kw) -> FundingOpportunity:
    url = kw.pop("url", f"https://fund.example.org/{uuid.uuid4().hex[:8]}")
    base = dict(url=url, url_key=funding.url_key(url), name=name, funder="Example Foundation",
                kind="fellowship", note="for interpretability researchers",
                deadline=TODAY + timedelta(days=40), deadline_quote=QUOTE, rolling=False,
                first_seen_at=datetime.now(timezone.utc) - timedelta(days=2),
                last_read_at=datetime.now(timezone.utc), read_failures=0)
    base.update(kw)
    row = FundingOpportunity(**base)
    session.add(row)
    await session.flush()
    return row


def _entry(row: FundingOpportunity, why="new") -> dict:
    """The snapshot line ``funding.snapshot`` writes for ``row``."""
    return {"opportunity_id": str(row.id), "why": why, "name": row.name, "funder": row.funder,
            "kind": row.kind, "note": row.note, "url": row.url,
            "deadline": row.deadline.isoformat() if row.deadline else "",
            "rolling": bool(row.rolling), "deadline_quote": row.deadline_quote or ""}


async def _edition(session, run_date=None, *, status=IssueStatus.SENT, entries=None,
                   items=1) -> Issue:
    if run_date is None:  # one live edition a day: each new one a day further back
        n = (await session.execute(select(func.count()).select_from(Issue))).scalar_one()
        run_date = TODAY - timedelta(days=1 + n)
    issue = Issue(
        run_date=run_date, status=status, subject="Digest: A lab ships a model",
        item_count=items, review_token=f"tok-{uuid.uuid4().hex[:8]}", funding=entries,
        sent_at=(datetime(run_date.year, run_date.month, run_date.day, 1, tzinfo=timezone.utc)
                 if status == IssueStatus.SENT else None),
    )
    session.add(issue)
    await session.flush()
    for i in range(items):
        session.add(Item(url=f"https://news.example/{issue.id}/{i}", title=f"Story {i}",
                         blurb=f"Blurb {i}.", relevance_score=90, categories={},
                         status=ItemStatus.INCLUDED, issue_id=issue.id, position=i))
    await session.flush()
    return issue


async def _announced(session, name="Example Fellowship", **kw):
    """A row and the SENT edition that announced it."""
    row = await _row(session, name, **kw)
    issue = await _edition(session, entries=[_entry(row)])
    row.announced_issue_id = issue.id
    await session.flush()
    return row, issue


def _body(resp) -> str:
    return resp.body.decode("utf-8")


async def _grants(session) -> str:
    resp = await archive_routes.grants(session)
    assert resp.status_code == 200
    return _body(resp)


def _hrefs(html: str) -> list[str]:
    return re.findall(r'href="([^"]*)"', html)


def _gated(href: str) -> bool:
    """An href ``templates._safe_url`` lets through (http or https), its dead
    "#", or one of our own site paths. A protocol-relative ``//host`` is
    another site, which the real allowlist refuses, so this does too."""
    if href.startswith("//"):
        return False
    return href.startswith(("https://", "http://", "/", "#"))


def test_the_href_check_is_as_strict_as_the_allowlist():
    for href in ("//evil.example/x", "javascript:alert(1)", "data:text/html,x", "vbscript:x"):
        assert not _gated(href) and templates._safe_url(href) == "#"
    for href in ("https://ok.example/", "/grants", "#"):
        assert _gated(href)


# --- /grants: what it lists ---------------------------------------------------------------


async def test_grants_lists_only_rows_a_visible_edition_announced(session):
    await _announced(session, "Shown Fellowship")
    await _row(session, "Never Announced Grant")
    draft = await _edition(session, status=IssueStatus.IN_REVIEW)
    await _row(session, "Draft Edition Grant", announced_issue_id=draft.id)
    dismissed, _ = await _announced(session, "Dismissed Grant")
    dismissed.dismissed_at = datetime.now(timezone.utc)
    await session.flush()

    html = await _grants(session)

    assert "Shown Fellowship" in html
    for hidden in ("Never Announced Grant", "Draft Edition Grant", "Dismissed Grant"):
        assert hidden not in html


async def test_grants_hides_rows_whose_edition_is_under_the_archive_floor(session, monkeypatch):
    await _announced(session, "Early Grant")
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", TODAY, raising=False)
    assert "Early Grant" not in await _grants(session)


async def test_grants_is_an_indexable_shell_page_with_its_own_link_in_the_bar(session, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    await _announced(session)
    html = await _grants(session)
    assert "<title>Funding and Fellowships · Integuide AI News</title>" in html
    assert '<link rel="canonical" href="https://news.example/grants">' in html
    description = ("Open funding and fellowship opportunities in AI safety and related "
                   "fields, listed by closing date.")
    assert f'<meta name="description" content="{description}">' in html
    nav = html[html.index('<nav class="dateline">'):html.index("</nav>")]
    assert '<a href="/grants" class="active">Funding &amp; Fellowships</a>' in nav


async def test_grants_escapes_every_third_party_string_and_gates_its_hrefs(session):
    await _announced(session, HOSTILE_NAME, note=HOSTILE_NOTE, deadline_quote=HOSTILE_QUOTE,
                     funder='<i>Funder</i>', kind='"kind"', url=HOSTILE_URL,
                     size="<b >$5</b>", length="<img>", place="<script>alert(1)</script>")
    html = await _grants(session)
    assert "<script>alert" not in html and "<img" not in html and "<b >" not in html
    assert "<i>Funder</i>" not in html and "&lt;i&gt;Funder&lt;/i&gt;" in html
    assert "javascript:" not in html
    assert "&lt;script&gt;" in html and "&lt;img src=x" in html
    assert all(_gated(h) for h in _hrefs(html)), [h for h in _hrefs(html) if not _gated(h)]


async def test_grants_groups_run_by_month_then_rolling_then_undated_then_closed(session):
    soon = TODAY + timedelta(days=5)
    later = TODAY + timedelta(days=70)
    await _announced(session, "Later Grant", deadline=later)
    await _announced(session, "Soon Prize", deadline=soon)
    await _announced(session, "Rolling Fund", deadline=None, rolling=True, deadline_quote=None)
    await _announced(session, "Undated Fellowship", deadline=None, deadline_quote=None)
    await _announced(session, "Closed Grant", deadline=TODAY - timedelta(days=10))

    html = await _grants(session)

    months = sorted({f"m-{soon:%Y-%m}", f"m-{later:%Y-%m}"})
    order = [*months, "rolling", "no-date", "closed"]
    positions = [html.index(f'id="{anchor}"') for anchor in order]
    assert positions == sorted(positions)
    assert f"<h2>Closing in {soon:%B %Y}</h2>" in html
    assert html.index("Soon Prize") < html.index("Later Grant") < html.index(
        "Rolling Fund") < html.index("Undated Fellowship") < html.index("Closed Grant")
    # Every date reads the same way, weekday to year, under any head.
    assert f'<time datetime="{soon.isoformat()}">{soon:%a} {soon.day} {soon:%b %Y}</time>' in html


async def test_grants_closed_rows_keep_their_order_and_show_the_year(session):
    """Closed is in ``funding.public_rows``' order, most recently closed
    first, each beside the full date it closed (``funding.closed_on``): a row
    closed early by its page sits beside the day it closed, not its future
    deadline."""
    now = datetime.now(timezone.utc)
    early, _ = await _announced(session, "Closed Early Prize", deadline=TODAY + timedelta(days=60),
                                closed_at=now, closed_reason="page_closed")
    recent, _ = await _announced(session, "Recent Grant", deadline=TODAY - timedelta(days=10))
    old, _ = await _announced(session, "Last Year Grant", deadline=TODAY - timedelta(days=300))

    html = await _grants(session)
    closed = html[html.index('id="closed"'):]

    _, closed_rows = await funding.public_rows(session)
    assert [r.name for r in closed_rows] == ["Closed Early Prize", "Recent Grant",
                                             "Last Year Grant"]
    assert closed.index("Closed Early Prize") < closed.index("Recent Grant") < closed.index(
        "Last Year Grant")
    shown = re.findall(r'<time datetime="([^"]+)">([^<]+)</time>', closed)
    expected = [funding.closed_on(r) for r in (early, recent, old)]
    assert shown == [(d.isoformat(), f"{d:%a} {d.day} {d:%b %Y}") for d in expected]
    assert 'class="rel-dow"' not in closed


def _rows(html: str) -> dict[str, str]:
    """The rows of a /grants page by name."""
    return {re.search(r'rel-name"[^>]*>([^<]+)<', r).group(1): r
            for r in re.findall(r'<article class="grant">.*?</article>', html)}


def _facts(row: str) -> list[tuple[str, str]]:
    """A row's labelled lines as read: the label, then its text."""
    return [(label, re.sub("<[^>]+>", "", re.sub("<p .*?</p>", "", value)))
            for label, value in re.findall("<dt>(.*?)</dt><dd>(.*?)</dd>", row)]


async def test_every_row_on_grants_has_its_labelled_facts_in_one_order(session):
    """The tag first, then the name, the funder, and one labelled line a fact
    in one order in every section; a missing fact has no line at all."""
    await _announced(session, "Dated", deadline=date(2099, 1, 3), size="$20k", length="12 weeks",
                     place="London, remote")
    await _announced(session, "Ongoing", deadline=None, rolling=True, length="1–2 years",
                     deadline_quote="Applications are rolling.")
    await _announced(session, "Bare", deadline=None, deadline_quote=None, note="")
    await _announced(session, "Over", deadline=date(2026, 1, 5), size="$10k",
                     deadline_quote="Closes 5 January 2026.")
    await _announced(session, "Pulled", deadline=date(2099, 2, 1), deadline_quote=QUOTE,
                     closed_at=datetime(2026, 2, 2, 3, tzinfo=timezone.utc),
                     closed_reason="page_closed")
    rows = _rows(await _grants(session))
    assert set(rows) == {"Dated", "Ongoing", "Bare", "Over", "Pulled"}
    for r in rows.values():
        assert r.startswith('<article class="grant"><span class="rel-kind">')
        order = [r.index(c) for c in ('"rel-kind"', '"rel-title"', '"grant-funder"',
                                      '"grant-facts"') if c in r]
        assert order == sorted(order)
    who = ("For", "Interpretability researchers")
    assert _facts(rows["Dated"]) == [
        ("Deadline", "Sat 3 Jan 2099"), ("Amount", "$20k"), ("Length", "12 weeks"),
        ("Where", "London, remote"), who]
    assert '<time datetime="2099-01-03">Sat 3 Jan 2099</time></summary>' in rows["Dated"]
    assert _facts(rows["Ongoing"]) == [("Deadline", "Rolling"), ("Length", "1–2 years"), who]
    assert "“Applications are rolling.”" in rows["Ongoing"]
    assert _facts(rows["Bare"]) == [] and "grant-facts" not in rows["Bare"]
    # Closed: the day it closed, with the sentence only when that day is the sentence's.
    assert _facts(rows["Over"]) == [("Closed", "Mon 5 Jan 2026"), ("Amount", "$10k"), who]
    assert "“Closes 5 January 2026.”" in rows["Over"]
    assert _facts(rows["Pulled"]) == [("Closed", "Mon 2 Feb 2026"), who]
    assert "grant-quote" not in rows["Pulled"]


@pytest.mark.parametrize("note, shown", [
    ("for PhD students", "PhD students"),
    ("For teams of one or two", "Teams of one or two"),
    ("open to anyone aged 18 or over", "Anyone aged 18 or over"),
    ("foreign researchers", "Foreign researchers"),
    ("researchers, for now", "Researchers, for now"),
    ("", ""),
])
def test_who_it_is_for_reads_after_its_label(note, shown):
    assert templates._grant_who(note) == shown


async def test_a_row_waiting_for_its_first_facts_read_keeps_its_whole_note(session):
    await _announced(session, "Old", note="for anyone; up to $20,000", fact_quotes=None)
    facts = _facts(_rows(await _grants(session))["Old"])
    assert [label for label, _ in facts] == ["Deadline", "For"]
    assert facts[1][1] == "Anyone; up to $20,000"


async def test_the_heading_stands_alone(session):
    """No description under it: the page says what it is (the maintainer, 2026-12-18)."""
    await _announced(session)
    html = await _grants(session)
    assert '<div class="archive-intro"><h1>Funding and Fellowships</h1></div>' in html
    assert 'class="lede"' not in html


# --- /grants: the search, the type and the order ---------------------------------------------


def _section(html: str, anchor: str) -> list[str]:
    """The names under one head of the page, [] when it has no such head."""
    m = re.search(f'<section class="rel-month" id="{anchor}">.*?</section>', html)
    return list(_rows(m.group())) if m else []


def _said(html: str) -> str:
    m = re.search('<p class="search-summary">(.*?)</p>', html)
    return re.sub("<[^>]+>", "", m.group(1)) if m else ""


async def _listing(session):
    soon = TODAY + timedelta(days=10)
    await _announced(session, "Soon Fellowship", deadline=soon, size="€3,000/month",
                     length="12 weeks", place="Tübingen")
    await _announced(session, "Later Grant", kind="grant", deadline=TODAY + timedelta(days=200),
                     size="Up to $100k/year", length="1–2 years")
    await _announced(session, "Rolling Grant", kind="grant", deadline=None, rolling=True,
                     deadline_quote=None, size="$20k–$200k")
    await _announced(session, "Silent Grant", kind="grant", deadline=None, deadline_quote=None)
    await _announced(session, "Shut Grant", kind="grant", deadline=TODAY - timedelta(days=9),
                     size="$90k")


async def test_grants_with_no_choice_lists_everything_and_is_indexed(session):
    await _listing(session)
    resp = await archive_routes.grants(session)
    html = _body(resp)
    assert list(_rows(html)) == ["Soon Fellowship", "Later Grant", "Rolling Grant", "Silent Grant",
                                 "Shut Grant"]
    assert _said(html) == "" and "x-robots-tag" not in resp.headers


async def test_sorted_by_amount_the_same_rows_come_largest_first(session):
    """An order hides nothing: every open row is still there, those with no
    amount under their own head, and the closed ones last as ever."""
    await _listing(session)
    await _announced(session, "Odd Prize", kind="prize", deadline=TODAY, size="¥900k")
    await _announced(session, "Small Programme", kind="programme", deadline=TODAY, size="$5,000")
    resp = await archive_routes.grants(session, sort="amount")
    html = _body(resp)
    # Up to $100k a year for two years and $20k–$200k both come to 200k: the
    # earlier deadline first. €3,000 a month for 12 weeks is about $9,500. A sum
    # with no total (yen or yuan?) ends the list.
    assert _section(html, "by-amount") == ["Later Grant", "Rolling Grant", "Soon Fellowship",
                                           "Small Programme", "Odd Prize"]
    assert _section(html, "no-amount") == ["Silent Grant"]
    assert list(_rows(html))[-1] == "Shut Grant" and len(_rows(html)) == 7
    assert "Closing in" not in html and _said(html) == ""
    assert sorted(_rows(html)) == sorted(_rows(_body(await archive_routes.grants(session))))
    assert resp.headers["x-robots-tag"] == "noindex"


async def test_the_type_counts_a_programme_as_a_fellowship_and_a_prize_as_a_grant(session):
    await _listing(session)
    await _announced(session, "A Prize", kind="prize", deadline=None, deadline_quote=None)
    await _announced(session, "A Programme", kind="programme", deadline=None, deadline_quote=None)
    html = _body(await archive_routes.grants(session, kind="fellowship"))
    assert list(_rows(html)) == ["Soon Fellowship", "A Programme"]
    assert '<span class="rel-kind">programme</span>' in html  # the card keeps its own tag
    html = _body(await archive_routes.grants(session, kind="grant"))
    assert list(_rows(html)) == ["Later Grant", "Rolling Grant", "A Prize", "Silent Grant",
                                 "Shut Grant"]
    assert _said(html) == ""  # "All" is the way back: the line is for a search
    for old in ("programme", "prize"):
        assert len(_rows(_body(await archive_routes.grants(session, kind=old)))) == 7


async def test_words_narrow_every_section_and_say_how_many(session):
    await _listing(session)
    html = _body(await archive_routes.grants(session, q="tubingen"))
    assert list(_rows(html)) == ["Soon Fellowship"] and _said(html) == "1 of 4 open matches. Clear"
    html = _body(await archive_routes.grants(session, q="grant", sort="amount"))
    assert list(_rows(html)) == ["Later Grant", "Rolling Grant", "Silent Grant", "Shut Grant"]
    assert _said(html) == "3 of 4 open match. Clear"
    html = _body(await archive_routes.grants(session, q="zebra", kind="grant"))
    assert _rows(html) == {} and _said(html) == "0 of 4 open match. Clear"
    assert 'name="q" value="zebra"' in html  # the controls stay, to change the search
    html = _body(await archive_routes.grants(session, q="zebra", kind="grant", sort="amount"))
    assert '<a href="/grants?sort=amount#filters">Clear</a>' in html  # the order stays


async def test_each_choice_is_a_link_that_keeps_the_others(session):
    await _listing(session)
    html = _body(await archive_routes.grants(session, q='a"b', kind="grant"))
    controls = html[html.index('<div id="filters">'):html.index('<p class="search-summary">')]
    hrefs = [h.replace("&amp;", "&") for h in _hrefs(controls)]
    assert hrefs == ["/grants?q=a%22b#filters",                         # Type: All
                     "/grants?q=a%22b&kind=fellowship#filters",
                     "/grants?q=a%22b&kind=grant&sort=amount#filters"]
    assert re.findall(r'<b aria-current="true">([^<]+)</b>', controls) == ["Grants", "Deadline"]
    assert re.findall(r'opts-label">([^<]+)<', controls) == ["Type", "Sort by"]
    # The box keeps the choices too, and the words come back escaped, once: a
    # second "q" would send the old words over the new ones.
    assert 'value="a&quot;b"' in controls and controls.count('name="q"') == 1
    assert re.findall(r'type="hidden" name="(\w+)" value="(\w+)"', controls) == [("kind", "grant")]
    assert controls.count("<a ") == controls.count('rel="nofollow"') == 3
    assert "<script" not in controls
    html = _body(await archive_routes.grants(session, sort="amount"))
    assert re.findall(r'<b aria-current="true">([^<]+)</b>', html) == ["All", "Amount"]
    assert re.findall(r'type="hidden"[^>]*>', html) == ['type="hidden" name="sort" value="amount">']
    assert '<a href="/grants#filters" rel="nofollow">Deadline</a>' in html


async def test_a_type_nothing_listed_counts_as_is_no_option(session):
    await _announced(session, "Only", kind="programme")
    html = _body(await archive_routes.grants(session))
    assert re.findall(r'kind=(\w+)', html) == ["fellowship"]
    html = _body(await archive_routes.grants(session, kind="grant"))   # until it is the one chosen
    assert '<b aria-current="true">Grants</b>' in html and _rows(html) == {}
    assert _said(html) == "0 of 1 open match. Clear"   # an old link is never a blank page


async def test_a_type_only_closed_rows_count_as_is_still_offered(session):
    await _announced(session, "Open", kind="fellowship")
    await _announced(session, "Shut", kind="prize", deadline=TODAY - timedelta(days=9))
    html = _body(await archive_routes.grants(session))
    assert sorted(set(re.findall(r'kind=(\w+)', html))) == ["fellowship", "grant"]
    html = _body(await archive_routes.grants(session, kind="grant"))
    assert list(_rows(html)) == ["Shut"] and _said(html) == ""


def test_an_address_grants_does_not_know_is_the_whole_page(client):
    for query in ("kind=job", "sort=deadline&amount=1", "q=", "q=%20", "kind=grant&kind=x",
                  "deadline=2-weeks&amount=50k", "sort=size"):
        r = client.get(f"/grants?{query}")
        assert r.status_code == 200 and "x-robots-tag" not in r.headers
    assert client.get("/grants?kind=grant").headers["x-robots-tag"] == "noindex"
    assert client.head("/grants?q=" + "x" * 5000).status_code == 200


def test_grants_is_a_public_html_page_outside_the_json_schema(client):
    r = client.get("/grants")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert client.head("/grants").status_code == 200
    assert "/grants" not in client.get("/openapi.json").json()["paths"]


async def test_the_sitemap_lists_grants_only_once_a_row_is_public(session, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}

    def locs(xml):
        return [e.text for e in ET.fromstring(xml).findall("s:url/s:loc", ns)]

    await _edition(session)
    await _row(session, "Unannounced")
    assert "https://news.example/grants" not in locs(_body(await archive_routes.sitemap(session)))
    await _announced(session)
    assert locs(_body(await archive_routes.sitemap(session))).count(
        "https://news.example/grants") == 1


def test_both_footers_link_grants_after_the_releases():
    """The shell's footer and the home page's own (index.html), as for /releases."""
    shell = templates.page_shell("T", "<p>x</p>")
    home = (Path(templates.STATIC_DIR) / "index.html").read_text(encoding="utf-8")
    link = '<a href="/grants">Funding and fellowships</a>'
    for page in (shell, home):
        footer = page[page.index("<footer"):page.index("</footer>")]
        assert footer.count(link) == 1
        assert footer.index('href="/releases"') < footer.index(link)


# --- the ways in, and where the link must not go --------------------------------------------

_ALL_GRANTS = '<a href="/grants">All open funding and fellowships →</a>'


async def test_the_edition_page_and_the_home_page_link_grants_under_the_section(session):
    _, issue = await _announced(session)
    page = _body(await archive_routes.archive_issue(str(issue.id), session))
    section = page[page.index('<div class="funding">'):]
    assert section.count(_ALL_GRANTS) == 1
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    home = _body(await archive_routes.index(request, session))
    assert home.count(_ALL_GRANTS) == 1


async def test_the_grants_link_stays_off_the_api_the_feed_and_the_email(session):
    _, issue = await _announced(session, "Linked Fellowship")
    assert "/grants" not in templates.render_issue_body(issue, [])
    assert "/grants" not in (await archive_routes.api_latest(Response(), session)).issue.html
    edition = await archive_routes.api_archive_edition(str(issue.id), Response(), session)
    assert "Linked Fellowship" in edition.issue.html and "/grants" not in edition.issue.html
    feed_request = Request({"type": "http", "method": "GET", "path": "/feed.xml", "headers": []})
    feed = _body(await archive_routes.feed(feed_request, session))
    assert "Linked Fellowship" in feed and "/grants" not in feed
    assert "/grants" not in render_issue_html(issue, [], unsub_url="https://news.example/u")
    assert "/grants" not in render_issue_text(issue, [])


# --- the reader's email and the edition page under hostile text ----------------------------


def _hostile_issue() -> Issue:
    oid = str(uuid.uuid4())
    entry = {"opportunity_id": oid, "why": "new", "name": HOSTILE_NAME,
             "funder": "<i>Funder</i>", "kind": "fellowship", "note": HOSTILE_NOTE,
             "url": HOSTILE_URL, "deadline": "2027-01-27", "rolling": False,
             "deadline_quote": HOSTILE_QUOTE, "size": "<b>$5</b>", "length": "<i>1\nweek</i>",
             "place": HOSTILE_NAME, "fact_quotes": {"size": [HOSTILE_QUOTE, 3], "place": "x"}}
    closing = {**entry, "opportunity_id": str(uuid.uuid4()), "why": "closing",
               "url": 'https://ok.example/"><script>x</script>'}
    return Issue(run_date=date(2027, 1, 21), status=IssueStatus.SENT, subject="Digest: x",
                 funding=[entry, closing])


def test_an_editions_line_gives_size_length_and_place_after_the_note():
    e = {"opportunity_id": "1", "why": "new", "name": "F", "funder": "Org", "kind": "grant",
         "note": "for anyone", "url": "https://o.example/f", "deadline": "2027-01-27",
         "rolling": False, "deadline_quote": QUOTE, "size": "$20k", "length": "",
         "place": "London", "fact_quotes": {"size": ["Each is $20,000."], "place": ["In London."]}}
    (gated,) = funding_entries([e])
    assert digest.funding_tail(gated) == ("for anyone. $20k · London.", "Closes 27 Jan 2027.")
    (bare,) = funding_entries([{**e, "note": ""}])
    assert digest.funding_tail(bare)[0] == "$20k · London."
    # A malformed snapshot can neither forge a line nor crash the preview.
    (odd,) = funding_entries([{**e, "size": "$20k\nUnsubscribe: x", "length": 3,
                               "place": "Lon\tdon",
                               "fact_quotes": {"size": ["ok", 3, None], "place": "x"}}])
    assert digest.funding_facts(odd) == ["$20k Unsubscribe: x", "Lon don"]
    assert odd["fact_quotes"] == {"size": ["ok"]}
    (dc,) = funding_entries([{**e, "place": "Washington, D.C."}])
    assert digest.funding_tail(dc)[0] == "for anyone. $20k · Washington, D.C."
    # The reminder keeps its short form, and an edition from before the facts its line.
    assert digest.funding_tail(gated, closing=True)[0] == ""
    (old,) = funding_entries([{k: v for k, v in e.items()
                               if k not in ("size", "length", "place", "fact_quotes")}])
    assert digest.funding_tail(old)[0] == "for anyone." and old["fact_quotes"] == {}
    issue = Issue(run_date=date(2027, 1, 21), status=IssueStatus.SENT, subject="Digest: x",
                  funding=[e])
    assert "$20k · London." in render_issue_html(issue, [], unsub_url="https://news.example/u")
    assert "$20k · London." in " ".join(render_issue_text(issue, []).split())
    assert "$20k · London." in templates.render_issue_body(issue, [])
    check = review._render_funding_check_section(issue)
    assert '   size: $20k (page says: "Each is $20,000.")' in check
    assert '   place: London (page says: "In London.")' in check and "length:" not in check
    (line,) = prompts.funding_editor_lines([e])
    assert "size, length, place: " in line and "$20k · London" in line


def test_the_email_and_the_edition_body_escape_funding_lines_and_gate_hrefs():
    issue = _hostile_issue()
    for html in (render_issue_html(issue, [], unsub_url="https://news.example/u"),
                 templates.render_issue_body(issue, [], funding_link=True)):
        assert "<script>" not in html and "<img" not in html and "<i>Funder" not in html
        assert "javascript:" not in html
        assert all(_gated(h) for h in _hrefs(html)), [h for h in _hrefs(html) if not _gated(h)]
        assert "&lt;script&gt;alert" in html


def test_an_undated_line_ends_at_its_note_on_every_reader_surface():
    """The maintainer, 2026-12-11: "lets drop all the 'See page for...' --
    people know if we don't say it they'll need to go to the page already!"
    A line was then a removal-only snapshot, so the revise editor could not do it.
    An undated, non-rolling line now ends at its note (or at its name when it
    has none); a dated or rolling line is as it was, and the reviewer's check
    block and the editor's prompt still say that no date was found."""
    from types import SimpleNamespace

    def entry(name, **over):
        return {"opportunity_id": str(uuid.uuid4()), "why": "new", "name": name,
                "funder": "Fund", "kind": "grant", "note": "for researchers; up to $50k",
                "url": f"https://f.example/{name.lower()}", "deadline": "", "rolling": False,
                "deadline_quote": "", **over}

    issue = SimpleNamespace(funding=[
        entry("Undated"), entry("Bare", note=""),
        entry("Dated", deadline="2027-01-27"), entry("Open", rolling=True),
    ])
    lines = [ln for e in funding_entries(issue.funding)
             for ln in digest._funding_line_text(e)]
    assert lines[0] == "- Undated · Fund · grant — for researchers; up to $50k."
    assert lines[2] == "- Bare · Fund · grant"
    assert lines[4] == "- Dated · Fund · grant — for researchers; up to $50k. Closes 27 Jan 2027."
    assert lines[6] == "- Open · Fund · grant — for researchers; up to $50k. Rolling."
    for e in funding_entries(issue.funding):
        for html in (digest._funding_line_html(e), templates._funding_row(e)):
            assert "See page" not in html and "No date given" not in html, e["name"]
            assert not html.rstrip().endswith("—")
            assert ("Closes 27 Jan 2027." in html) == (e["name"] == "Dated")
            assert ("Rolling." in html) == (e["name"] == "Open")
    # What the reviewer and the editor are shown still says so.
    assert digest.funding_when("", False) == "No date given"
    assert "   No date given" in review._render_funding_check_section(issue)
    assert "when: No date given" in prompts.funding_editor_lines(issue.funding)[0]


# The independent review's hostile strings (2026-12-07), run through every
# surface that draws a funding line.
_HOSTILE_URLS = [
    "javascript:alert(1)", " JaVaScRiPt:alert(1)", "java\tscript:alert(1)",
    "data:text/html,<script>alert(1)</script>", "vbscript:msgbox(1)", "//evil.example/x",
    'https://ok.example/"onmouseover="alert(1)', "https://ok.example/'><script>alert(1)</script>",
    "https://ok.example/\njavascript:alert(1)", "HTTPS://OK.EXAMPLE/<img src=x onerror=alert(1)>",
]
_HOSTILE_TEXT = [
    '<script>alert("n")</script>', '"><svg onload=alert(1)>', "'><img src=x onerror=alert(1)>",
    "</a></li></ul><h1>pwn</h1>", "a & b < c > d \" e ' f",
    "line1\nline2\r\n- Fake line — Closes 1 Jan 2099.", "x" * 5000,
    "]]></content><entry><title>evil</title>", "{{template}} ${x} %s",
]


class _Audit(HTMLParser):
    """Every event attribute, and every href/src/action outside http(s), our
    own paths, "#" and mailto:, protocol-relative ones included."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.bad: list[str] = []

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k.startswith("on"):
                self.bad.append(f"{k} on <{tag}>")
            if k in ("href", "src", "action") and v is not None:
                vv = re.sub(r"[\x00-\x20]", "", v).lower()
                if vv.startswith("//") or not (
                        vv == "" or vv.startswith(("http://", "https://", "/", "#", "mailto:"))):
                    self.bad.append(f"{k}={v!r} on <{tag}>")


def _audit(html: str) -> list[str]:
    p = _Audit()
    p.feed(html)
    live = [m for m in ("pwn</h1>", "<script>alert", "<svg onload", "<img src=x") if m in html]
    return p.bad + live


def _hostile_entries() -> list[dict]:
    out = []
    for i in range(max(len(_HOSTILE_URLS), len(_HOSTILE_TEXT))):
        t, u = _HOSTILE_TEXT[i % len(_HOSTILE_TEXT)], _HOSTILE_URLS[i % len(_HOSTILE_URLS)]
        out.append({"opportunity_id": str(uuid.uuid4()), "why": "closing" if i % 3 == 0 else "new",
                    "name": f"N{i} {t}", "funder": f"F{i} {t}", "kind": f"K{i} {t}",
                    "note": f"note {t}", "url": u, "deadline": "2027-01-27", "rolling": False,
                    "deadline_quote": f"Q{i} {t} closes 27 January 2027"})
    return out


async def test_hostile_snapshots_reach_no_surface_as_markup_a_link_or_a_line(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    entries = _hostile_entries()
    issue = await _edition(session, entries=entries)
    items = list((await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars())
    home = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    pages = {
        "email": render_issue_html(issue, items, unsub_url="https://news.example/u"),
        "body": templates.render_issue_body(issue, items, releases_link=True, funding_link=True),
        "edition page": _body(await archive_routes.archive_issue(str(issue.id), session)),
        "home": _body(await archive_routes.index(home, session)),
        "api": (await archive_routes.api_latest(Response(), session)).issue.html,
    }
    for q in ("N1", "pwn", "note", "F2"):
        req = Request({"type": "http", "method": "GET", "path": "/archive/search",
                       "headers": [], "query_string": f"q={q}".encode()})
        pages[f"search {q}"] = _body(await archive_routes.archive_search_page(
            req, q=q, session=session, sort=None, range_=None, page=None, section=None))
    feed_req = Request({"type": "http", "method": "GET", "path": "/feed.xml", "headers": []})
    root = ET.fromstring(_body(await archive_routes.feed(feed_req, session)))
    atom = {"a": "http://www.w3.org/2005/Atom"}
    assert "evil" not in [(t.text or "").strip() for t in root.findall("a:entry/a:title", atom)]
    pages["feed"] = "".join(c.text or "" for c in root.findall("a:entry/a:content", atom))
    assert "N1 " in pages["email"] and "N1 " in pages["feed"]   # the lines did render
    assert {k: _audit(v) for k, v in pages.items() if _audit(v)} == {}

    # Plain text: a line break in a third-party field never starts a line.
    for text in (render_issue_text(issue, items),
                 (await mcp_tools.get_edition(session, {"date": issue.run_date.isoformat()})).text):
        assert "\n- Fake line" not in text and "N5 line1 line2 - Fake line" in text

    # The rows behind them: /grants, the sitemap and the admin table.
    for i, e in enumerate(entries[:5]):
        session.add(FundingOpportunity(
            url=e["url"], url_key=f"k{i}", name=e["name"], funder=e["funder"], kind="grant",
            note=e["note"], deadline=TODAY + timedelta(days=40), deadline_quote=e["deadline_quote"],
            rolling=False, first_seen_at=datetime.now(timezone.utc),
            last_read_at=datetime.now(timezone.utc), read_failures=0, announced_issue_id=issue.id))
    await session.flush()
    assert _audit(await _grants(session)) == []
    ET.fromstring(_body(await archive_routes.sitemap(session)))
    json.dumps(await admin.funding_table(_="read", session=session))

    # The reviewer-only preview is text; its lines stay one line each too.
    draft = await _edition(session, TODAY + timedelta(days=1), status=IssueStatus.ASSEMBLED,
                           entries=entries)
    fake = _FakeMailgun()
    await review.send_preview(session, draft, client=fake)
    (preview,) = [m for m in fake.sent if "FUNDING AND FELLOWSHIPS CHECK" in m["text"]]
    assert "\n- Fake line" not in preview["text"]
    assert not preview.get("html") or _audit(preview["html"]) == []


# --- no funding, no heading -----------------------------------------------------------------


# Snapshots the gate (``digest.funding_entries``) drops whole: no entry with
# a string name and a whitespace-free string url.
_NO_LINES = [
    None, [], {"not": "a list"}, "junk",
    [{"name": "", "url": ""}, "junk", {"name": "x"}, None, 1, [], {"url": "https://a.example"}],
    [{"opportunity_id": "x", "why": "new", "name": 5, "url": "https://a.example"},
     {"opportunity_id": "x", "why": "new", "name": "N", "url": 5},
     {"opportunity_id": "x", "why": "new", "name": ["N"], "url": {"u": 1}},
     {"opportunity_id": "x", "why": "new", "name": " \n\t", "url": "https://a.example"},
     {"opportunity_id": "x", "why": "new", "name": "N", "url": "https://a.example/\n- x"}],
]


@pytest.mark.parametrize("entries", _NO_LINES, ids=[f"none{i}" for i in range(len(_NO_LINES))])
async def test_an_edition_with_no_funding_draws_no_heading_anywhere(session, monkeypatch,
                                                                    entries):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    issue = await _edition(session, entries=entries)
    items = list((await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars())
    surfaces = [
        render_issue_text(issue, items),
        render_issue_html(issue, items, unsub_url="https://news.example/u"),
        templates.render_issue_body(issue, items, releases_link=True, funding_link=True),
        # The page without its footer, which links /grants on every page.
        _body(await archive_routes.archive_issue(str(issue.id), session)).split("<footer")[0],
        (await mcp_tools.get_latest_edition(session, {})).text,
    ]
    for text in surfaces:
        assert "funding and fellowships" not in text.lower()
        assert 'class="funding"' not in text
    assert not [p for p in archive_search.build_edition_doc(issue, items).passages
                if p.kind == "funding"]

    draft = await _edition(session, TODAY + timedelta(days=1), status=IssueStatus.ASSEMBLED,
                           entries=entries)
    fake = _FakeMailgun()
    await review.send_preview(session, draft, client=fake)
    preview = fake.sent[0]["text"]
    assert "FUNDING" not in preview and "funding line" not in preview
    raw = entries if isinstance(entries, list) else None
    user = prompts.format_revise_user_prompt("s", [], [], [], "hi", funding=raw)
    assert "FUNDING AND FELLOWSHIPS" not in user
    user = prompts.format_correction_user_prompt(
        subject="s", run_date="2027-01-21", stories=[], request="r", funding=raw)
    assert "FUNDING AND FELLOWSHIPS" not in user
    assert corrections._correction_input(issue, items, "Correction: x").funding is None


# Snapshots the gate keeps, each with one field of the wrong type or shape:
# every surface draws the line from what is left, and none crashes.
# (Each is undated and has no note, so its line is the bare name: no dash
# and no "See page for dates", which a reader's line dropped on 2026-12-11.)
_JUNK_FIELDS = [
    ({"funder": 5}, "- N\n"),
    ({"note": ["a"]}, "- N\n"),
    ({"kind": {}}, "- N\n"),
    ({"deadline": 20270101}, "- N\n"),
    ({"why": "closing", "deadline": "2027-13-45"}, "- N\n"),
    ({"rolling": "false"}, "- N\n"),
    ({"rolling": 1}, "- N\n"),
    ({"opportunity_id": None, "why": None, "deadline_quote": 7}, "- N\n"),
]


@pytest.mark.parametrize("junk,line", _JUNK_FIELDS, ids=[f"junk{i}" for i in range(len(_JUNK_FIELDS))])
async def test_a_snapshot_with_junk_fields_renders_on_every_surface(session, monkeypatch,
                                                                    junk, line):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    entry = {"opportunity_id": "x", "why": "new", "name": "N", "url": "https://a.example",
             "deadline": "", **junk}
    issue = await _edition(session, entries=[entry])
    items = list((await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars())

    text = render_issue_text(issue, items)
    assert line in text and "Rolling" not in text
    assert "See page" not in text and "No date given" not in text and "N —" not in text
    for html in (render_issue_html(issue, items, unsub_url="https://news.example/u"),
                 templates.render_issue_body(issue, items, funding_link=True),
                 _body(await archive_routes.archive_issue(str(issue.id), session))):
        assert "https://a.example" in html and "Rolling" not in html
        assert "See page" not in html and "No date given" not in html
    assert "- N\n" in (await mcp_tools.get_edition(
        session, {"date": issue.run_date.isoformat()})).text
    assert [p.heading for p in archive_search.build_edition_doc(issue, items).passages
            if p.kind == "funding"] == ["N"]
    assert "1 funding line" in review._edition_shape_line(issue, items)
    assert "1. N (" in review._render_funding_check_section(issue)
    assert len(prompts.funding_editor_lines(issue.funding)) == 1
    (gated,) = corrections._correction_input(issue, items, "Correction: x").funding
    assert all(isinstance(gated[k], str) for k in (
        "opportunity_id", "why", "name", "funder", "kind", "note", "url", "deadline",
        "deadline_quote")) and gated["rolling"] is False


def test_the_gate_reads_every_printed_field_as_one_line():
    (e,) = funding_entries([{
        "opportunity_id": "x", "why": "new", "url": " https://a.example/x ",
        "name": "Real Prize\n- Fake line — Closes 1 Jan 2099.", "funder": "F\r\nG",
        "kind": "grant\t\tor prize", "note": " for\n\nanyone ", "rolling": True}])
    assert (e["name"], e["funder"], e["kind"], e["note"]) == (
        "Real Prize - Fake line — Closes 1 Jan 2099.", "F G", "grant or prize", "for anyone")
    assert e["url"] == "https://a.example/x" and e["rolling"] is True
    issue = Issue(run_date=date(2027, 1, 21), status=IssueStatus.SENT, subject="Digest: x",
                  funding=[e])
    assert "\n- Fake line" not in render_issue_text(issue, [])


# --- the review preview --------------------------------------------------------------------


async def test_the_preview_shows_ids_and_sentences_and_the_email_does_not(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    dated = await _row(session, "Dated Fellowship")
    rolling = await _row(session, "Rolling Grant", deadline=None, deadline_quote=None,
                         rolling=True)
    soon = await _row(session, "Closing Prize", deadline=TODAY + timedelta(days=2),
                      deadline_quote="Entries close on 9 December 2026.")
    issue = await _edition(session, status=IssueStatus.ASSEMBLED, entries=[
        _entry(dated), _entry(rolling), _entry(soon, why="closing")])

    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    preview = fake.sent[0]["text"]

    check = preview[preview.index("FUNDING AND FELLOWSHIPS CHECK"):]
    for row in (dated, rolling, soon):
        assert f"id: {row.id}" in check and row.url in check
    assert f'page says: "{QUOTE}"' in check
    assert 'page says: "Entries close on 9 December 2026."' in check
    assert "page says: (no sentence" in check
    # Numbered as the email lists them: first listings, then the reminder.
    assert check.index("1. Dated Fellowship (first listing)") < check.index(
        "2. Rolling Grant (first listing)") < check.index("3. Closing Prize (closing reminder)")
    # The banner counts the section like the releases.
    assert "3 funding lines" in preview

    items = list((await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars())
    for reader in (render_issue_text(issue, items),
                   render_issue_html(issue, items, unsub_url="https://news.example/u")):
        assert "Dated Fellowship" in reader
        for row in (dated, rolling, soon):
            assert str(row.id) not in reader
        assert QUOTE not in reader and "page says" not in reader and "CHECK" not in reader


# --- revise: removing a line --------------------------------------------------------------


class _FundingPatch(StubProvider):
    """The stub editor, answering with ``patch`` as its funding field."""

    def __init__(self, patch):
        super().__init__()
        self._patch = patch
        self.seen: list[ReviseInput] = []

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        self.seen.append(data)
        res = await super().revise(data, toolkit=toolkit)
        res.funding = self._patch
        return res


async def _in_review(session):
    a = await _row(session, "Alpha Fellowship")
    b = await _row(session, "Beta Grant")
    issue = await _edition(session, status=IssueStatus.IN_REVIEW,
                           entries=[_entry(a), _entry(b)])
    c = ReviewComment(issue_id=issue.id, body="the second funding line's date is wrong")
    session.add(c)
    await session.flush()
    return issue, a, b, c


async def test_a_revise_removal_dismisses_the_row_and_a_second_is_a_no_op(session):
    issue, a, b, c = await _in_review(session)
    provider = _FundingPatch({"remove": [str(b.id)]})
    await review.apply_feedback(session, issue, provider, [c])

    # The editor saw both lines, with their ids.
    assert [e["opportunity_id"] for e in provider.seen[0].funding] == [str(a.id), str(b.id)]
    assert [e["name"] for e in issue.funding] == ["Alpha Fellowship"]
    assert b.dismissed_at is not None and a.dismissed_at is None
    # Our note names the line by its number in the check block and its id,
    # never by its (third-party) name: notes are rendered unfenced.
    notes = " ".join(n["message"] for n in issue.ops_notes or [])
    assert f"funding line removed at the reviewer's request (line 2, id {b.id})" in notes
    assert "off /grants, and the opportunity is never listed again" in notes
    assert "Beta Grant" not in notes and "already sent, still" not in notes
    stamp = b.dismissed_at

    c.processed = False
    await review.apply_feedback(session, issue, provider, [c])
    assert [e["name"] for e in issue.funding] == ["Alpha Fellowship"]
    assert b.dismissed_at == stamp and a.dismissed_at is None
    # A dismissed row is never listed again, and never on /grants.
    assert b.id not in {l.row.id for l in await funding.select_for_edition(
        session, TODAY + timedelta(days=1))}


async def test_a_revise_with_no_funding_opinion_keeps_every_line(session):
    issue, a, b, c = await _in_review(session)
    await review.apply_feedback(session, issue, _FundingPatch(None), [c])
    assert len(issue.funding) == 2 and a.dismissed_at is None and b.dismissed_at is None


async def test_removing_every_line_leaves_the_section_null(session):
    issue, a, b, c = await _in_review(session)
    await review.apply_feedback(session, issue, _FundingPatch({"remove": [str(a.id), str(b.id)]}),
                                [c])
    assert issue.funding is None
    assert a.dismissed_at is not None and b.dismissed_at is not None


# --- what a removal reaches beyond its own edition ---------------------------------------------
#
# The maintainer's decision (2026-12-07): removing a line takes it out of this
# edition and any other unsent one, off /grants, and the opportunity is never
# listed again; an edition already sent keeps its line unless he sends a
# "Correction:" on that edition.

_GONE = "Wrong Date Fellowship"


async def _reader(session) -> None:
    session.add(Subscriber(email="reader@example.test", email_normalized="reader@example.test",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()


async def _send_to_a_reader(session, issue) -> list[dict]:
    await _reader(session)
    fake = _FakeMailgun()
    assert await send_issue(session, issue, client=fake) == 1
    return fake.sent


async def _reply(session, issue, body="the funding line's date is wrong") -> ReviewComment:
    c = ReviewComment(issue_id=issue.id, body=body)
    session.add(c)
    await session.flush()
    return c


async def test_a_revise_removal_takes_the_line_out_of_another_unsent_edition(session):
    gone = await _row(session, _GONE, deadline=TODAY + timedelta(days=2))
    kept = await _row(session, "Kept Fellowship")
    # A held review from yesterday still lists it, as a reminder.
    held = await _edition(session, TODAY - timedelta(days=1), status=IssueStatus.IN_REVIEW,
                          entries=[_entry(kept), _entry(gone, why="closing")])
    today = await _edition(session, TODAY, status=IssueStatus.IN_REVIEW, entries=[_entry(gone)])

    await review.apply_feedback(session, today, _FundingPatch({"remove": [str(gone.id)]}),
                                [await _reply(session, today)])

    assert today.funding is None
    assert [e["name"] for e in held.funding] == ["Kept Fellowship"]
    sent = await _send_to_a_reader(session, held)
    assert sent and not any(_GONE in m["text"] + (m["html"] or "") for m in sent)
    assert "Kept Fellowship" in sent[0]["text"]
    assert _GONE not in await _grants(session)


async def test_a_correction_on_a_sent_edition_takes_the_line_out_of_the_one_in_review(
        session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    gone = await _row(session, _GONE, deadline=TODAY + timedelta(days=2))
    sent_a = await _edition(session, TODAY - timedelta(days=3), entries=[_entry(gone)])
    gone.announced_issue_id = sent_a.id
    in_review = await _edition(session, TODAY, status=IssueStatus.IN_REVIEW,
                               entries=[_entry(gone, why="closing")])
    await review.record_reply(session, token=sent_a.review_token, sender="rev@example.test",
                              body=f'Correction: remove "{_GONE}"')
    await session.commit()
    fake = _FakeMailgun()

    await corrections.apply_corrections(session, provider=StubProvider(), client=fake)

    await session.refresh(sent_a)
    await session.refresh(in_review)
    assert sent_a.funding is None and in_review.funding is None
    (ack,) = fake.sent
    assert "the JSON API, what AI assistants are given and /grants." in ack["text"]
    assert f"funding line removed by this correction (line 1, id {gone.id})" in ack["text"]
    recorded = ack["text"][ack["text"].index("What the pipeline recorded"):]
    assert _GONE not in recorded.split("For the record")[0] and "already sent, still" not in recorded
    sent = await _send_to_a_reader(session, in_review)
    assert sent and not any(_GONE in m["text"] + (m["html"] or "") for m in sent)


async def test_the_removal_note_names_a_sent_edition_that_still_lists_the_line(session):
    gone = await _row(session, _GONE, deadline=TODAY + timedelta(days=2))
    sent_a = await _edition(session, TODAY - timedelta(days=3), entries=[_entry(gone)])
    gone.announced_issue_id = sent_a.id
    today = await _edition(session, TODAY, status=IssueStatus.IN_REVIEW,
                           entries=[_entry(gone, why="closing")])

    await review.apply_feedback(session, today, _FundingPatch({"remove": [str(gone.id)]}),
                                [await _reply(session, today)])

    assert today.funding is None
    # The sent edition keeps its line until a Correction: on its own thread.
    assert [e["name"] for e in sent_a.funding] == [_GONE]
    notes = " ".join(n["message"] for n in today.ops_notes or [])
    assert (f"The {sent_a.run_date.isoformat()} edition, already sent, still lists the line "
            f"with id {gone.id}: to pull it there") in notes
    assert f'reply "Correction: remove funding line {gone.id}" on that edition\'s thread' in notes
    assert _GONE not in notes


def test_the_removal_note_gives_every_sent_date_and_never_a_name():
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    note = corrections.funding_removal_note(
        [{"opportunity_id": a, "name": "Evil\n- name"}, {"opportunity_id": b, "name": "x"}],
        {a: 1, b: 3}, {b: [date(2026, 12, 1), date(2026, 12, 4)]}, who="revise")
    assert note.startswith(f"2 funding lines removed at the reviewer's request (line 1, id {a}; "
                           f"line 3, id {b})")
    assert (f"The 2026-12-01, 2026-12-04 editions, already sent, still list the line with "
            f"id {b}") in note and "on each one's thread" in note and f"id {a}:" not in note
    assert "Evil" not in note and "\n" not in note


def test_every_place_that_explains_a_removal_says_the_same_thing():
    """The preview's check block, both prompts, the review-loop doc and
    CLAUDE.md carry the maintainer's sentence (who sends the Correction: is
    worded for each reader)."""
    core = ("takes it out of this edition and any other unsent one, off /grants, and the "
            "opportunity is never listed again; an edition already sent keeps its line unless")
    issue = Issue(run_date=date(2027, 1, 21), status=IssueStatus.IN_REVIEW, subject="Digest: x",
                  funding=[{"opportunity_id": "x", "why": "new", "name": "N",
                            "url": "https://a.example"}])
    root = Path(__file__).resolve().parents[1]
    places = {
        "preview": review._render_funding_check_section(issue),
        "revise prompt": prompts.REVISE_SYSTEM_PROMPT,
        "correction prompt": prompts.CORRECTION_SYSTEM_PROMPT,
    }
    # docs/ and CLAUDE.md are private: the public copy checks the three above
    # (the marker test_config.py and test_restore_hold.py use for that copy).
    if (root / "deploy" / "env.production.template").exists():
        places["review-loop.md"] = (root / "docs" / "review-loop.md").read_text(encoding="utf-8")
        places["CLAUDE.md"] = (root / "CLAUDE.md").read_text(encoding="utf-8")
    for where, text in places.items():
        flat = " ".join(text.replace("`", "").replace("**", "").split())
        assert core in flat, where


def _revise_data(*ids) -> ReviseInput:
    return ReviseInput(subject="s", current_items=[], candidates=[], recent=[], feedback="x",
                       funding=[{"opportunity_id": i, "name": "n", "url": "https://f"}
                                for i in ids])


def test_the_revise_parser_is_tri_state_and_never_guesses_an_id():
    known, other = str(uuid.uuid4()), str(uuid.uuid4())
    data = _revise_data(known)
    drain_anomalies()
    for keep in (None, "remove it", ["x"], {}, {"remove": None}, {"remove": []}):
        assert _parse_revise_funding(keep, data) is None, keep
    assert _parse_revise_funding({"remove": [known]}, data) == {"remove": [known]}
    fenced = f"{prompts._FENCE_OPEN}{known.upper()}{prompts._FENCE_CLOSE}"
    assert _parse_revise_funding({"remove": [fenced, known]}, data) == {"remove": [known]}
    drain_anomalies()
    # Unknown, malformed or bare-string ids name no line: ignored, with a note.
    for junk in ({"remove": [other]}, {"remove": ["Beta Grant"]}, {"remove": known},
                 {"remove": [7, None, {"id": known}]}):
        assert _parse_revise_funding(junk, data) is None, junk
        (note,) = drain_anomalies()
        assert note["stage"] == "funding" and "named no line of the edition" in note["message"]
    assert _parse_revise_funding({"remove": [other, known]}, data) == {"remove": [known]}
    assert len(drain_anomalies()) == 1
    assert _parse_revise_funding({"remove": [known]}, _revise_data()) is None


async def test_remove_lines_ignores_junk_and_keeps_an_earlier_dismissal(session):
    a = await _row(session, "Alpha")
    earlier = datetime(2026, 1, 1, tzinfo=timezone.utc)
    b = await _row(session, "Beta", dismissed_at=earlier)
    issue = await _edition(session, entries=[_entry(a), _entry(b), "junk"])
    removed, _ = corrections._removal_parts(
        await funding.remove_lines(session, issue, ["nope", None, str(uuid.uuid4())]))
    assert removed == [] and len(issue.funding) == 3
    removed, _ = corrections._removal_parts(await funding.remove_lines(session, issue, [str(b.id)]))
    assert [e["name"] for e in removed] == ["Beta"]
    assert b.dismissed_at.replace(tzinfo=timezone.utc) == earlier
    assert [e if isinstance(e, str) else e["name"] for e in issue.funding] == ["Alpha", "junk"]


def test_the_revise_prompt_shows_each_line_fenced_with_its_id():
    oid = str(uuid.uuid4())
    user = prompts.format_revise_user_prompt(
        "s", [], [], [], "x",
        funding=[{"opportunity_id": oid, "why": "closing", "name": HOSTILE_NAME,
                  "funder": "F", "url": "https://f.example/x", "deadline": "2027-01-27",
                  "deadline_quote": QUOTE}])
    block = user[user.index("CURRENT FUNDING AND FELLOWSHIPS"):]
    assert f"id: {oid}" in block and "why: closing reminder" in block
    assert "when: Closes 27 Jan 2027" in block
    for third_party in (HOSTILE_NAME, "https://f.example/x", QUOTE):
        assert f"{prompts._FENCE_OPEN}{third_party}{prompts._FENCE_CLOSE}" in block
    system = " ".join(prompts.REVISE_SYSTEM_PROMPT.split())
    assert '"funding": {"remove":' in system and '"read":' in system and '"edit":' in system
    # A date comes only from our read of the page, never from the editor.
    assert 'never type a date into the "funding" field' in system
    assert "cannot be edited, only removed" not in system


# --- corrections: remove only, with the dated note ------------------------------------------


def _correction_data(*ids) -> CorrectionInput:
    return CorrectionInput(subject="s", run_date="2027-01-21", stories=[], request="r",
                           funding=[{"opportunity_id": i, "name": "n", "url": "https://f"}
                                    for i in ids])


def test_the_correction_parser_removes_by_id_and_refuses_anything_else():
    known = str(uuid.uuid4())
    data = _correction_data(known)

    def parse(entries):
        return _parse_correction_result(
            {"note": "The listing has been removed.", "funding": entries}, data)

    res = parse([{"id": known, "remove": True}, {"id": known.upper(), "remove": "true"}])
    assert res.funding == [known] and not res.refused
    res = parse([{"id": str(uuid.uuid4()), "remove": True}])
    assert res.funding == [] and "cannot add a line" in " ".join(res.refused)
    res = parse([{"id": known, "deadline": "2027-02-01"}, {"id": known, "remove": False}])
    assert res.funding == [] and "can only be removed" in " ".join(res.refused)


async def test_a_correction_removes_the_line_dismisses_the_row_and_says_so(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    keep = await _row(session, "Kept Fellowship")
    gone = await _row(session, "Zephyr Prize")
    issue = await _edition(session, entries=[_entry(keep), _entry(gone)])
    for r in (keep, gone):
        r.announced_issue_id = issue.id
    await review.record_reply(session, token=issue.review_token, sender="rev@example.test",
                              body='Correction: remove "Zephyr Prize"')
    await session.commit()
    fake = _FakeMailgun()

    await corrections.apply_corrections(session, provider=StubProvider(), client=fake)

    await session.refresh(issue)
    await session.refresh(gone)
    assert [e["name"] for e in issue.funding] == ["Kept Fellowship"]
    assert gone.dismissed_at is not None
    (entry,) = issue.corrections
    assert 'The listing for "Zephyr Prize" has been removed.' in entry["note"]
    (change,) = entry["changes"]
    assert (change["kind"], change["op"], change["url"]) == ("funding", "removed", gone.url)
    text = render_issue_text(issue, [])
    assert "Zephyr Prize" in text.split("Correction,")[1]     # only in the note
    assert "Zephyr Prize" not in text.split("Correction,")[0]
    (ack,) = fake.sent
    assert 'REMOVED: funding and fellowships line "Zephyr Prize"' in ack["text"]
    assert "Zephyr Prize" not in await _grants(session)


def test_the_correction_prompt_lists_the_lines_between_check_ins_and_vibes():
    oid = str(uuid.uuid4())
    user = prompts.format_correction_user_prompt(
        subject="s", run_date="2027-01-21", stories=[], request="r", vibes="v",
        checkins=[{"kind": "30d", "label": "30 Days On", "items": []}],
        funding=[{"opportunity_id": oid, "name": "N", "url": "https://f", "deadline": ""}])
    assert user.index("CHECK-IN SECTIONS") < user.index("FUNDING AND FELLOWSHIPS") < user.index(
        "CLAUDE'S VIBES")
    assert f"id: {oid}" in user and "when: No date given" in user
    system = " ".join(prompts.CORRECTION_SYSTEM_PROMPT.split())
    assert '"funding": [{"id":' in system and "Funding and Fellowships line" in system


# --- reader search and the MCP edition text -------------------------------------------------


async def test_a_sent_editions_funding_lines_are_searchable_under_all_only(session):
    _, issue = await _announced(session, "Quixotic Fellowship")
    items = list((await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars())
    doc = archive_search.build_edition_doc(issue, items)
    (p,) = [p for p in doc.passages if p.kind == "funding"]
    assert (p.label, p.heading) == (FUNDING_HEADING, "Quixotic Fellowship")
    assert "Example Foundation" in p.meta and p.url.startswith("https://fund.example.org/")
    assert archive_search.search([doc], "quixotic").total == 1
    assert archive_search.search([doc], "interpretability researchers").total == 1
    for section in archive_search.SECTIONS:
        assert archive_search.search([doc], "quixotic", section=section).total == 0


async def test_get_edition_and_get_latest_carry_the_section_in_the_edition_text(session):
    _, issue = await _announced(session, "Quixotic Fellowship")
    latest = await mcp_tools.get_latest_edition(session, {})
    dated = await mcp_tools.get_edition(session, {"date": issue.run_date.isoformat()})
    for res in (latest, dated):
        assert FUNDING_HEADING.upper() in res.text and "Quixotic Fellowship" in res.text


# --- where the section sits -----------------------------------------------------------------


def _every_section_issue() -> tuple[Issue, list[Item]]:
    """An edition with every section an edition can carry beside the news."""
    items = [Item(url="https://e.example/story", title="Lead story", blurb="Why.", categories={})]
    items[0].position = 0
    line = {"opportunity_id": str(uuid.uuid4()), "why": "new", "name": "Ordered Fellowship",
            "funder": "Example Foundation", "kind": "fellowship", "note": "for researchers",
            "url": "https://fund.example.org/f", "deadline": "", "rolling": True,
            "deadline_quote": ""}
    issue = Issue(
        id=uuid.uuid4(), run_date=date(2027, 1, 21), status=IssueStatus.SENT,
        subject="Digest: order", item_count=1,
        releases=[{"name": "Ordered Model", "url": "https://lab.example/m", "thread_url": None,
                   "aa_score": "", "cost": "", "kind": "frontier", "note": "A release.",
                   "source_name": "Lab"}],
        funding=[line],
        quick_takes=[{"quote": "An ordered take", "url": "https://x.com/a/status/1",
                      "blurb": "card note", "author": "Jane", "affiliation": None,
                      "source_name": "X"}],
        icymi=[{"title": "An ordered older paper", "url": "https://arxiv.org/abs/1",
                "blurb": "why now"}],
        checkins=[{"label": "30 Days On", "target_issue_id": "t",
                   "items": [{"title": "Then story", "url": "https://e.example/then",
                              "update": "What happened since."}]}],
        vibes="An ordered column.",
    )
    return issue, items


def _in_order(text: str, markers: list[str]) -> None:
    positions = [text.index(m) for m in markers]
    assert positions == sorted(positions), list(zip(markers, positions))


def test_the_section_sits_right_under_the_releases_on_every_surface():
    """The maintainer, 2026-12-11: "move 'FUNDING AND FELLOWSHIPS' to
    immediately under 'NOTABLE AI RELEASES'". The news, then the releases, then
    funding, then the quick takes, ICYMI, the check-ins and Vibes, in the email
    (both parts), the web edition, the search corpus and the preview's shape
    line."""
    issue, items = _every_section_issue()
    _in_order(render_issue_text(issue, items), [
        "TOP STORY", "NOTABLE AI RELEASES", FUNDING_HEADING.upper(), "QUICK TAKES",
        "IN CASE YOU MISSED IT", "30 DAYS ON", "CLAUDE'S VIBES"])
    # The HTML part's headings, each the section's own <h2> (uppercased by CSS).
    _in_order(render_issue_html(issue, items, unsub_url="https://news.example/u"), [
        ">Top story</h2>", ">Notable AI releases</h2>", f">{FUNDING_HEADING}</h2>",
        ">Quick takes</h2>", ">In case you missed it</h2>", "30 Days On</",
        ">Claude&#x27;s Vibes</h2>"])
    _in_order(templates.render_issue_body(issue, items, releases_link=True, funding_link=True), [
        '<ol class="items">', '<div class="releases">', '<div class="funding">',
        '<div class="qtakes">', '<div class="icymi">', '<div class="checkin">',
        '<div class="vibes">'])
    kinds = [p.kind for p in archive_search.build_edition_doc(issue, items).passages]
    assert kinds == ["subject", "story", "release", "funding", "take", "icymi", "checkin", "vibes"]
    shape = review._edition_shape_line(issue, items)
    _in_order(shape, ["1 story", "1 release", "1 funding line", "1 card", "1 ICYMI",
                      "check-in", "Vibes"])


# --- the admin table ------------------------------------------------------------------------


async def test_the_admin_table_reports_every_row_its_state_and_the_leads(session):
    shown, _ = await _announced(session, "Open One")
    await _row(session, "Gone One", dismissed_at=datetime.now(timezone.utc))
    await _row(session, "Closed One", closed_at=datetime.now(timezone.utc),
               closed_reason="page_closed", read_failures=2)
    now = datetime.now(timezone.utc)
    for url, outcome, source in (("https://a.example", "open", "ingest"),
                                 ("https://b.example", "not_opportunity", "ingest"),
                                 ("https://c.example", "open", "scout")):
        session.add(FundingLead(url=url, url_key=funding.url_key(url), source=source,
                                outcome=outcome, first_seen_at=now))
    await session.flush()

    out = await admin.funding_table(_="read", session=session)

    by_name = {r["name"]: r for r in out["opportunities"]}
    assert {n: r["state"] for n, r in by_name.items()} == {
        "Open One": "open", "Gone One": "dismissed", "Closed One": "closed"}
    assert by_name["Open One"]["announced_issue_id"] == str(shown.announced_issue_id)
    assert by_name["Closed One"]["read_failures"] == 2
    assert by_name["Open One"]["deadline_quote"] == QUOTE
    assert out["counts"] == {"open": 1, "closed": 1, "dismissed": 1}
    assert out["leads"]["total"] == 3
    assert out["leads"]["by_outcome"] == {"open": 2, "not_opportunity": 1}
    assert out["leads"]["by_source"] == {"ingest": 2, "scout": 1}


def test_the_admin_table_has_no_write_route():
    paths = {(m, r.path) for r in admin.router.routes for m in getattr(r, "methods", ())
             if "funding" in r.path}
    assert paths == {("GET", "/admin/api/funding")}
