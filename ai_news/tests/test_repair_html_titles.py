"""Tests for scripts/repair_html_titles.py — the one-off repair of titles that
carry an index page's date/category strapline (the html adapter's pre-2026-09-10
flattening of heading-less anthropic.com list rows)."""

import importlib.util
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import select

from ai_news.models import Issue, IssueStatus, Item, Source

_SPEC = importlib.util.spec_from_file_location(
    "repair_html_titles",
    Path(__file__).resolve().parent.parent / "scripts" / "repair_html_titles.py",
)
repair_html_titles = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(repair_html_titles)

PAGE = """<html><head><title>Short form \\ Anthropic</title>
<meta property="og:title" content="Short form"></head>
<body><h1 class="x">An alignment <em>assessment</em> of recent cybersecurity incidents</h1></body></html>"""


def test_page_titles_prefers_h1_then_og_title():
    assert repair_html_titles.page_titles(PAGE) == [
        "An alignment assessment of recent cybersecurity incidents",
        "Short form",
    ]
    assert repair_html_titles.page_titles("<html><body>no headline</body></html>") == []


def test_repaired_title_accepts_only_a_prefixed_copy():
    fn = repair_html_titles.repaired_title
    h1 = "An alignment assessment of recent cybersecurity incidents"
    assert fn("Sep 9, 2026 Alignment " + h1, [h1]) == h1
    # Multi-word categories split the same way — no guessing at the boundary.
    assert fn("Jul 28, 2026 Frontier Red Team Discovering weaknesses", ["Discovering weaknesses"]) == "Discovering weaknesses"
    # A rewritten page headline (og:title differs) is NOT adopted.
    assert fn("Aug 4, 2026 Announcements Tino Cuéllar to join Anthropic", ["Tino Cuéllar joins"]) is None
    # A nav-word first <h1> that happens to end the headline must not truncate
    # it: what comes off has to be the date + one to three words, on a word boundary.
    assert fn("Aug 4, 2026 Announcements Tino Cuéllar to join Anthropic", ["Anthropic"]) is None
    assert fn("Sep 9, 2026 Alignment An assessment", ["ssessment"]) is None
    assert fn("Sep 9, 2026 One Two Three Four An assessment", ["An assessment"]) is None
    # Equal or longer candidates never count; the stored title must be longer.
    assert fn(h1, [h1]) is None
    assert fn("", [h1]) is None
    # Entity/whitespace differences are normalised before the suffix check.
    assert fn("Jul 9, 2026 Announcements  Ben&#8217;s   trust", ["Ben’s trust"]) == "Ben’s trust"


@pytest.mark.asyncio
async def test_repair_rewrites_confirmed_rows_only(session):
    src = Source(key="anthropic_research", name="Anthropic Research", type="html", url="https://www.anthropic.com/research")
    session.add(src)
    await session.flush()
    bad = Item(source_id=src.id, url="https://www.anthropic.com/research/a", categories={},
               title="Sep 9, 2026 Alignment An alignment assessment of recent cybersecurity incidents")
    rewritten = Item(source_id=src.id, url="https://www.anthropic.com/research/b", categories={},
                     title="Aug 4, 2026 Announcements A headline the page no longer shows")
    unreachable = Item(source_id=src.id, url="https://www.anthropic.com/research/c", categories={},
                       title="Aug 5, 2026 Product Gone")
    clean = Item(source_id=src.id, url="https://www.anthropic.com/research/d", categories={},
                 title="September 9 is not a date prefix")
    # Not an html source: never fetched, whatever its title looks like.
    rss = Source(key="some_feed", name="Feed", type="rss", url="https://feed.example")
    session.add(rss)
    await session.flush()
    foreign = Item(source_id=rss.id, url="https://feed.example/x", categories={},
                   title="Sep 9, 2026 Alignment An alignment assessment of recent cybersecurity incidents")
    near_miss = Item(source_id=src.id, url="https://www.anthropic.com/research/e", categories={}, title="Sep 9, 2026")
    session.add_all([bad, rewritten, unreachable, clean, foreign, near_miss])
    await session.flush()
    fetched: list[str] = []

    pages = {
        bad.url: PAGE,
        rewritten.url: "<h1>Something else entirely</h1>",
    }

    async def fetch(url):
        fetched.append(url)
        if url not in pages:
            raise RuntimeError("404")
        return pages[url]

    fixed, skipped = await repair_html_titles.repair(session, apply=False, fetch=fetch)
    assert (fixed, skipped) == (1, 2)
    assert bad.title.startswith("Sep 9, 2026")  # dry-run writes nothing

    fixed, skipped = await repair_html_titles.repair(session, apply=True, fetch=fetch)
    assert (fixed, skipped) == (1, 2)
    await session.flush()
    titles = dict((await session.execute(select(Item.url, Item.title))).all())
    assert titles[bad.url] == "An alignment assessment of recent cybersecurity incidents"
    assert titles[rewritten.url].startswith("Aug 4, 2026")
    assert titles[unreachable.url].startswith("Aug 5, 2026")
    assert titles[clean.url] == "September 9 is not a date prefix"
    assert titles[foreign.url].startswith("Sep 9, 2026")  # rss row untouched
    assert titles[near_miss.url] == "Sep 9, 2026"  # date alone is not the shape
    assert foreign.url not in fetched and near_miss.url not in fetched


@pytest.mark.asyncio
async def test_repair_rewrites_snapshot_titles_across_issue_columns(session):
    """Check-ins / cards / ICYMI / the draft snapshot carry the title as JSON:
    a strapline-prefixed copy of a repaired item's title is rewritten in every
    column — also for an item repaired on an EARLIER run (already clean)."""
    src = Source(key="anthropic_research", name="Anthropic Research", type="html", url="https://www.anthropic.com/research")
    session.add(src)
    await session.flush()
    h1 = "An alignment assessment of recent cybersecurity incidents"
    now_bad = Item(source_id=src.id, url="https://www.anthropic.com/research/a", categories={},
                   title="Sep 9, 2026 Alignment " + h1)
    earlier = Item(source_id=src.id, url="https://www.anthropic.com/research/old", categories={},
                   title="Project Fetch: Phase two")  # repaired on a previous run
    session.add_all([now_bad, earlier])
    issue = Issue(run_date=date(2026, 7, 20), status=IssueStatus.SENT, subject="Digest: x",
                  checkins=[{"label": "30 Days On", "items": [
                      {"title": "Jun 18, 2026 Frontier Red Team Project Fetch: Phase two", "url": earlier.url, "update": "u"},
                      {"title": "Kept as is", "url": "https://elsewhere.example/p", "update": "u"},
                  ]}],
                  quick_takes=[{"title": "Sep 9, 2026 Alignment " + h1, "url": now_bad.url, "quote": "q"}],
                  icymi=[{"title": "Sep 9, 2026 Alignment " + h1, "url": "https://www.anthropic.com/research/unknown"}],
                  draft_snapshot={"items": [{"title": "Sep 9, 2026 Alignment " + h1, "url": now_bad.url, "position": 1}]})
    session.add(issue)
    await session.flush()

    async def fetch(url):
        return PAGE

    fixed, skipped = await repair_html_titles.repair(session, apply=True, fetch=fetch)
    assert (fixed, skipped) == (1, 0)
    await session.flush()
    session.expire_all()
    issue = (await session.execute(select(Issue))).scalar_one()
    assert issue.checkins[0]["items"][0]["title"] == "Project Fetch: Phase two"
    assert issue.checkins[0]["items"][1]["title"] == "Kept as is"
    assert issue.quick_takes[0]["title"] == h1 and issue.quick_takes[0]["quote"] == "q"
    assert issue.icymi[0]["title"].startswith("Sep 9, 2026")  # no item behind that url: left alone
    assert issue.draft_snapshot["items"][0]["title"] == h1
