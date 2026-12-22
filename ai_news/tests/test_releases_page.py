"""Tests for the public release timeline (GET /releases) and the ways in to it.

The page is every visible edition's "Notable AI releases" register flattened
into one dated list. It reads through the archive's visibility rules and draws
each line with the edition page's own row markup.
"""

import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi import Request, Response

from ai_news import config
from ai_news.digest import render_issue_html, render_issue_text
from ai_news.models import Issue, IssueStatus
from server import STATIC_DIR, archive_routes, templates


# --- helpers ----------------------------------------------------------------


def _line(name="Model A", url="https://lab.example/a", **fields) -> dict:
    return {"name": name, "url": url, "note": "a one-clause note", **fields}


async def _edition(session, run_date, releases, *, status=IssueStatus.SENT, subject="An edition"):
    issue = Issue(
        run_date=run_date, status=status, subject=subject, releases=releases, item_count=0,
        sent_at=(
            datetime(run_date.year, run_date.month, run_date.day, 13, tzinfo=timezone.utc)
            if status == IssueStatus.SENT else None
        ),
    )
    session.add(issue)
    await session.flush()
    return issue


def _body(resp) -> str:
    return resp.body.decode("utf-8")


async def _page(session) -> str:
    resp = await archive_routes.releases(session)
    assert resp.status_code == 200
    return _body(resp)


def _timeline(html: str) -> str:
    """The list itself, without the shell (whose footer links /releases too)."""
    return html[html.index('<div class="card releases timeline">'):html.index("<footer")]


# --- what the page lists ----------------------------------------------------


async def test_only_visible_editions_reach_the_page(session, monkeypatch):
    """Every public read goes through ``_visible_conditions``: an edition under
    the archive floor, a draft and one still in review are not on the page."""
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 9, 23), raising=False)
    early = await _edition(session, date(2026, 9, 22), [_line("Hidden Early Model")])
    shown = await _edition(session, date(2026, 9, 23), [_line("Shown Model")])
    draft = await _edition(session, date(2026, 9, 24), [_line("Draft Model")],
                           status=IssueStatus.ASSEMBLED)
    review = await _edition(session, date(2026, 9, 25), [_line("Review Model")],
                            status=IssueStatus.IN_REVIEW)

    html = await _page(session)

    assert "Shown Model" in html and f'href="/archive/{shown.id}"' in html
    for hidden, name in ((early, "Hidden Early Model"), (draft, "Draft Model"),
                         (review, "Review Model")):
        assert name not in html
        assert str(hidden.id) not in html


async def test_an_edition_without_a_register_is_absent(session):
    """No register (None, an empty list, or rows with no URL) means no line and
    no link to that edition."""
    listed = await _edition(session, date(2026, 10, 3), [_line("Listed Model")])
    blanks = [
        await _edition(session, date(2026, 10, 4), None),
        await _edition(session, date(2026, 10, 5), []),
        await _edition(session, date(2026, 10, 6), [{"name": "No URL Model", "url": " "}]),
    ]

    html = await _page(session)

    assert f'href="/archive/{listed.id}"' in html
    assert "No URL Model" not in html
    for issue in blanks:
        assert str(issue.id) not in html


async def test_lines_run_newest_first_grouped_by_month(session):
    """Editions newest first, an edition's own lines in the order it listed
    them, and one heading per month."""
    await _edition(session, date(2026, 9, 30), [_line("September Model")])
    await _edition(session, date(2026, 11, 2), [_line("November Early")])
    await _edition(session, date(2026, 10, 15), [_line("October Model")])
    await _edition(session, date(2026, 11, 9), [_line("November First"), _line("November Second")])

    html = _timeline(await _page(session))

    order = ["November 2026", "November First", "November Second", "November Early",
             "October 2026", "October Model", "September 2026", "September Model"]
    positions = [html.index(text) for text in order]
    assert positions == sorted(positions)
    for month in ("November 2026", "October 2026", "September 2026"):
        assert html.count(f"<h2>{month}</h2>") == 1


async def test_a_days_releases_share_one_date_linked_to_its_edition(session):
    """The date stands once beside a day's releases, not on every line."""
    issue = await _edition(session, date(2026, 11, 9), [_line("First"), _line("Second")])

    html = _timeline(await _page(session))

    dated = (f'<a href="/archive/{issue.id}" title="Read that day’s edition">'
             '<span class="rel-dow">Mon</span> <time datetime="2026-11-09">9 Nov</time></a>')
    assert html.count(dated) == 1
    assert html.count('<div class="rel-day">') == 1
    assert html.count('<article class="rel">') == 2
    assert html.index(dated) < html.index("First") < html.index("Second")


async def test_a_release_is_a_block_with_the_edition_lines_fields_and_links(session):
    """Name as a heading with the kind tag as stored, the note as a sentence,
    then one labelled line of facts. The name and thread links are the very
    ones the edition page draws (one helper), so neither layout can link
    something the other refuses."""
    issue = await _edition(session, date(2026, 11, 9), [
        _line("Claude Opus 5.5", "https://lab.example/opus", kind="frontier",
              thread_url="https://x.com/lab/status/1", aa_score="AA Intelligence Index 58",
              cost="$0.20 / $4 / $20 per MTok", note="the new flagship"),
        _line("Talker 2", "https://lab.example/talker", kind="voice"),
        _line("Speaker 3", "https://lab.example/speaker", kind="speech"),
    ])

    timeline = _timeline(await _page(session))
    edition = templates._render_releases(issue)

    name = ('<a class="rel-name" href="https://lab.example/opus" target="_blank" '
            'rel="noopener noreferrer">Claude Opus 5.5</a>')
    assert name in edition
    assert f'<h3 class="rel-title">{name}</h3><span class="rel-kind">frontier</span>' in timeline
    assert '<p class="rel-note">the new flagship</p>' in timeline
    # The intro defines both, so a line carries the short forms.
    assert '<span class="rel-label">Score</span> AA Index 58</span>' in timeline
    assert '<span class="rel-label">Price</span> $0.20 cached / $4 in / $20 out</span>' in timeline
    assert "per MTok" not in timeline
    assert ('<a class="rel-thread" href="https://x.com/lab/status/1" target="_blank" '
            'rel="noopener noreferrer">Launch thread</a>') in timeline
    # The kind tag is shown as stored: "voice" and "speech" are not merged.
    assert '<span class="rel-kind">voice</span>' in timeline
    assert '<span class="rel-kind">speech</span>' in timeline


async def test_a_release_with_no_facts_has_no_facts_line(session):
    """11 of 61 production lines carried a score and 22 a price (2026-11-15):
    an empty labelled row on the other lines would be most of the page."""
    await _edition(session, date(2026, 11, 9), [
        _line("Bare"),
        _line("Open One", kind="open weights", cost="open weights"),
        {"name": "No note", "url": "https://lab.example/n"},
    ])

    html = _timeline(await _page(session))

    assert "rel-facts" not in html and "rel-label" not in html
    # A price that only repeats the kind tag is printed once, as the tag.
    assert html.count("open weights") == 1
    assert html.count('<p class="rel-note">') == 2
    assert '<span class="rel-kind">' in html and html.count('<span class="rel-kind">') == 1


async def test_month_buttons_jump_to_each_month_and_count_it(session):
    await _edition(session, date(2026, 11, 9), [_line("A"), _line("B")])
    await _edition(session, date(2026, 11, 2), [_line("C")])
    await _edition(session, date(2026, 10, 15), [_line("D")])

    html = await _page(session)

    nav = html[html.index('<nav class="rel-jump"'):]
    nav = nav[:nav.index("</nav>")]
    assert '<a href="#m-2026-11">November 2026 <span>3</span></a>' in nav
    assert '<a href="#m-2026-10">October 2026 <span>1</span></a>' in nav
    timeline = _timeline(html)
    assert '<section class="rel-month" id="m-2026-11">' in timeline
    assert '<section class="rel-month" id="m-2026-10">' in timeline
    assert "<span>3 releases</span>" in timeline and "<span>1 release</span>" in timeline


async def test_one_month_needs_no_jump_buttons(session):
    await _edition(session, date(2026, 11, 9), [_line("A")])

    assert "rel-jump" not in await _page(session)


async def test_the_list_comes_before_the_subscribe_pitch(session):
    """The pitch sat between the intro and the list, pushing the first
    release below the fold."""
    await _edition(session, date(2026, 11, 9), [_line("A")])

    html = await _page(session)

    assert html.index('<div class="card releases timeline">') < html.index(templates.subscribe_pitch())


async def test_a_hostile_register_is_escaped_and_its_urls_gated(session):
    """Register fields are third-party text: every string is escaped and only
    an http(s) URL becomes an href."""
    await _edition(session, date(2026, 11, 9), [
        {"name": '<script>alert("n")</script>', "url": "javascript:alert(1)",
         "thread_url": "javascript:alert(2)", "kind": "<b>kind</b>",
         "aa_score": '"><img src=x onerror=alert(3)>', "cost": "<i>free</i>",
         "note": "</li></ul><script>alert(4)</script>"},
        {"name": 'Quote"Breaker', "url": 'https://lab.example/a"onmouseover="alert(5)',
         "thread_url": "data:text/html,<script>alert(6)</script>"},
    ])

    # The page's own subscribe script is ours; anything else script-shaped isn't.
    html = _timeline(await _page(session)).replace(templates.MINI_SUBSCRIBE_SCRIPT, "")

    for raw in ("<script>", "<b>kind</b>", "<img", "<i>free</i>", "javascript:", "data:text"):
        assert raw not in html, raw
    assert "&lt;script&gt;alert(&quot;n&quot;)&lt;/script&gt;" in html
    # A non-http(s) announcement URL leaves the name unlinked; no thread link.
    assert '<span class="rel-name">&lt;script&gt;' in html
    assert "rel-thread" not in html
    # A quote in a real URL cannot close the attribute.
    assert 'href="https://lab.example/a&quot;onmouseover=&quot;alert(5)"' in html
    # The hostile kind, score, price and note each land escaped in their slot.
    assert '<span class="rel-kind">&lt;b&gt;kind&lt;/b&gt;</span>' in html
    assert "&lt;img src=x onerror=alert(3)&gt;" in html and "&lt;i&gt;free&lt;/i&gt;" in html
    assert html.count('<article class="rel">') == 2 and html.count("</article>") == 2


async def test_outbound_links_open_a_new_tab_and_site_links_do_not(session):
    """The site-wide rule (docs/editorial.md#digest-rendering), on this page."""
    await _edition(session, date(2026, 11, 9), [
        _line("Model A", thread_url="https://x.com/lab/status/1"),
        _line("Unlinked", "ftp://lab.example/a"),
    ])

    html = await _page(session)

    tags = re.findall(r"<a\s[^>]*>", html)
    assert any("lab.example" in t for t in tags) and any("x.com" in t for t in tags)
    for tag in tags:
        href = re.search(r'href="([^"]*)"', tag).group(1)
        outbound = href.startswith(("http://", "https://"))
        assert ("_blank" in tag) is outbound, href
        if outbound:
            assert 'rel="noopener noreferrer"' in tag, href


async def test_an_empty_archive_is_a_plain_nothing_yet_page(session):
    await _edition(session, date(2026, 11, 9), None)

    resp = await archive_routes.releases(session)
    html = _body(resp)

    assert resp.status_code == 200
    assert "AI releases, day by day" in html
    assert "No releases have been listed yet" in html
    assert "rel-month" not in html and "rel-jump" not in html


# --- the page around the list -----------------------------------------------


async def test_the_page_is_an_indexable_shell_page(session, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    await _edition(session, date(2026, 9, 23), [_line("Oldest")])
    await _edition(session, date(2026, 11, 9), [_line("One"), _line("Two")])

    html = await _page(session)

    assert "<title>AI Releases, Day by Day · Integuide AI News</title>" in html
    assert "<h1>AI releases, day by day</h1>" in html
    assert '<link rel="canonical" href="https://news.example/releases">' in html
    assert '<meta property="og:url" content="https://news.example/releases">' in html
    assert '<meta property="og:type" content="website">' in html
    assert '<meta property="og:image" content="https://news.example/static/icon-512.png">' in html
    description = re.search(r'<meta name="description" content="([^"]*)">', html).group(1)
    assert "3 AI releases" in description and "23 Sep 2026" in description
    assert len(description) <= 160
    assert f'<meta property="og:description" content="{description}">' in html
    # The lede says what the figures are and that many lines have none.
    assert "Artificial Analysis Intelligence Index (AA Index)" in html
    assert "per million tokens" in html and "launch day" in html and "had none" in html
    # No fifth nav item (four wrap on a phone already): it sits under Archive.
    nav = html[html.index('<nav class="dateline">'):html.index("</nav>")]
    assert nav.count("<a ") == 4 and "/releases" not in nav
    assert '<a href="/archive" class="active">Archive</a>' in nav
    # A visitor from search is told what this is, as on the archive index.
    assert html.count(templates.subscribe_pitch()) == 1


def test_the_description_counts_one_release_in_the_singular():
    issue = Issue(run_date=date(2026, 11, 9), status=IssueStatus.SENT, releases=[_line()])
    assert archive_routes._releases_description([issue]).startswith("1 AI release listed")
    assert "release" in archive_routes._releases_description([])


def test_the_route_is_a_public_page_outside_the_json_schema(client):
    r = client.get("/releases")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "AI releases, day by day" in r.text
    assert "/releases" not in client.get("/openapi.json").json()["paths"]


async def test_the_sitemap_lists_the_page_once_a_register_exists(session, monkeypatch):
    """Listed with the send instant of the newest edition that added a line:
    that is when the page last changed, not the newest send."""
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}

    await _edition(session, date(2026, 11, 10), None)
    xml = _body(await archive_routes.sitemap(session))
    locs = [e.text for e in ET.fromstring(xml).findall("s:url/s:loc", ns)]
    assert "https://news.example/releases" not in locs   # nothing to show yet

    await _edition(session, date(2026, 11, 9), [_line()])
    await _edition(session, date(2026, 11, 8), [_line()])
    xml = _body(await archive_routes.sitemap(session))
    locs = [e.text for e in ET.fromstring(xml).findall("s:url/s:loc", ns)]
    assert locs.count("https://news.example/releases") == 1
    assert ("<loc>https://news.example/releases</loc>"
            "<lastmod>2026-11-09T13:00:00+00:00</lastmod>") in xml


async def test_the_sitemap_ignores_a_hidden_editions_register(session, monkeypatch):
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 11, 1), raising=False)
    await _edition(session, date(2026, 10, 31), [_line()])
    await _edition(session, date(2026, 11, 2), None)
    assert "/releases" not in _body(await archive_routes.sitemap(session))


# --- the ways in ------------------------------------------------------------

_ALL_RELEASES = '<p class="rel-all"><a href="/releases">All releases →</a></p>'


async def test_the_edition_page_links_the_timeline_under_its_register(session):
    issue = await _edition(session, date(2026, 11, 9), [_line()])

    html = _body(await archive_routes.archive_issue(str(issue.id), session))

    card = html[html.index('<div class="releases">'):html.index('class="caveat"')]
    assert card.count(_ALL_RELEASES) == 1
    assert card.index('class="rel-list"') < card.index(_ALL_RELEASES)


async def test_an_edition_with_no_register_gets_no_link_in_its_body(session):
    issue = await _edition(session, date(2026, 11, 9), None)
    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert "rel-all" not in html
    assert "rel-all" not in templates.render_issue_body(issue, [], releases_link=True)


async def test_the_home_page_links_the_timeline_under_todays_register(session):
    await _edition(session, date(2026, 11, 9), [_line()])
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})

    html = _body(await archive_routes.index(request, session))

    assert '<section id="today" class="today reveal" style="--i:2">' in html
    assert html.count(_ALL_RELEASES) == 1


async def test_the_link_stays_off_the_api_the_feed_and_the_email(session):
    """The link is page chrome. The edition body the JSON API and the feed
    carry is content only, and the email has its own renderer."""
    issue = await _edition(session, date(2026, 11, 9), [_line()])

    assert "/releases" not in templates.render_issue_body(issue, [])
    assert "/releases" not in (await archive_routes.api_latest(Response(), session)).issue.html
    edition = await archive_routes.api_archive_edition(str(issue.id), Response(), session)
    assert "/releases" not in edition.issue.html

    feed_request = Request({"type": "http", "method": "GET", "path": "/feed.xml", "headers": []})
    feed = _body(await archive_routes.feed(feed_request, session))
    assert "Model A" in feed and "/releases" not in feed

    assert "/releases" not in render_issue_html(issue, [], unsub_url="https://news.example/u")
    assert "/releases" not in render_issue_text(issue, [])


def test_the_archive_index_links_the_timeline():
    issue = Issue(run_date=date(2026, 11, 9), status=IssueStatus.SENT, subject="S", item_count=0)
    issue.id = "11111111-1111-1111-1111-111111111111"
    for issues in ([issue], []):
        intro = templates.render_archive_index(issues).split('class="card', 1)[0]
        assert 'href="/releases"' in intro


def test_every_page_footer_links_the_timeline():
    """Both footers (the shell's and the landing page's own) carry the link, so
    the page is one click from anywhere without a fifth nav item."""
    shell = templates.page_shell("T", "<p>x</p>")
    index_html = Path(STATIC_DIR, "index.html").read_text(encoding="utf-8")
    for page in (shell, index_html):
        footer = page[page.index("<footer"):page.index("</footer>")]
        assert 'href="/releases"' in footer


def test_the_link_is_styled_in_the_shared_edition_stylesheet():
    """The landing page loads issue.css but not app.css, and both web pages
    show the link, so its rule lives with the register's other rules."""
    assert ".releases .rel-all" in Path(STATIC_DIR, "issue.css").read_text(encoding="utf-8")
    app_css = re.sub(r"/\*.*?\*/", "", Path(STATIC_DIR, "app.css").read_text(encoding="utf-8"),
                     flags=re.S)
    assert ".rel-all" not in app_css
    assert ".timeline .rel-day" in app_css
