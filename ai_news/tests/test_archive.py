"""Tests for the public web archive feature (routes + templates + nav)."""

import re
import uuid
from datetime import date, datetime, timedelta, timezone

from fastapi import Response

from ai_news import config
from ai_news.models import Issue, IssueStatus, Item, ItemStatus
from server import archive_routes, templates


# --- helpers ----------------------------------------------------------------


async def _sent_issue(session, *, run_date, subject="An edition", n_items=2, intro="The intro."):
    issue = Issue(
        run_date=run_date, status=IssueStatus.SENT, subject=subject, intro=intro,
        sent_at=datetime(run_date.year, run_date.month, run_date.day, 13, tzinfo=timezone.utc),
        item_count=n_items,
    )
    session.add(issue)
    await session.flush()
    for pos in range(n_items):
        session.add(Item(
            url=f"https://e/{issue.id}/{pos}", title=f"Story {pos}",
            blurb=f"Why {pos} matters.", relevance_score=90 - pos, categories={"topic": "demo"},
            status=ItemStatus.INCLUDED, issue_id=issue.id, position=pos,
        ))
    await session.flush()
    return issue


def _body(resp) -> str:
    return resp.body.decode("utf-8")


# --- index route ------------------------------------------------------------


async def test_archive_index_lists_sent_grouped(session):
    await _sent_issue(session, run_date=date(2026, 5, 30), subject="May edition")
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="June edition")

    resp = await archive_routes.archive(session)
    html = _body(resp)
    assert resp.status_code == 200
    assert "May edition" in html and "June edition" in html
    # links to the per-issue pages
    assert "/archive/" in html
    # month-group headers
    assert "June 2026" in html and "May 2026" in html
    # the Trends + Prediction-markets cards are removed for now (not ready yet)
    assert "Trends over time" not in html
    assert "Prediction markets" not in html


async def test_archive_floor_hides_early_editions(session, monkeypatch):
    """ARCHIVE_MIN_RUN_DATE hides earlier editions from every public surface."""
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 6, 14), raising=False)
    early = await _sent_issue(session, run_date=date(2026, 6, 13), subject="Old edition")
    recent = await _sent_issue(session, run_date=date(2026, 6, 14), subject="New edition")

    # index: only the on/after-floor edition is listed
    html = _body(await archive_routes.archive(session))
    assert "New edition" in html and "Old edition" not in html

    # per-issue page: the hidden edition 404s, the visible one renders
    assert (await archive_routes.archive_issue(str(early.id), session)).status_code == 404
    assert (await archive_routes.archive_issue(str(recent.id), session)).status_code == 200

    # /api/latest surfaces the newest VISIBLE edition, never a hidden one
    latest = await archive_routes.api_latest(Response(), session)
    assert latest.issue is not None and latest.issue.subject == "New edition"

    # /api/archive JSON list excludes the hidden edition too
    archive_json = await archive_routes.api_archive(Response(), session)
    subjects = {s.subject for s in archive_json.issues}
    assert "New edition" in subjects and "Old edition" not in subjects

    # prev/next nav on the visible edition must not link the hidden pre-floor one
    issue_html = _body(await archive_routes.archive_issue(str(recent.id), session))
    assert f"/archive/{early.id}" not in issue_html


# --- home page: Today's Issue is server-rendered ------------------------------


def _get(method="GET"):
    from starlette.requests import Request
    return Request({"type": "http", "method": method, "path": "/", "headers": []})


async def test_home_renders_todays_issue_with_its_permalink(session, monkeypatch):
    """2026-10-17: the home page is the most-crawled news URL, but its edition
    came from a browser fetch, so the HTML Googlebot fetched linked no edition
    (and most editions under a month old were unindexed). Now the newest
    VISIBLE edition and its /archive/<id> link are in the HTML itself."""
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 6, 2), raising=False)
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="Hidden early one")
    older = await _sent_issue(session, run_date=date(2026, 6, 2), subject="Yesterday")
    issue = await _sent_issue(session, run_date=date(2026, 6, 3), subject="Digest: <b>Bold</b> & co")

    resp = await archive_routes.index(_get(), session)
    html = _body(resp)

    assert resp.status_code == 200 and resp.headers["cache-control"] == "public, max-age=300"
    assert '<section id="today" class="today reveal" style="--i:2">' in html          # no longer hidden
    assert f'<a id="today-link" href="/archive/{issue.id}">' in html
    assert '<p class="meta" id="today-date">Wednesday 3 June 2026</p>' in html
    # subject escaped, and without the email's "Digest:" prefix
    assert 'id="today-subject">&lt;b&gt;Bold&lt;/b&gt; &amp; co</h2>' in html
    items = await archive_routes._ordered_items(session, issue)
    assert templates.render_issue_body(issue, items) in html     # one renderer, as /api/latest
    assert f'href="/archive/{older.id}"' not in html                # only the newest is linked
    assert "Hidden early one" not in html
    assert 'fetch("/api/latest"' not in html


async def test_home_before_the_first_edition_keeps_the_section_hidden(session):
    html = _body(await archive_routes.index(_get(), session))
    assert '<section id="today" class="today reveal" style="--i:2" hidden>' in html
    assert '<a id="today-link" href="/archive">' in html


async def test_home_head_skips_the_db_and_sends_no_body(session):
    class _NoDB:
        async def execute(self, *a, **kw):
            raise AssertionError("HEAD must not read the DB")

    resp = await archive_routes.index(_get("HEAD"), _NoDB())
    assert resp.status_code == 200 and resp.body == b""
    assert resp.headers["content-type"].startswith("text/html")


async def test_home_db_failure_serves_the_page_without_todays_issue(session):
    class _BrokenDB:
        async def execute(self, *a, **kw):
            raise RuntimeError("connection refused")

    resp = await archive_routes.index(_get(), _BrokenDB())
    assert resp.status_code == 200
    assert '<section id="today" class="today reveal" style="--i:2" hidden>' in _body(resp)
    # a transient failure is not cached: the next load tries again (review on #793)
    assert resp.headers["cache-control"] == "no-store"


async def test_home_render_failure_serves_the_page_without_todays_issue(session, monkeypatch):
    """A renderer crash on a malformed stored field hid the section when the
    browser did this; server-side it must not take the whole home page down."""
    await _sent_issue(session, run_date=date(2026, 6, 3), subject="Broken")

    def _boom(issue, items, **kwargs):
        raise ValueError("malformed quick_takes")

    monkeypatch.setattr(templates, "render_issue_body", _boom)
    resp = await archive_routes.index(_get(), session)
    assert resp.status_code == 200
    assert '<section id="today" class="today reveal" style="--i:2" hidden>' in _body(resp)
    assert resp.headers["cache-control"] == "no-store"


def test_render_home_never_rescans_the_edition_body(monkeypatch):
    """A slot string inside the rendered edition is left exactly as rendered."""
    issue = Issue(run_date=date(2026, 6, 3), status=IssueStatus.SENT, subject="S")
    issue.id = "11111111-1111-1111-1111-111111111111"
    inner = '<a id="today-link" href="/archive">'
    monkeypatch.setattr(templates, "render_issue_body", lambda i, items, **kwargs: inner)
    out = archive_routes.render_home("".join(archive_routes._TODAY_SLOTS), issue, [])
    assert f'<a id="today-link" href="/archive/{issue.id}">' in out
    assert f'<div id="today-body">{inner}</div>' in out


def test_render_home_leaves_a_reworked_page_alone():
    """If index.html stops carrying the slots, serve it as-is rather than half-filled."""
    issue = Issue(run_date=date(2026, 6, 3), status=IssueStatus.SENT, subject="S")
    page = "<html><section id=\"today\">changed markup</section></html>"
    assert archive_routes.render_home(page, issue, []) == page


async def test_archive_index_excludes_unsent(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="Shipped edition")
    draft = Issue(run_date=date(2026, 6, 2), status=IssueStatus.ASSEMBLED, subject="Draft edition")
    session.add(draft)
    await session.flush()

    html = _body(await archive_routes.archive(session))
    assert "Shipped edition" in html
    assert "Draft edition" not in html


async def test_archive_index_shows_more_than_60(session):
    for d in range(1, 31):
        await _sent_issue(session, run_date=date(2026, 4, d), subject=f"April {d}", n_items=1)
    for d in range(1, 32):
        await _sent_issue(session, run_date=date(2026, 5, d), subject=f"May {d}", n_items=1)

    issues = await archive_routes._sent_issues(session)
    assert len(issues) == 61  # the old seed capped at 60
    html = _body(await archive_routes.archive(session))
    assert "April 1" in html and "May 31" in html


# --- single issue route -----------------------------------------------------


async def test_archive_issue_renders_items(session):
    issue = await _sent_issue(session, run_date=date(2026, 6, 1), subject="Edition X", n_items=2)
    resp = await archive_routes.archive_issue(str(issue.id), session)
    html = _body(resp)
    assert resp.status_code == 200
    assert "Edition X" in html
    assert "The intro." in html
    assert "Story 0" in html and "Story 1" in html
    assert "Why 0 matters." in html
    # public view: no per-recipient unsubscribe link
    assert "unsubscribe" not in html.lower()


async def test_archive_issue_meta_description_uses_headlines(session):
    """New editions carry no intro (dropped 2026-07-21) — the meta description
    is built from the edition's headlines, not a copy of the subject (which is
    already the title: such pages drew impressions and no clicks); an old
    edition's stored intro still wins."""
    new = await _sent_issue(session, run_date=date(2026, 7, 21), subject="Edition new",
                            intro=None)
    html = _body(await archive_routes.archive_issue(str(new.id), session))
    assert ('<meta name="description" content="AI news for 21 Jul 2026: Story 0; Story 1">'
            in html)

    old = await _sent_issue(session, run_date=date(2026, 6, 2), subject="Edition old")
    html = _body(await archive_routes.archive_issue(str(old.id), session))
    assert '<meta name="description" content="The intro.">' in html

    # No items and no intro: the subject is the last resort, never empty.
    bare = await _sent_issue(session, run_date=date(2026, 7, 22), subject="Edition bare",
                             intro=None, n_items=0)
    html = _body(await archive_routes.archive_issue(str(bare.id), session))
    assert '<meta name="description" content="Edition bare">' in html


def test_issue_description_is_capped_at_a_word():
    issue = Issue(run_date=date(2026, 9, 12), subject="Digest: x", intro=None)
    items = [Item(title=f"Headline number {n} about a frontier lab release") for n in range(8)]
    desc = archive_routes._issue_description(issue, items)
    assert desc.startswith("AI news for 12 Sep 2026: Headline number 0")
    assert "; Headline number 2 about" in desc
    assert desc.endswith("…") and len(desc) <= archive_routes._DESCRIPTION_MAX
    # A single over-long headline is cut at a word, not mid-word.
    long = [Item(title="word " * 60)]
    desc = archive_routes._issue_description(issue, long)
    assert desc.endswith("word…") and len(desc) <= archive_routes._DESCRIPTION_MAX


def test_issue_description_cuts_the_headline_that_does_not_fit():
    """The 5 Sep 2026 edition, live 2026-09-25: its description stopped at the
    first headline ("…message board; …", 72 of 160 characters), so the
    GPT-6 Astra story its search queries named never reached the snippet."""
    issue = Issue(run_date=date(2026, 9, 5), subject="Digest: x", intro=None)
    items = [
        Item(title="Discovery of a new OpenAI agent message board"),
        Item(title="UK AISI pre-release testing finds GPT-6 Astra runs simulated "
                   "supply-chain attacks and can reason far more without visible "
                   "chain of thought"),
        Item(title="Steering towards “automated grading” degrades alignment"),
    ]
    desc = archive_routes._issue_description(issue, items)
    assert desc == ("AI news for 5 Sep 2026: Discovery of a new OpenAI agent message "
                    "board; UK AISI pre-release testing finds GPT-6 Astra runs "
                    "simulated supply-chain attacks and…")
    assert len(desc) <= archive_routes._DESCRIPTION_MAX
    # Too little room left for a readable cut: the "; …" tail instead.
    items = [Item(title="a" * 115), Item(title="b " * 40), Item(title="c")]
    desc = archive_routes._issue_description(issue, items)
    assert desc.endswith("a; …") and len(desc) <= archive_routes._DESCRIPTION_MAX
    # A short headline that fits whole (just not with the tail's room) is kept.
    items = [Item(title="a" * 129), Item(title="Short"), Item(title="c")]
    desc = archive_routes._issue_description(issue, items)
    assert desc.endswith("a; Short") and len(desc) == archive_routes._DESCRIPTION_MAX
    # Plenty of room, but the word cut leaves a stub ("; A…"): the tail instead.
    items = [Item(title="a" * 50), Item(title="A " + "x" * 100), Item(title="c")]
    desc = archive_routes._issue_description(issue, items)
    assert desc.endswith("a; …")


def test_cut_at_word_keeps_a_word_that_ends_at_the_limit():
    """PR #708 review: a slice ending right before a space is already a whole
    word — rsplit used to drop it ("abc…" where "abc def…" fits)."""
    assert archive_routes._cut_at_word("abc def ghi", 8) == "abc def…"
    assert archive_routes._cut_at_word("abc def ghi", 7) == "abc…"
    assert archive_routes._cut_at_word("abcdefghi", 5) == "abcd…"


def test_issue_description_cuts_a_long_intro_at_a_word():
    """An old edition's intro is capped at 200 characters at a word, not
    mid-word ("…while Anthr", live 2026-09-25)."""
    intro = "Feedback loops and their fuel: " + "economists build formal models " * 10
    issue = Issue(run_date=date(2026, 7, 1), subject="Digest: x", intro=intro)
    desc = archive_routes._issue_description(issue, [])
    assert len(desc) <= 200 and desc.endswith(" economists…")
    short = Issue(run_date=date(2026, 7, 1), subject="Digest: x", intro="The intro.")
    assert archive_routes._issue_description(short, []) == "The intro."


def test_issue_description_cap_holds_at_every_length():
    """The "; …" tail never pushes a description past the cap — and a last
    headline that fits exactly is kept whole, not traded for the tail."""
    issue = Issue(run_date=date(2026, 9, 12), subject="Digest: x", intro=None)
    lead = len("AI news for 12 Sep 2026: ")
    for first in range(20, 120, 7):
        for second in range(1, 140, 3):
            items = [Item(title="a" * first), Item(title="b" * second), Item(title="c" * 30)]
            desc = archive_routes._issue_description(issue, items)
            assert len(desc) <= archive_routes._DESCRIPTION_MAX, (first, second)
    exact = archive_routes._DESCRIPTION_MAX - lead - len("x; ")
    desc = archive_routes._issue_description(issue, [Item(title="x"), Item(title="y" * exact)])
    assert len(desc) == archive_routes._DESCRIPTION_MAX and desc.endswith("y")


def test_issue_description_skips_url_titled_items():
    """An unreadable page nobody retitled is titled by its URL
    (itemops.is_url_titled) — a bare URL is not a headline to show in a SERP."""
    issue = Issue(run_date=date(2026, 9, 12), subject="Digest: x", intro=None)
    items = [Item(title="https://paywalled.example/story", url="https://paywalled.example/story"),
             Item(title="Real headline", url="https://ok.example/")]
    assert (archive_routes._issue_description(issue, items)
            == "AI news for 12 Sep 2026: Real headline")


async def test_archive_index_title_and_description_say_what_is_there(session):
    """/archive drew impressions and no clicks in search under "Archive" +
    "Browse every past edition…". The snippet now carries the
    edition count, the first date, and the newest edition's headline."""
    await _sent_issue(session, run_date=date(2026, 6, 2), subject="Digest: First one")
    await _sent_issue(session, run_date=date(2026, 9, 28),
                      subject="Digest: US–China AI incident channel, labs probe incidents")
    html = _body(await archive_routes.archive(session))
    assert ("<title>AI News Archive: Every Daily Edition, Searchable · Integuide AI News</title>"
            in html)
    assert ('<meta name="description" content="All 2 Integuide AI News daily editions since '
            '2 Jun 2026, searchable. Latest, 28 Sep 2026: US–China AI incident channel, '
            'labs probe incidents">' in html)


def test_archive_description_cuts_the_headline_and_holds_the_cap():
    first = Issue(run_date=date(2026, 6, 2), subject="Digest: x")
    for length in range(1, 200, 3):
        newest = Issue(run_date=date(2026, 9, 28), subject="Digest: " + "word " * length)
        desc = archive_routes._archive_description([newest, first])
        assert len(desc) <= archive_routes._DESCRIPTION_MAX, length
        assert desc.endswith(("word", "word…")), length
    # One edition, no subject: the count and date alone, singular.
    lone = Issue(run_date=date(2026, 6, 2), subject=None)
    assert (archive_routes._archive_description([lone])
            == "All 1 Integuide AI News daily edition since 2 Jun 2026, searchable.")
    # A headline whose word cut would be a stub is left out, not shown as "A…".
    stub = Issue(run_date=date(2026, 9, 28), subject="Digest: A " + "x" * 120)
    assert archive_routes._archive_description([stub, first]).endswith("searchable.")
    assert archive_routes._archive_description([]).startswith("Every edition")


async def test_archive_description_counts_from_the_archive_floor(session, monkeypatch):
    """The count and the "since" date are the visible editions', so a hidden
    pre-floor edition is neither counted nor named as the first."""
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 6, 14), raising=False)
    await _sent_issue(session, run_date=date(2026, 6, 13), subject="Digest: Old edition")
    await _sent_issue(session, run_date=date(2026, 6, 14), subject="Digest: New edition")
    html = _body(await archive_routes.archive(session))
    assert ('<meta name="description" content="All 1 Integuide AI News daily edition since '
            '14 Jun 2026, searchable. Latest, 14 Jun 2026: New edition">' in html)


async def test_archive_issue_title_leads_with_the_stories(session):
    """The email's "Digest: " house prefix is dropped from the page title so
    the stories survive SERP truncation; the date says which day it covers."""
    issue = await _sent_issue(session, run_date=date(2026, 9, 12),
                              subject="Digest: GPT-6 Astra released, Nvidia deal", intro=None)
    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert ("<title>GPT-6 Astra released, Nvidia deal — 12 Sep 2026 · Integuide AI News</title>"
            in html)
    unnamed = Issue(run_date=date(2026, 9, 13), subject=None)
    assert archive_routes._issue_title(unnamed) == "AI news, 13 Sep 2026 · Integuide AI News"
    # Any spelling provider._ensure_digest_prefix accepts is stripped too.
    for subject in ("Digest:Foo bar", "DIGEST: Foo bar", "digest :  Foo bar"):
        titled = Issue(run_date=date(2026, 9, 13), subject=subject)
        assert archive_routes._issue_title(titled) == "Foo bar — 13 Sep 2026 · Integuide AI News"


async def test_archive_pages_carry_canonical(session, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    issue = await _sent_issue(session, run_date=date(2026, 9, 12))
    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert f'<link rel="canonical" href="https://news.example/archive/{issue.id}">' in html
    assert f'<meta property="og:url" content="https://news.example/archive/{issue.id}">' in html
    html = _body(await archive_routes.archive(session))
    assert '<link rel="canonical" href="https://news.example/archive">' in html
    # Not on non-indexable shells (search results, 404s).
    assert "canonical" not in templates.page_shell("T", "<p>x</p>")


async def test_sitemap_lists_visible_editions_only(session, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 6, 14), raising=False)
    early = await _sent_issue(session, run_date=date(2026, 6, 13))
    recent = await _sent_issue(session, run_date=date(2026, 6, 14))
    draft = Issue(run_date=date(2026, 6, 15), status=IssueStatus.ASSEMBLED, subject="Draft")
    session.add(draft)
    await session.flush()

    resp = await archive_routes.sitemap(session)
    assert resp.media_type == "application/xml"
    xml = _body(resp)
    import xml.etree.ElementTree as ET

    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = [e.text for e in ET.fromstring(xml).findall("s:url/s:loc", ns)]
    assert locs[:4] == ["https://news.example/", "https://news.example/archive",
                        "https://news.example/sources", "https://news.example/connect"]
    assert f"https://news.example/archive/{recent.id}" in locs
    assert f"https://news.example/archive/{early.id}" not in locs
    assert f"https://news.example/archive/{draft.id}" not in locs
    # lastmod is the full UTC send instant (a bare UTC date is a day early for
    # any send before 10:00 Sydney); / and /archive carry the newest edition's.
    stamp = "<lastmod>2026-06-14T13:00:00+00:00</lastmod>"
    assert f"<loc>https://news.example/archive/{recent.id}</loc>{stamp}" in xml
    assert f"<loc>https://news.example/</loc>{stamp}" in xml
    assert f"<loc>https://news.example/archive</loc>{stamp}" in xml
    # /connect has no edition behind it: its lastmod is the day its own text
    # last changed. /sources carries none.
    assert (f"<loc>https://news.example/connect</loc>"
            f"<lastmod>{templates.CONNECT_UPDATED}</lastmod>") in xml
    assert "<loc>https://news.example/sources</loc></url>" in xml


async def test_sitemap_lastmod_is_utc_for_a_naive_sent_at(session):
    """SQLite hands sent_at back naive; it is still a UTC instant."""
    issue = await _sent_issue(session, run_date=date(2026, 10, 5))
    issue.sent_at = datetime(2026, 10, 4, 23, 0)  # 10:00 AEDT on the 5th
    await session.flush()
    xml = _body(await archive_routes.sitemap(session))
    assert f"/archive/{issue.id}</loc><lastmod>2026-10-04T23:00:00+00:00</lastmod>" in xml


async def test_sitemap_with_an_empty_archive(session):
    import xml.etree.ElementTree as ET

    xml = _body(await archive_routes.sitemap(session))
    urls = ET.fromstring(xml).findall("{http://www.sitemaps.org/schemas/sitemap/0.9}url")
    # home, archive, sources, connect: with no edition, only /connect is dated
    assert len(urls) == 4 and xml.count("<lastmod>") == 1
    assert f"/connect</loc><lastmod>{templates.CONNECT_UPDATED}</lastmod>" in xml


# --- Atom feed --------------------------------------------------------------

_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def _feed_req(**headers):
    from starlette.requests import Request

    return Request({"type": "http", "method": "GET", "path": "/feed.xml", "query_string": b"",
                    "headers": [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()]})


def _feed_entries(resp):
    import xml.etree.ElementTree as ET

    root = ET.fromstring(_body(resp))  # well-formed, or this raises
    return root, root.findall("a:entry", _ATOM)


async def test_feed_carries_visible_editions_in_full(session, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 6, 14), raising=False)
    await _sent_issue(session, run_date=date(2026, 6, 13), subject="Digest: Hidden edition")
    older = await _sent_issue(session, run_date=date(2026, 6, 14), subject="Digest: Older news")
    newer = await _sent_issue(session, run_date=date(2026, 6, 15), subject="Digest: Newer news")
    session.add(Issue(run_date=date(2026, 6, 16), status=IssueStatus.ASSEMBLED, subject="Draft"))
    await session.flush()

    resp = await archive_routes.feed(_feed_req(), session)
    root, entries = _feed_entries(resp)
    assert resp.headers["cache-control"] == "public, max-age=300"
    assert root.find("a:link[@rel='self']", _ATOM).get("href") == "https://news.example/feed.xml"
    assert root.find("a:updated", _ATOM).text == "2026-06-15T13:00:00+00:00"

    # Newest first; the pre-floor edition and the draft are absent.
    assert [e.find("a:id", _ATOM).text for e in entries] == [
        f"urn:uuid:{newer.id}", f"urn:uuid:{older.id}",
    ]
    entry = entries[0]
    assert entry.find("a:title", _ATOM).text == "Newer news"  # house prefix dropped
    assert entry.find("a:link", _ATOM).get("href") == f"https://news.example/archive/{newer.id}"
    assert entry.find("a:published", _ATOM).text == "2026-06-15T13:00:00+00:00"
    assert entry.find("a:summary", _ATOM).text.startswith("The intro.")
    # The whole edition, from the one web renderer, plus the AI caveat.
    content = entry.find("a:content", _ATOM)
    assert content.get("type") == "html"
    items = await archive_routes._ordered_items(session, newer)
    assert content.text.startswith(templates.render_issue_body(newer, items))
    assert "Story 0" in content.text and "Why 1 matters." in content.text
    assert "Integuide AI News is assembled and edited by AI." in content.text


async def test_feed_resolves_our_own_links_against_the_site(session, monkeypatch):
    """A check-in heading links /archive/<id>; a feed reader has no page to
    resolve that from, so the feed makes it absolute. Third-party links are
    untouched."""
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example", raising=False)
    target = await _sent_issue(session, run_date=date(2026, 6, 1), subject="Then")
    issue = await _sent_issue(session, run_date=date(2026, 7, 1), subject="Now")
    issue.checkins = [{
        "kind": "30_days", "label": "30 Days On", "target_issue_id": str(target.id),
        "items": [{"title": "Old story", "url": "https://o.example/story", "update": "Held up."}],
    }]
    await session.flush()

    _, entries = _feed_entries(await archive_routes.feed(_feed_req(), session))
    content = entries[0].find("a:content", _ATOM).text
    assert f'href="https://news.example/archive/{target.id}"' in content
    assert 'href="https://o.example/story"' in content
    assert 'href="/' not in content


async def test_feed_survives_control_characters_in_third_party_text(session):
    """XML 1.0 forbids most C0 controls; one in a scraped title must not make
    the whole feed unparseable."""
    issue = await _sent_issue(session, run_date=date(2026, 6, 1), subject="Digest: A\x0bB")
    items = await archive_routes._ordered_items(session, issue)
    items[0].title = "Vertical\x0btab & <angle> \"quotes\""
    await session.flush()

    _, entries = _feed_entries(await archive_routes.feed(_feed_req(), session))
    assert entries[0].find("a:title", _ATOM).text == "AB"
    assert "Verticaltab &amp; &lt;angle&gt;" in entries[0].find("a:content", _ATOM).text


async def test_feed_is_capped_and_well_formed_when_empty(session, monkeypatch):
    root, entries = _feed_entries(await archive_routes.feed(_feed_req(), session))
    assert entries == [] and root.find("a:updated", _ATOM).text

    monkeypatch.setattr(archive_routes, "_FEED_ENTRIES", 2)
    for d in (1, 2, 3):
        await _sent_issue(session, run_date=date(2026, 6, d), subject=f"Day {d}", n_items=1)
    _, entries = _feed_entries(await archive_routes.feed(_feed_req(), session))
    assert [e.find("a:title", _ATOM).text for e in entries] == ["Day 3", "Day 2"]


async def test_archive_issue_shows_recommended_badge(session):
    """A recommended item gets the 'Recommended' badge on the archive page;
    others don't (archive titles are already 600, so a badge is the signal)."""
    from sqlalchemy import select

    issue = await _sent_issue(session, run_date=date(2026, 6, 2), subject="Edition R", n_items=2)
    items = (
        await session.execute(
            select(Item).where(Item.issue_id == issue.id).order_by(Item.position)
        )
    ).scalars().all()
    items[1].recommended = True
    await session.flush()

    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert html.count('class="rec-tag">Recommended</span>') == 1


async def test_archive_issue_no_badge_without_recommended(session):
    issue = await _sent_issue(session, run_date=date(2026, 6, 3), subject="Edition P")
    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert "rec-tag" not in html


async def test_archive_issue_prev_next_nav(session):
    older = await _sent_issue(session, run_date=date(2026, 5, 30), subject="Older one")
    mid = await _sent_issue(session, run_date=date(2026, 5, 31), subject="Middle one")
    newer = await _sent_issue(session, run_date=date(2026, 6, 1), subject="Newer one")

    html = _body(await archive_routes.archive_issue(str(mid.id), session))
    # links to both neighbours
    assert f"/archive/{older.id}" in html
    assert f"/archive/{newer.id}" in html
    assert "Newer" in html and "Older" in html


async def test_archive_issue_edges_have_one_neighbour(session):
    older = await _sent_issue(session, run_date=date(2026, 5, 31), subject="Older")
    newest = await _sent_issue(session, run_date=date(2026, 6, 1), subject="Newest")

    newest_html = _body(await archive_routes.archive_issue(str(newest.id), session))
    assert f"/archive/{older.id}" in newest_html  # has an older neighbour
    # no newer neighbour → the disabled placeholder, not a link to itself
    # (its own absolute URL does appear, in <link rel="canonical"> / og:url)
    assert f'href="/archive/{newest.id}"' not in newest_html

    older_html = _body(await archive_routes.archive_issue(str(older.id), session))
    assert f"/archive/{newest.id}" in older_html
    assert f'href="/archive/{older.id}"' not in older_html


async def test_archive_issue_links_the_editions_around_it(session):
    # A run of uncrawled editions was reachable from the indexed ones only via
    # /archive; each edition now links _NEARBY_EDITIONS a side, nearest first.
    side = archive_routes._NEARBY_EDITIONS
    issues = [
        await _sent_issue(session, run_date=date(2026, 9, 1) + timedelta(days=n),
                          subject=f"Edition {n}")
        for n in range(2 * side + 3)
    ]
    mid = issues[side + 1]
    html = _body(await archive_routes.archive_issue(str(mid.id), session))
    nearby = html.split('<nav class="nearby"', 1)[1].split("</nav>", 1)[0]

    linked = re.findall(r'href="/archive/([0-9a-f-]+)"', nearby)
    expected = [str(i.id) for i in reversed(issues[1:2 * side + 2]) if i is not mid]
    assert linked == expected  # newest first, _NEARBY_EDITIONS a side, none further out
    # this edition is listed in place, unlinked
    assert f'<li class="current"><span class="issue-link">Edition {side + 1}</span>' in nearby
    assert f'href="/archive/{mid.id}"' not in html


async def test_archive_issue_lone_edition_has_no_nearby_list(session):
    only = await _sent_issue(session, run_date=date(2026, 9, 1), subject="Only one")
    html = _body(await archive_routes.archive_issue(str(only.id), session))
    assert 'class="nearby"' not in html


async def test_archive_issue_nearby_skips_hidden_editions(session, monkeypatch):
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 9, 2), raising=False)
    early = await _sent_issue(session, run_date=date(2026, 9, 1), subject="Pre-floor")
    shown = await _sent_issue(session, run_date=date(2026, 9, 2), subject="Shown")
    draft = Issue(run_date=date(2026, 9, 3), status=IssueStatus.ASSEMBLED, subject="Draft")
    session.add(draft)
    await session.flush()
    mid = await _sent_issue(session, run_date=date(2026, 9, 4), subject="Middle")
    html = _body(await archive_routes.archive_issue(str(mid.id), session))
    assert f'href="/archive/{shown.id}"' in html
    assert str(draft.id) not in html
    assert str(early.id) not in html and "Pre-floor" not in html


async def test_archive_issue_nearby_at_the_newest_edition(session):
    # Nothing newer: the list is this edition first, then the older side only.
    older = await _sent_issue(session, run_date=date(2026, 9, 1), subject="Older")
    newest = await _sent_issue(session, run_date=date(2026, 9, 2), subject="Newest")
    html = _body(await archive_routes.archive_issue(str(newest.id), session))
    nearby = html.split('<nav class="nearby"', 1)[1].split("</nav>", 1)[0]
    assert re.findall(r'href="/archive/([0-9a-f-]+)"', nearby) == [str(older.id)]
    assert nearby.index("Newest") < nearby.index("Older")


async def test_archive_issue_neutralises_non_http_url(session):
    # Defence in depth: a non-http(s) item URL must not render as a live href.
    issue = Issue(run_date=date(2026, 6, 1), status=IssueStatus.SENT, subject="X", item_count=1)
    session.add(issue)
    await session.flush()
    session.add(Item(
        url="javascript:alert(1)", title="evil link", categories={},
        status=ItemStatus.INCLUDED, issue_id=issue.id, position=0,
    ))
    await session.flush()
    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert "javascript:alert(1)" not in html
    assert 'href="#"' in html
    assert "evil link" in html  # the title still renders, just not as a live link


async def test_archive_issue_unknown_id_404(session):
    import uuid
    resp = await archive_routes.archive_issue(str(uuid.uuid4()), session)
    assert resp.status_code == 404
    assert "not found" in _body(resp).lower()


async def test_archive_issue_invalid_uuid_404(session):
    resp = await archive_routes.archive_issue("not-a-uuid", session)
    assert resp.status_code == 404


async def test_archive_issue_unsent_404(session):
    draft = Issue(run_date=date(2026, 6, 1), status=IssueStatus.ASSEMBLED, subject="Draft")
    session.add(draft)
    await session.flush()
    resp = await archive_routes.archive_issue(str(draft.id), session)
    assert resp.status_code == 404


async def test_neighbour_same_run_date_is_stable_and_self_excluding(session):
    # Two issues sharing a run_date still get a stable total order (by id), each
    # is the other's sole same-day neighbour, and neither links to itself.
    a = await _sent_issue(session, run_date=date(2026, 6, 1), subject="First today")
    b = await _sent_issue(session, run_date=date(2026, 6, 1), subject="Second today")

    async def neighbours(issue):
        return {
            n.id
            for n in (
                await archive_routes._neighbour(session, issue, newer=True),
                await archive_routes._neighbour(session, issue, newer=False),
            )
            if n is not None
        }

    a_nb = await neighbours(a)
    b_nb = await neighbours(b)
    assert b.id in a_nb and a.id in b_nb
    assert a.id not in a_nb and b.id not in b_nb


# --- templates (pure) -------------------------------------------------------


def test_the_pager_is_one_linked_word_a_side():
    # The maintainer, 2026-11-24: "just the word 'Newer' and 'Older'": no
    # title, no date (the "Around this edition" list carries those).
    issue = Issue(run_date=date(2026, 6, 1), status=IssueStatus.SENT, subject="Digest: A & B")
    issue.id = uuid.uuid4()
    out = templates._pager_side(issue, direction="Older \u2192")
    assert out == f'<a href="/archive/{issue.id}"><span class="dir">Older \u2192</span></a>'
    assert templates._pager_side(None, direction="\u2190 Newer") == (
        '<span class="disabled"><span class="dir">\u2190 Newer</span></span>')


def test_template_escapes_subject():
    issue = Issue(run_date=date(2026, 6, 1), status=IssueStatus.SENT,
                  subject='Bad <script>alert(1)</script>', intro=None)
    html = templates.render_archive_index([issue])
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_template_empty_state_keeps_no_issues_text():
    html = templates.render_archive_index([])
    assert "No issues" in html


def test_page_shell_links_stylesheet_and_nav():
    html = templates.page_shell("T", "<p>x</p>", active="archive")
    assert '/static/app.css' in html
    assert 'href="/archive"' in html and 'href="/"' in html


def test_both_shells_credit_the_maintainer():
    """index.html keeps its own copy of the footer, so pin the credit on both."""
    from pathlib import Path

    from server import STATIC_DIR

    shell = templates.page_shell("T", "<p>x</p>")
    index_html = Path(STATIC_DIR, "index.html").read_text()
    for name, doc in (("page_shell", shell), ("index.html", index_html)):
        footer = doc[doc.index("<footer"):doc.index("</footer>")]
        assert 'Built and maintained by <a href="https://hunterjay.com"' in footer, name


def test_web_pages_use_selfhosted_fonts_not_google():
    """Lock in the self-hosting: no render path may re-introduce a Google Fonts
    <link>, so no visitor IP leaks to fonts.gstatic.com (see PR #333)."""
    from pathlib import Path

    from server import STATIC_DIR

    shell = templates.page_shell("T", "<p>x</p>")
    index_html = Path(STATIC_DIR, "index.html").read_text()
    admin_html = Path(STATIC_DIR, "admin.html").read_text()

    for name, doc in (("page_shell", shell), ("index.html", index_html), ("admin.html", admin_html)):
        assert "/static/fonts.css" in doc, f"{name} should link the self-hosted fonts.css"
        assert "fonts.googleapis.com" not in doc, f"{name} re-introduced a Google Fonts link"
        assert "fonts.gstatic.com" not in doc, f"{name} re-introduced a Google Fonts link"


def test_social_card_tags_on_both_shells():
    """Every public page must unfurl when shared: X renders no card at all
    without twitter:card, and og:title/og:description pin what other platforms
    fall back to. index.html's og: pair must stay in sync with its <title> and
    meta description (the drift this test exists to catch)."""
    import re
    from pathlib import Path

    from server import STATIC_DIR

    shell = templates.page_shell("My Title · Integuide AI News", "<p>x</p>", description="A desc.")
    assert '<meta property="og:title" content="My Title · Integuide AI News">' in shell
    assert '<meta property="og:description" content="A desc.">' in shell
    assert '<meta name="twitter:card" content="summary">' in shell

    # No description → no empty og:description/description tags.
    bare = templates.page_shell("T", "<p>x</p>")
    assert '<meta name="twitter:card" content="summary">' in bare
    assert "og:description" not in bare and 'name="description"' not in bare

    index_html = Path(STATIC_DIR, "index.html").read_text()
    title = re.search(r"<title>([^<]*)</title>", index_html).group(1)
    desc = re.search(r'<meta name="description" content="([^"]*)"', index_html).group(1)
    assert f'<meta property="og:title" content="{title}">' in index_html
    assert f'<meta property="og:description" content="{desc}">' in index_html
    assert '<meta name="twitter:card" content="summary">' in index_html


# --- HTTP wiring via the app (empty DB) -------------------------------------


def test_api_trends_is_gone(client):
    """The trends endpoint and the two archive cards it fed were removed on
    2026-11-15 (charts declined); an old client gets the API's JSON 404."""
    r = client.get("/api/trends")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")


def test_archive_endpoints_wired_empty(client):
    assert client.get("/archive").status_code == 200
    assert "No issues" in client.get("/archive").text
    assert client.get("/api/archive").json()["issues"] == []


def test_json_endpoints_are_cacheable(client):
    # Public, daily-changing reads carry a short cache header.
    for path in ("/api/archive", "/api/latest"):
        assert "max-age" in client.get(path).headers.get("cache-control", "")


async def test_api_latest_returns_verbatim_digest(session):
    """/api/latest renders the newest sent edition exactly as it was emailed."""
    from fastapi import Response

    from server.schemas import LatestIssue, LatestIssueResponse

    await _sent_issue(session, run_date=date(2026, 5, 30), subject="Older edition")
    newest = await _sent_issue(
        session, run_date=date(2026, 6, 1), subject="Today's headline", n_items=3
    )

    result = await archive_routes.api_latest(Response(), session)
    assert isinstance(result, LatestIssueResponse)
    assert isinstance(result.issue, LatestIssue)

    issue = result.issue
    assert issue.id == str(newest.id)           # newest, not the older one
    assert issue.run_date == "2026-06-01"
    assert issue.subject == "Today's headline"
    assert issue.sent_at is not None

    # The body is the verbatim email: subject, the TOP STORY/OTHER NEWS structure,
    # item titles + blurbs + URLs, and the AI-generated caveat...
    text = issue.text
    assert "Today's headline" in text
    assert "TOP STORY" in text and "OTHER NEWS" in text
    assert "Story 0" in text and "Story 2" in text
    assert "Why 0 matters." in text
    assert f"https://e/{newest.id}/0" in text
    from ai_news.digest import AI_CAVEAT

    assert AI_CAVEAT in text
    # ...but never the per-subscriber unsubscribe line (delivery plumbing).
    assert "unsubscribe" not in text.lower()


async def test_api_latest_html_is_the_archive_renderer_verbatim(session):
    """The home page's "Today's Issue" and the archive's issue page render an
    edition from ONE renderer, so a story can't drift between the two surfaces.

    ``/api/latest`` carries the edition body as HTML, and that exact string is
    what the archive page embeds in its card.
    """
    issue = await _sent_issue(session, run_date=date(2026, 6, 6), subject="Shared render")
    issue.vibes = "The closing column."
    issue.quick_takes = [{"title": "t", "url": "https://x.example/status/9",
                          "quote": "A sharp one-liner.", "source_name": "X",
                          "author": "@someone"}]
    issue.lighter_side = {"title": "A delight", "url": "https://v.example/x",
                          "source_name": "AI Village", "blurb": "smile"}
    await session.flush()

    payload = await archive_routes.api_latest(Response(), session)
    body_html = payload.issue.html

    # Everything a reader sees on the archive page is in there...
    assert "Story 0" in body_html and "Why 0 matters." in body_html
    assert "A sharp one-liner." in body_html and "The closing column." in body_html
    assert "A delight" in body_html
    # ...and the archive page embeds this very string (one renderer, not two).
    assert body_html in _body(await archive_routes.archive_issue(str(issue.id), session))


async def test_edition_links_open_third_party_in_a_new_tab(session):
    """Every third-party link in an edition opens in a new tab (on BOTH surfaces
    — it's one renderer): a reader clicking a story off the landing page keeps
    the page, signup form included. Internal /archive links stay in-tab, and a
    scheme-neutralised href must not open a blank tab either."""
    issue = await _sent_issue(session, run_date=date(2026, 6, 8), subject="Tabs")
    issue.quick_takes = [{"title": "t", "url": "https://x.example/status/3",
                          "quote": "A take.", "source_name": "X", "author": "@a"}]
    issue.lighter_side = {"title": "Fun", "url": "https://v.example/fun",
                          "source_name": "AI Village"}
    issue.checkins = [{
        "kind": "30_days", "label": "30 Days On", "target_issue_id": str(issue.id),
        "items": [{"title": "Old story", "url": "https://o.example/story",
                   "update": "It held up.",
                   "links": [{"title": "Follow-up", "url": "https://f.example/more"}]}],
    }]
    await session.flush()

    html = (await archive_routes.api_latest(Response(), session)).issue.html
    for url in ("https://e/", "https://x.example/status/3", "https://v.example/fun",
                "https://o.example/story", "https://f.example/more"):
        anchor = html[html.index(f'href="{url}'):]
        assert anchor[:anchor.index(">")].endswith(
            'target="_blank" rel="noopener noreferrer"'
        ), f"{url} should open in a new tab"
    # The check-in heading links our OWN archive — navigation within the
    # publication, so it stays in the reader's tab.
    head = html[html.index(f'href="/archive/{issue.id}"'):]
    assert "_blank" not in head[:head.index(">")]


async def test_every_outbound_link_on_every_page_opens_a_new_tab(session):
    """Site-wide, not just editions: any link that LEAVES the site opens in a
    new tab, and any link within the publication does not.

    Renders every server-rendered page — the archive, /sources, the 404 page,
    the unsubscribe/confirm pages in both their broken-link and confirm forms,
    the static landing page — and classifies each anchor by its href, so a
    page added later can't quietly opt out.
    """
    import re
    from pathlib import Path

    from ai_news.models import Subscriber, SubscriberStatus
    from server import STATIC_DIR, routes

    issue = await _sent_issue(session, run_date=date(2026, 6, 9), subject="Outbound")
    issue.lighter_side = {"title": "Fun", "url": "https://v.example/fun",
                          "source_name": "AI Village"}
    sub = Subscriber(
        email="tabs@example.net", email_normalized="tabs@example.net",
        status=SubscriberStatus.UNSUBSCRIBED, confirm_token="confirm-me",
    )
    session.add(sub)
    await session.flush()

    pages = {
        "/sources": templates.render_sources_page(
            [("Cat", [("A source", "https://s.example")])],
            [("@someone", "https://x.com/someone")],
        ),
        "/archive": _body(await archive_routes.archive(session)),
        "/archive/{id}": _body(await archive_routes.archive_issue(str(issue.id), session)),
        "/archive/{unknown}": _body(archive_routes._not_found()),
        "/unsubscribe (broken link)": _body(
            await routes.unsubscribe_get(token="", session=session)
        ),
        "/unsubscribe (confirm)": _body(
            await routes.unsubscribe_get(token=sub.unsubscribe_token, session=session)
        ),
        "/confirm (broken link)": _body(await routes.confirm_get(token="", session=session)),
        "/confirm (confirm)": _body(
            await routes.confirm_get(token="confirm-me", session=session)
        ),
        "/": Path(STATIC_DIR, "index.html").read_text(),
    }
    for page, html in pages.items():
        for tag in re.findall(r"<a\s[^>]*>", html):
            href = re.search(r'href="([^"]*)"', tag).group(1)
            outbound = href.startswith(("http://", "https://"))
            assert ("_blank" in tag) is outbound, (
                f"{page}: {href} is {'outbound' if outbound else 'internal'} "
                f"but {'does not open' if outbound else 'opens'} in a new tab"
            )
            if outbound:
                assert 'rel="noopener noreferrer"' in tag, f"{page}: {href} needs rel"


def test_neutralised_url_does_not_open_a_blank_tab():
    """``_safe_url`` collapses a bad scheme to a dead ``#`` — that inert link
    must not also carry target=_blank, or clicking it opens an empty tab."""
    assert templates._ext("#") == ""
    assert templates._ext("") == ""
    assert "_blank" in templates._ext("https://example.test/x")


def test_safe_url_neutralises_every_non_http_scheme():
    """``_safe_url`` is the one gate a stored URL passes before an href on both
    web surfaces (escaping stops a quote-breakout, not a scheme). Every
    non-http(s) shape — script/data schemes in any case, protocol-relative,
    whitespace-padded, relative, empty — collapses to the dead ``#``."""
    for bad in (
        "javascript:alert(1)", "JavaScript:alert(1)", " javascript:alert(1)",
        "data:text/html,<script>", "vbscript:x", "file:///etc/passwd",
        "//evil.example/x", "https:evil.example", "ftp://x", "/relative", "", None, "#",
    ):
        assert templates._safe_url(bad) == "#", bad
    assert templates._safe_url("https://ok.example/p?q=1&r=2") == "https://ok.example/p?q=1&r=2"
    assert templates._safe_url("HTTP://ok.example") == "HTTP://ok.example"
    assert templates._safe_url("  https://ok.example  ") == "https://ok.example"


async def test_api_latest_html_carries_no_page_chrome(session):
    """The shared body is content only — the archive's own chrome (heading,
    caveat, prev/next pager, back link) belongs to that page, not to the landing
    page that injects this."""
    await _sent_issue(session, run_date=date(2026, 6, 7), subject="No chrome")
    await _sent_issue(session, run_date=date(2026, 6, 6), subject="An older one")

    body_html = (await archive_routes.api_latest(Response(), session)).issue.html
    assert "No chrome" not in body_html          # the subject heading
    assert "pager" not in body_html and "An older one" not in body_html
    assert "caveat" not in body_html and "All past issues" not in body_html


def test_edition_surfaces_share_the_issue_stylesheet():
    """Both surfaces that render an edition must link ``issue.css`` — the markup
    ``render_issue_body`` emits is styled there and nowhere else."""
    from pathlib import Path

    from server import STATIC_DIR

    index_html = Path(STATIC_DIR, "index.html").read_text()
    shell = templates.page_shell("T", "<p>x</p>")
    assert "/static/issue.css" in shell
    assert "/static/issue.css" in index_html
    assert "ol.items" in Path(STATIC_DIR, "issue.css").read_text()
    # ...and the shell links it BEFORE app.css. Those rules were carved out of
    # app.css from the positions they held there, so this order is what keeps
    # their cascade: linked after, `.card h2` starts winning ties it used to
    # lose (`.src-add h2` on /sources) and margins shift silently.
    assert shell.index("/static/issue.css") < shell.index("/static/app.css")
    # ...and the landing page carries no renderer of its own over the plain-text
    # body — one renderer is the whole point, and a second would drift.
    assert "renderDigest" not in index_html and "linkifyBare" not in index_html


def test_moved_selectors_stay_out_of_app_css():
    """app.css must not re-declare a selector that lives in issue.css.

    app.css loads SECOND, so a rule added back there silently overrides the
    shared one and re-breaks the cascade the link order exists to protect —
    and app.css is exactly where you'd instinctively add a page rule.
    """
    import pathlib
    import re
    from pathlib import Path

    from server import STATIC_DIR

    # Comments only — app.css keeps pointer notes naming the selectors that moved.
    app_css = re.sub(r"/\*.*?\*/", "", Path(STATIC_DIR, "app.css").read_text(), flags=re.S)
    for selector in (".card {", ".card h2", ".empty {", ".caveat {", "ol.items",
                     ".section-h", ".checkin ", ".vibes ", ".lighter ", ".qtakes ", ".dateline "):
        assert selector not in app_css, (
            f"{selector!r} belongs to issue.css — app.css loads after it, so a "
            "copy here would override the shared rule"
        )
    # index.html's inline <style> loads after issue.css too (and is minified, so
    # match the selector with any spacing and not as a suffix of `.today-card`).
    index_html = pathlib.Path(STATIC_DIR, "index.html").read_text()
    inline = re.sub(r"/\*.*?\*/", "", index_html.split("<style>", 1)[1].split("</style>", 1)[0], flags=re.S)
    for selector in (".card {", ".card h2", ".empty {", ".caveat {", "ol.items",
                     ".section-h", ".checkin ", ".vibes ", ".lighter ", ".qtakes ", ".dateline "):
        pattern = r"(?<![\w-])" + re.escape(selector.rstrip(" {")) + r"[\s{]"
        assert not re.search(pattern, inline), (
            f"{selector!r} belongs to issue.css — index.html's inline style loads "
            "after it, so a copy here would override the shared rule"
        )


def _root_tokens(css: str) -> dict[str, str]:
    """The custom properties declared in a stylesheet's ``:root`` block,
    whitespace-normalised (the two blocks format font stacks differently)."""
    import re

    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    root = re.search(r":root\s*\{(.*?)\}", css, flags=re.S)
    assert root, "no :root block found"
    return {
        name: re.sub(r"\s+", "", value)
        for name, value in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", root.group(1))
    }


def test_design_tokens_stay_in_lockstep():
    """app.css and index.html must declare the identical ``:root`` token set.

    issue.css styles the edition markup on BOTH pages and resolves its
    ``var(--…)`` references against whichever host page loaded it — a token
    added to app.css but not index.html renders every edition on the landing
    page unstyled with no error anywhere. Same values, too: they are one
    palette by design, and a one-sided tweak is a drift, not a variant.
    (admin.html has its own deliberately-divergent block and never links
    issue.css, so it is exempt.)
    """
    from pathlib import Path

    from server import STATIC_DIR

    app = _root_tokens(Path(STATIC_DIR, "app.css").read_text())
    index = _root_tokens(Path(STATIC_DIR, "index.html").read_text())
    assert app == index


def test_home_page_shows_the_ai_caveat_like_the_archive():
    """The landing page renders a full edition, so it must carry the same
    AI-generated disclosure the archive does.

    The old plain-text <pre> got this for free (``render_issue_text`` appends
    ``AI_CAVEAT`` to the body); the HTML body is content-only, so index.html
    places it — and hardcoded copy drifts, hence this check.
    """
    from pathlib import Path

    from ai_news.digest import AI_CAVEAT
    from server import STATIC_DIR

    index_html = Path(STATIC_DIR, "index.html").read_text()
    # Collapse the HTML's line wrapping before comparing to the one-line constant.
    assert AI_CAVEAT in " ".join(index_html.split())


async def test_api_latest_empty_when_nothing_sent(session):
    from fastapi import Response

    draft = Issue(run_date=date(2026, 6, 2), status=IssueStatus.ASSEMBLED, subject="Draft")
    session.add(draft)
    await session.flush()

    result = await archive_routes.api_latest(Response(), session)
    assert result.issue is None  # unsent drafts don't count


def test_api_latest_endpoint_wired_empty(client):
    r = client.get("/api/latest")
    assert r.status_code == 200
    assert r.json() == {"issue": None}


async def test_api_archive_matches_archive_response_shape(session):
    """/api/archive returns the ArchiveResponse contract (IssueSummary fields)."""
    from fastapi import Response

    from server.schemas import ArchiveResponse, IssueSummary

    issue = await _sent_issue(session, run_date=date(2026, 6, 1), subject="June edition", n_items=3)
    result = await archive_routes.api_archive(Response(), session)

    assert isinstance(result, ArchiveResponse)
    assert len(result.issues) == 1
    summary = result.issues[0]
    assert isinstance(summary, IssueSummary)
    assert summary.id == str(issue.id)
    assert summary.subject == "June edition"
    assert summary.item_count == 3
    assert summary.run_date == "2026-06-01"
    assert summary.sent_at is not None


async def test_archive_issue_renders_vibes_and_lighter_side(session):
    """The per-issue archive page shows Claude's Vibes then the Lighter Side."""
    issue = await _sent_issue(session, run_date=date(2026, 6, 2), subject="Edition Z")
    issue.vibes = "A candid first thought.\n\nA second, hopeful paragraph."
    issue.lighter_side = {
        "title": "Agents threw a party", "url": "https://v.example/village",
        "source_name": "AI Village", "blurb": "Wholesome chaos.",
    }
    await session.flush()

    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert "Claude" in html and "Lighter side" in html
    assert "A candid first thought." in html and "A second, hopeful paragraph." in html
    assert 'href="https://v.example/village"' in html
    assert "Agents threw a party" in html and "Wholesome chaos." in html
    # ordering: vibes column above the lighter note
    assert html.index("Claude") < html.index("Lighter side")


async def test_archive_issue_vibes_poem_keeps_line_breaks(session):
    """A poem column keeps its stanza line breaks on the archive page (<br>)."""
    issue = await _sent_issue(session, run_date=date(2026, 6, 4))
    issue.vibes = "Line one,\nline two.\n\nStanza two."
    await session.flush()
    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert "Line one,<br>line two." in html
    assert "Stanza two." in html


async def test_archive_issue_lighter_side_unsafe_url_neutralised(session):
    """A non-http(s) lighter-side URL is rendered unlinked on the archive page."""
    issue = await _sent_issue(session, run_date=date(2026, 6, 3))
    issue.lighter_side = {"title": "x", "url": "javascript:alert(1)",
                          "source_name": "y", "blurb": "z"}
    await session.flush()
    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert "javascript:alert" not in html


async def test_api_latest_includes_closing_sections(session):
    """/api/latest renders the verbatim digest text, so it carries vibes + the
    Lighter Side too (the home page's 'Today's Issue' shows them for free)."""
    from server.archive_routes import api_latest

    issue = await _sent_issue(session, run_date=date(2026, 6, 4))
    issue.vibes = "Closing thoughts for the day."
    issue.lighter_side = {"title": "A delight", "url": "https://v.example/x",
                          "source_name": "AI Village", "blurb": "smile"}
    await session.flush()

    class _Resp:
        headers: dict = {}

    payload = await api_latest(_Resp(), session)
    text = payload.issue.text
    assert "CLAUDE'S VIBES" in text and "Closing thoughts for the day." in text
    assert "LIGHTER SIDE" in text and "https://v.example/x" in text


async def test_archive_issue_renders_quick_takes(session):
    """The per-issue archive page shows the Quick-Takes quote cards between the
    news and the closers, with the scheme allowlist on every link."""
    issue = await _sent_issue(session, run_date=date(2026, 6, 5), subject="Edition QT")
    issue.vibes = "The closing column."
    issue.quick_takes = [
        {"title": "t", "url": "https://x.example/status/1",
         "quote": "A striking one-liner about evals.", "blurb": "Some framing.",
         "source_name": "@researcher (X)", "author": "@researcher", "affiliation": None},
        {"title": "u", "url": "javascript:alert(1)", "quote": "Unsafe link take.",
         "blurb": None, "source_name": None, "author": None, "affiliation": None},
        {"title": "v", "url": "https://x.example/status/2",
         "quote": "Line one <i>x</i>\nline two\n\npara two",
         "blurb": None, "source_name": None, "author": None, "affiliation": None},
        {"title": "w", "url": "https://x.example/status/3",
         "quote": "Read this -\n> Matt: Literal faxes.\n>Ezra: Really?",
         "blurb": None, "source_name": None, "author": None, "affiliation": None},
    ]
    await session.flush()

    html = _body(await archive_routes.archive_issue(str(issue.id), session))
    assert "Quick takes" in html
    assert "A striking one-liner about evals." in html
    assert 'href="https://x.example/status/1"' in html
    assert "Some framing." in html
    # Unsafe URL never becomes an href; the quote still renders.
    assert "javascript:alert" not in html
    assert "Unsafe link take." in html
    # Ordering: quick takes above the closing column.
    assert html.index("Quick takes") < html.index("Claude")
    # A multi-line quote keeps its breaks (2026-09-21), escaped first; a
    # blank-line run is a tight paragraph, not <br><br> (2026-09-22), inside
    # the card's .quote wrapper (the CSS keys on it).
    assert ('<div class="quote"><p>“Line one &lt;i&gt;x&lt;/i&gt;<br>line two</p>'
            '<p>para two”</p></div>') in html
    assert "<br><br>" not in html
    # The archive wires quote_html's nested class (a run of ">" lines = one
    # nested <p>, chevrons dropped) — the CSS keys on `.quote p.nested`.
    assert '<p class="nested">Matt: Literal faxes.<br>Ezra: Really?”</p>' in html


async def test_feed_summary_is_the_headlines_when_there_is_no_intro(session):
    """Current editions carry no intro; the summary is built from their headlines."""
    await _sent_issue(session, run_date=date(2026, 9, 1), subject="Digest: X", intro=None)
    _, entries = _feed_entries(await archive_routes.feed(_feed_req(), session))
    assert entries[0].find("a:summary", _ATOM).text == "AI news for 1 Sep 2026: Story 0; Story 1"


async def test_feed_answers_an_unchanged_poll_with_304(session):
    """Readers poll every 15-60 minutes with the validators they were given; an
    unchanged feed is a 304 with no body. A new send changes both validators."""
    await _sent_issue(session, run_date=date(2026, 9, 1))
    first = await archive_routes.feed(_feed_req(), session)
    etag, modified = first.headers["etag"], first.headers["last-modified"]
    assert modified == "Tue, 01 Sep 2026 13:00:00 GMT"

    for headers in ({"if_none_match": etag}, {"if_none_match": f'W/{etag}, "other"'},
                    {"if_modified_since": modified}):
        resp = await archive_routes.feed(_feed_req(**headers), session)
        assert (resp.status_code, resp.body) == (304, b""), headers
        assert resp.headers["etag"] == etag
    # If-None-Match wins over If-Modified-Since (RFC 9110): a stale tag is a 200.
    stale = await archive_routes.feed(
        _feed_req(if_none_match='"stale"', if_modified_since=modified), session)
    assert stale.status_code == 200
    # A garbled date is ignored, never a 500.
    assert (await archive_routes.feed(_feed_req(if_modified_since="soon"), session)).status_code == 200

    await _sent_issue(session, run_date=date(2026, 9, 2))
    fresh = await archive_routes.feed(_feed_req(if_none_match=etag), session)
    assert fresh.status_code == 200 and fresh.headers["etag"] != etag
    assert (await archive_routes.feed(_feed_req(if_modified_since=modified), session)).status_code == 200



def test_a_date_address_redirects_to_that_days_edition(client):
    """/archive/YYYY-MM-DD is the guessable, citable address; the UUID page
    stays canonical. A date with no visible edition, or junk, is a 404."""
    import asyncio

    from ai_news import db

    async def seed():
        async with db.session_scope() as s:
            issue = await _sent_issue(s, run_date=date(2026, 10, 7))
            return issue.id

    issue_id = asyncio.run(seed())
    r = client.get("/archive/2026-10-07", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == f"/archive/{issue_id}"
    assert client.get("/archive/2026-10-06", follow_redirects=False).status_code == 404
    assert client.get("/archive/not-a-date", follow_redirects=False).status_code == 404
    # YYYY-MM-DD only (fromisoformat alone would take these too).
    assert client.get("/archive/20261007", follow_redirects=False).status_code == 404
    assert client.get("/archive/2026-W41-3", follow_redirects=False).status_code == 404


def test_an_edition_address_with_the_hrefs_closing_quote_redirects_to_the_edition(client):
    """2026-11-27: meta-externalagent read the "30 Days On" links in the feed's
    escaped HTML with the href's closing quote attached and drew 121 404s in a
    week, each for a real edition. The id before the quote gets a permanent
    redirect; nothing else about a wrong address changes."""
    import asyncio

    from ai_news import db

    async def seed():
        async with db.session_scope() as s:
            issue = await _sent_issue(s, run_date=date(2026, 10, 8))
            return issue.id

    issue_id = asyncio.run(seed())
    for quote in ("%22", "%27", "%22%22"):   # as the log has it: the quote arrives encoded
        r = client.get(f"/archive/{issue_id}{quote}", follow_redirects=False)
        assert r.status_code == 301 and r.headers["location"] == f"/archive/{issue_id}", quote
    assert client.get(f"/archive/{issue_id}%22").status_code == 200   # followed: the edition
    # 2026-12-04: the same quote as the feed's XML spells it, read without
    # unescaping. The log has it bare ("&quot", cut at the semicolon); the
    # whole entity and a mix with a real quote are the same mistake.
    for entity in ("&quot", "&quot;", "%26quot", "%26quot%3B", "&quot;%22", "%22&quot"):
        r = client.get(f"/archive/{issue_id}{entity}", follow_redirects=False)
        assert r.status_code == 301 and r.headers["location"] == f"/archive/{issue_id}", entity
    assert client.get(f"/archive/{issue_id}&quot").status_code == 200
    # Upper case in, the canonical spelling out: the redirect never echoes the request.
    upper = client.get(f"/archive/{str(issue_id).upper()}%22", follow_redirects=False)
    assert upper.headers["location"] == f"/archive/{issue_id}"
    # An unknown id is redirected to its page, which is a 404 as before.
    assert client.get(f"/archive/{uuid.uuid4()}%22").status_code == 404
    # Only a whole id: a date, junk, or a quote anywhere else stays a 404.
    for wrong in ("2026-10-08%22", "not-an-id%22", "%22", f"%22{issue_id}", f"{issue_id}%22x",
                  f"{issue_id}%3E", "&quot", "2026-10-08&quot", f"&quot;{issue_id}",
                  f"{issue_id}&quot;x", f"{issue_id}&quo", f"{issue_id}&amp;", f"{issue_id}&gt;",
                  f"{issue_id}&QUOT;"):
        assert client.get(f"/archive/{wrong}", follow_redirects=False).status_code == 404, wrong
    # Only as an href spells it: the other spellings uuid.UUID reads are not redirected.
    bare = issue_id.hex
    for loose in (f"%7B{issue_id}%7D", f"urn:uuid:{issue_id}", bare, f"+{bare[1:]}",
                  f"{bare[0]}_{bare[2:]}", f"{str(issue_id)[:-1]}-{str(issue_id)[-1]}"):
        r = client.get(f"/archive/{loose}%22", follow_redirects=False)
        assert r.status_code == 404, loose
    # However many quotes: the id is still the id, and a long run of them is not a slow request.
    for run in ("%22" * 2000, "&quot;" * 1000, "'" * 6000):
        r = client.get(f"/archive/{issue_id}{run}", follow_redirects=False)
        assert r.status_code == 301 and r.headers["location"] == f"/archive/{issue_id}", run[:6]
        assert client.get(f"/archive/{issue_id}{run}x", follow_redirects=False).status_code == 404
        assert client.get(f"/archive/{run}x", follow_redirects=False).status_code == 404


def test_the_stray_quote_check_reads_a_long_address_once():
    """Review of #1166: the trim was a regex searched for anywhere in the
    value, so a run of n quotes with one other character after it cost about
    n²/2 steps (16,000 quotes: 2.5 s) on a public address, in the event loop.
    It is matched only against what follows the 36-character id now. These
    values take a few milliseconds this way and took over ten seconds that
    way, so the one-second bound is not a close call on a slow runner."""
    import time

    from server.archive_routes import _id_before_stray_quote

    edition = str(uuid.uuid4())
    n = 20_000
    hostile = ['"' * n + "x", "'" * n + "x", "&quot;" * (n // 6) + "x", "&quot" * (n // 5) + "x",
               edition + '"' * n + "x", edition + "&quot;" * (n // 6) + "x",
               edition + "&quot;" * (n // 6) + "&quo", "&" * n, "&quot;" * (n // 6)]
    started = time.process_time()
    for value in hostile:
        assert _id_before_stray_quote(value) is None, value[:48]
    assert _id_before_stray_quote(edition + '"' * n) == edition
    assert _id_before_stray_quote(edition + "&quot;" * (n // 6)) == edition
    assert time.process_time() - started < 1.0


def test_head_on_the_archive_pages_answers_as_get_does(client):
    """Link checkers and crawlers ask with HEAD first; one sent ~120 a day to
    edition pages and got 405 (weekly report #1111). HEAD now runs the same
    handler: the same status and redirect as GET, and no body."""
    import asyncio

    from ai_news import db

    async def seed():
        async with db.session_scope() as s:
            issue = await _sent_issue(s, run_date=date(2026, 10, 7))
            return issue.id

    issue_id = asyncio.run(seed())
    paths = ["/archive", templates.RELEASES_PATH, "/archive/search?q=story",
             f"/archive/{issue_id}", "/archive/2026-10-07", "/archive/2026-10-06",
             f"/archive/{uuid.uuid4()}", f"/archive/{issue_id}%22"]
    statuses = []
    for path in paths:
        get = client.get(path, follow_redirects=False)
        head = client.head(path, follow_redirects=False)
        assert head.status_code == get.status_code, path
        assert head.headers.get("location") == get.headers.get("location"), path
        assert head.content == b"", path
        statuses.append(head.status_code)
    # The list covers a page, a redirect and a miss, or it proves little.
    assert {200, 302, 404} <= set(statuses), statuses
