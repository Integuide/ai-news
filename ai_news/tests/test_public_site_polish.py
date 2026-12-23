"""The public site as a first-time visitor meets it: landing on an edition from
search or a shared link, a mistyped URL, a guessed feed address.

(The /improve pass of 2026-11-11, "first-visit" and "agent-surfaces" lenses.)
"""

from __future__ import annotations

import pytest

from server import archive_routes, templates

_BROWSER = {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"}


# --- an unknown URL ----------------------------------------------------------


def test_an_unknown_url_answers_a_browser_with_the_site_page(client):
    """`/about`, a stale link, a typo: until 2026-11-11 a browser got the
    22-byte JSON `{"detail":"Not Found"}`, which reads as a broken site."""
    resp = client.get("/no-such-page", headers=_BROWSER)
    assert resp.status_code == 404
    assert resp.headers["content-type"].startswith("text/html")
    page = resp.text
    assert "<h1>Page not found</h1>" in page
    assert 'class="nameplate"' in page                      # the site's own shell
    for href in ("/", "/archive", "/sources"):
        assert f'<a href="{href}">' in page.split("<h1>Page not found</h1>")[1].split("<footer>")[0]


@pytest.mark.parametrize("path", [
    "/api/no-such", "/admin/api/no-such", "/mcp/no-such", "/webhooks/no-such",
    "/.well-known/no-such",
])
def test_api_mcp_and_webhook_clients_keep_the_json_404(client, path):
    """A machine client that happens to accept HTML still gets today's answer."""
    resp = client.get(path, headers=_BROWSER)
    assert resp.status_code == 404
    assert resp.headers["content-type"] == "application/json"
    assert resp.json() == {"detail": "Not Found"}


def test_a_client_that_does_not_ask_for_html_keeps_the_json_404(client):
    """curl, a feed reader, a script: `Accept: */*` is not a request for a page."""
    for headers in ({}, {"Accept": "*/*"}, {"Accept": "application/json"}):
        resp = client.get("/no-such-page", headers=headers)
        assert resp.status_code == 404
        assert resp.json() == {"detail": "Not Found"}


def test_a_browser_get_of_a_post_only_url_gets_the_page_and_keeps_405(client):
    resp = client.get("/contact", headers=_BROWSER)
    assert resp.status_code == 405
    assert resp.headers["allow"] == "POST"
    assert "<h1>Page not found</h1>" in resp.text
    # ...and a script keeps the JSON.
    plain = client.get("/contact")
    assert plain.status_code == 405 and plain.json() == {"detail": "Method Not Allowed"}


def test_the_archives_own_404_is_the_same_page(client):
    resp = client.get("/archive/not-an-edition", headers=_BROWSER)
    assert resp.status_code == 404
    assert templates.render_not_found(archive_routes._NO_SUCH_EDITION) in resp.text
    assert "<h1>Page not found</h1>" in resp.text


# --- addresses people guess ---------------------------------------------------


@pytest.mark.parametrize("path", ["/rss", "/feed", "/rss.xml"])
def test_guessed_feed_addresses_redirect_to_the_feed(client, path):
    resp = client.get(path, follow_redirects=False)
    assert resp.status_code == 301
    assert resp.headers["location"] == "/feed.xml"


def test_get_subscribe_goes_to_the_home_page_and_post_still_subscribes(client):
    resp = client.get("/subscribe", headers=_BROWSER, follow_redirects=False)
    assert resp.status_code == 302
    assert resp.headers["location"] == "/#subscribe"
    # The signup endpoint itself is untouched: a POST reaches it (422 = its own
    # body validation), never the redirect or a 405.
    assert client.post("/subscribe", json={}).status_code == 422


# --- the home page's copy, and the email's "Digest:" prefix off the web --------


def _index_html() -> str:
    from pathlib import Path

    from server import STATIC_DIR

    return Path(STATIC_DIR, "index.html").read_text(encoding="utf-8")


def test_home_page_copy_says_what_is_true_all_year():
    """"9am AEST" was an hour off from October to April (Sydney is on AEDT),
    "Today's Issue … this morning" sat under the reader's own local date while
    the edition could be yesterday's, and "things … matters" was a typo."""
    page = _index_html()
    assert "Delivered daily around 9am Sydney time" in page
    assert "AEST" not in page
    assert "thinks matter most" in page and "thinks matters" not in page
    assert '<p class="overline">Latest issue</p>' in page
    assert "Today's Issue</p>" not in page
    assert "this morning" not in page


def test_both_site_footers_link_the_open_source_copy():
    """The maintainer's sentence (2026-12-17) closes the footer of the home page
    and of every other page, under the credit line, and its link opens in a new
    tab like every link that leaves the site. index.html holds its copy by
    hand, so this keeps the two equal."""
    assert templates.OPEN_SOURCE_FOOTER_HTML == (
        'Integuide AI News is open source, <a href="https://github.com/Integuide/ai-news" '
        'target="_blank" rel="noopener noreferrer" style="white-space:nowrap">'
        'view the repo on GitHub</a>.'
    )
    shell = templates.page_shell("T", "<p>x</p>")
    for name, doc in (("page_shell", shell), ("index.html", _index_html())):
        footer = doc[doc.index("<footer"):doc.index("</footer>")]
        assert footer.count(templates.OPEN_SOURCE_FOOTER_HTML) == 1, name
        assert footer.index("Built and maintained by") < footer.index(templates.OPEN_SOURCE_FOOTER_HTML), name
        assert footer.count("github.com/Integuide/ai-news") == 1, name


def _issue(subject, run_date=None, **kw):
    from datetime import date

    from ai_news.models import Issue

    return Issue(run_date=run_date or date(2026, 11, 10), subject=subject, item_count=0, **kw)


@pytest.mark.parametrize("subject", ["Digest: GPT-6 ships, EU acts", "DIGEST:GPT-6 ships, EU acts"])
def test_web_headings_drop_the_emails_digest_prefix(subject):
    """The prefix tells an inbox who sent this. On the site every edition
    heading and every archive row opened with it (the <title> already didn't)."""
    issue = _issue(subject)
    other = _issue("Digest: Older news")

    page = templates.render_archive_issue(issue, [], newer=None, older=other, nearby=[issue, other])
    assert "<h1>GPT-6 ships, EU acts</h1>" in page
    assert "Older news" in page
    assert "igest:" not in page

    index = templates.render_archive_index([issue, other])
    assert ">GPT-6 ships, EU acts</a>" in index and ">Older news</a>" in index
    assert "igest:" not in index

    home = archive_routes.render_home(_index_html(), issue, [])
    assert 'id="today-subject">GPT-6 ships, EU acts</h2>' in home


def test_a_subject_that_is_only_the_prefix_falls_back_as_no_subject_did():
    issue = _issue("Digest: ")
    assert "<h1>AI News digest</h1>" in templates.render_archive_issue(issue, [])
    assert ">2026-11-10</a>" in templates.render_archive_index([issue])
    assert templates.headline(None) == "" and templates.headline("Plain subject") == "Plain subject"


# --- shared links: an image, and editions typed as articles -------------------


def test_every_page_head_names_a_share_image_by_absolute_url(monkeypatch):
    """Teams, Slack, LinkedIn and X drew a shared link as a bare text row: no
    page named an image. An unfurler has no page to resolve a relative URL
    from, so the address is absolute; the summary card wants a square image."""
    from ai_news import config

    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example")
    shell = templates.page_shell("T · Integuide AI News", "<p>x</p>")
    assert '<meta property="og:image" content="https://news.example/static/icon-512.png">' in shell
    assert '<meta name="twitter:image" content="https://news.example/static/icon-512.png">' in shell
    assert '<meta property="og:type" content="website">' in shell
    assert "article:published_time" not in shell

    index = _index_html()
    image = "https://news.integuide.com/static/icon-512.png"
    assert f'<meta property="og:image" content="{image}">' in index
    assert f'<meta name="twitter:image" content="{image}">' in index


def test_the_share_image_is_a_real_square_file():
    import struct
    from pathlib import Path

    from server import STATIC_DIR

    data = Path(STATIC_DIR, templates.SHARE_IMAGE_PATH.removeprefix("/static/")).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert width == height >= 200


def test_an_edition_page_is_an_article_with_its_send_time(client):
    import asyncio
    from datetime import date, datetime, timezone

    from ai_news import db
    from ai_news.models import Issue, IssueStatus

    async def seed():
        async with db.session_scope() as session:
            issue = Issue(
                run_date=date(2026, 11, 10), status=IssueStatus.SENT, subject="Digest: A day",
                sent_at=datetime(2026, 11, 9, 21, 5, tzinfo=timezone.utc), item_count=0,
            )
            session.add(issue)
            await session.flush()
            return str(issue.id)

    issue_id = asyncio.run(seed())
    page = client.get(f"/archive/{issue_id}").text
    assert '<meta property="og:type" content="article">' in page
    assert '<meta property="article:published_time" content="2026-11-09T21:05:00+00:00">' in page
    assert '<meta property="og:type" content="website">' not in page
    # The index it sits in stays a website page.
    listing = client.get("/archive").text
    assert '<meta property="og:type" content="website">' in listing
    assert "article:published_time" not in listing


# --- /sources promises only what a reader can find -----------------------------


def test_sources_page_does_not_send_readers_to_cards_the_archive_hides():
    """/sources is the trust page. It said themes were being charted "over
    time" and to "see the latest" prediction markets in the archive, whose two
    cards for those are deliberately not rendered."""
    page = templates.render_sources_page([("Cat", [("A source", "https://s.example")])])
    wide_net = page.split('class="card wide-net"')[1].split("</div>")[0]
    assert "see the latest" not in wide_net
    assert "trending over time" not in wide_net and "surging" not in wide_net
    # Still says what we do with topics and markets, and names the market site.
    assert "tagged by topic" in wide_net
    assert "prediction markets" in wide_net and "manifold.markets" in wide_net

    # The link comes back with the cards: while the archive index shows no
    # markets card, the wide-net note must not point there.
    archive = templates.render_archive_index([_issue("Digest: A day")])
    if "Prediction markets" not in archive:
        assert 'href="/archive"' not in wide_net


# --- landing on an edition: what this is, and the way to subscribe -------------


def test_the_home_signup_block_is_the_subscribe_anchor():
    """Every "Subscribe" link on the other pages points at /#subscribe."""
    import re

    page = _index_html()
    assert len(re.findall(r'\bid="subscribe"', page)) == 1
    block = page.split('id="subscribe"')[1].split('id="contact"')[0]
    assert 'id="subscribe-form"' in block


def test_every_page_has_the_same_top_bar(monkeypatch):
    """The maintainer's list (2026-12-23): no date, and the podcast, the code,
    the releases and the funding page linked. The home page's Subscribe goes to
    its own box, about 19 screens down on a phone."""
    import re

    def bar(page):
        return page.split('<nav class="dateline">')[1].split("</nav>")[0]

    monkeypatch.setattr(templates.config, "AUDIO_PUBLIC", True)
    home = bar(templates.fill_home_links(_index_html()))
    shell = bar(templates.page_shell("T", "x", active="releases"))
    links = [("/sources", "Sources"), ("/archive", "Archive"), ("/podcast", "Podcast"),
             ("https://github.com/Integuide/ai-news", "Code"), ("/releases", "AI Releases"),
             ("/grants", "Funding &amp; Fellowships")]
    found = r'<a href="([^"]*)"[^>]*>([^<]*)</a>'
    assert re.findall(found, home) == [*links, ("#subscribe", "Subscribe")]
    assert re.findall(found, shell) == [("/", "Home"), *links, ("/#subscribe", "Subscribe")]
    assert '<a href="/releases" class="active">AI Releases</a>' in shell and shell.count("active") == 1
    # Only the link that leaves the site opens a new tab.
    assert [b.count('target="_blank"') for b in (home, shell)] == [1, 1]
    assert 'ai-news" target="_blank" rel="noopener noreferrer">Code</a>' in home
    # No podcast page to send anyone to until the podcast is public.
    monkeypatch.setattr(templates.config, "AUDIO_PUBLIC", False)
    assert "Podcast" not in templates.top_nav() and "◆</span>\n      <span" not in templates.top_nav()


def test_the_home_page_has_one_place_for_each_link_filled_in():
    for slot in (templates.HOME_NAV_SLOT, templates.HOME_PODCAST_SLOT):
        assert _index_html().count(slot) == 1
        assert slot not in templates.fill_home_links(_index_html())


def test_the_home_page_shows_the_edition_before_the_forms():
    """The maintainer's order (2026-12-22): the intro, today's edition, then
    the subscribe box and the feedback box. With no edition yet, the section
    is hidden along with the divider it opens with, so one divider still
    stands between the intro and the first form."""
    empty = _index_html()
    filled = archive_routes.render_home(empty, _issue("Digest: A day"), [])
    for page in (empty, filled):
        places = [page.index(mark) for mark in (
            'class="bill', 'id="today"', 'id="subscribe"', 'id="contact"', "<footer")]
        assert places == sorted(places)
        intro, rest = page.split("</section>", 1)
        today, forms = rest.split("</section>", 1)
        assert today.count('class="orn') == 1
        assert forms.split('id="subscribe"')[0].count('class="orn') == 1
        assert ('style="--i:2" hidden>' in today) is (page is empty)


def test_the_edition_page_carries_the_subscribe_box_and_the_archive_index_does_not():
    """Search and shared links land on an edition. It never said what the
    product is, and the one route to subscribing was a footer link about 17
    screens down on a phone (measured on production, 2026-11-11). The archive
    index carried the box too until 2026-11-26, when the maintainer asked for
    it gone: under the search box it read as a stray row. Its nav and footer
    still link the home page's signup (the shell test below)."""
    pitch = templates.subscribe_pitch()
    # Since 2026-11-23 a small form (an email box and a Subscribe button),
    # through the home page's own
    # anti-spam flow: the challenge token and the honeypot.
    assert 'type="email"' in pitch and ">Subscribe</button>" in pitch
    assert 'name="contact_ref"' in pitch and "/api/contact-challenge" in pitch
    assert "Integuide AI News:" not in pitch

    issue = _issue("Digest: A day")
    edition = templates.render_archive_issue(issue, [])
    assert edition.count(pitch) == 1
    # After the edition and its AI caveat, above the pager.
    assert edition.index('class="caveat"') < edition.index(pitch) < edition.index('class="pager"')

    for index in (templates.render_archive_index([issue]), templates.render_archive_index([])):
        assert 'id="mini-subscribe"' not in index and "/api/contact-challenge" not in index


def test_the_description_and_the_pitch_are_the_maintainers_words():
    """The home page's search/link-preview description is the maintainer's own
    (14 Aug), restored on 2026-11-20 after an improvement pass replaced it,
    with "ASI-pilled" for "AI-pilled" at his ask (2026-12-04), and
    the subscribe pitch on every other page uses the same words after the
    product's name ("matching", his choice). His copy: propose, never edit
    unasked (CLAUDE.md, "The public site")."""
    import re

    page = _index_html()
    meta = re.findall(r'<meta name="description" content="([^"]*)">', page)
    og = re.findall(r'<meta property="og:description" content="([^"]*)">', page)
    assert meta == og == [
        "A daily email digest of the most important AI developments "
        "from a short-timeline, ASI-pilled perspective."
    ]
    assert templates.SUBSCRIBE_PITCH == "Integuide AI News: " + meta[0][0].lower() + meta[0][1:]


def test_the_pitch_stays_out_of_the_edition_body():
    """render_issue_body is content only: it is what the feed, /api/latest and
    the home page (which has the real form) carry."""
    issue = _issue("Digest: A day")
    assert "#subscribe" not in templates.render_issue_body(issue, [])
    assert 'id="mini-subscribe"' not in templates.render_issue_body(issue, [])
    home = archive_routes.render_home(_index_html(), issue, [])
    assert 'href="/#subscribe"' not in home and 'id="mini-subscribe"' not in home


def test_every_shell_page_links_subscribe_in_the_nav_and_footer():
    shell = templates.page_shell("T", "<p>x</p>", active="archive")
    nav = shell.split('<nav class="dateline">')[1].split("</nav>")[0]
    assert '<a href="/#subscribe">Subscribe</a>' in nav
    assert '<a href="/archive" class="active">Archive</a>' in nav
    footer = shell.split("<footer>")[1]
    assert '<a href="/#subscribe">Subscribe to the daily digest</a>' in footer


def test_the_button_link_is_styled():
    from pathlib import Path

    from server import STATIC_DIR

    css = Path(STATIC_DIR, "app.css").read_text(encoding="utf-8")
    assert ".btn-link" in css and ".mini-subscribe" in css


# --- a story on a phone ---------------------------------------------------------


def test_on_a_phone_the_story_number_sits_above_the_story_not_in_a_gutter():
    """At 390px the 40px number gutter, on top of the page and card padding,
    left the story column 248px wide; without it the stories ran 12% shorter
    (measured on a production edition, 2026-11-11)."""
    import re
    from pathlib import Path

    from server import STATIC_DIR

    css = Path(STATIC_DIR, "issue.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    block = re.search(r"@media\s*\(max-width:\s*520px\)\s*\{((?:[^{}]*\{[^{}]*\})+)\s*\}", css)
    assert block, "issue.css has no small-screen block"
    rules = {
        sel.strip(): body for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", block.group(1))
    }
    assert re.search(r"padding-left:\s*0\b", rules["ol.items li"])
    assert re.search(r"position:\s*static\b", rules["ol.items li::before"])
    assert re.search(r"display:\s*block\b", rules["ol.items li::before"])
    # The override must come after the wide-screen rule it overrides (equal
    # specificity: the later rule wins).
    assert css.index("padding-left: 40px") < block.start()


# --- the JSON API: any edition, text that ends at the caveat, a clean schema ---


def _seed_editions(*specs):
    """Sent editions in the ``client`` fixture's database: (run_date, subject)
    each, with one story. Returns their ids, in order."""
    import asyncio
    from datetime import datetime, timezone

    from ai_news import db
    from ai_news.models import Issue, IssueStatus, Item, ItemStatus

    async def seed():
        ids = []
        async with db.session_scope() as session:
            for run_date, subject in specs:
                issue = Issue(
                    run_date=run_date, status=IssueStatus.SENT, subject=subject, item_count=1,
                    sent_at=datetime(run_date.year, run_date.month, run_date.day, 22,
                                     tzinfo=timezone.utc),
                )
                session.add(issue)
                await session.flush()
                session.add(Item(
                    url=f"https://e.example/{issue.id}", title=f"Story of {run_date}",
                    blurb="Why it matters.", relevance_score=90, categories={},
                    status=ItemStatus.INCLUDED, issue_id=issue.id, position=0,
                ))
                ids.append(str(issue.id))
        return ids

    return asyncio.run(seed())


def test_any_edition_can_be_fetched_as_json_by_id_or_date(client):
    """/api/archive lists every edition's id; only the newest could be read as
    data (/api/latest). The rest meant scraping HTML."""
    from datetime import date

    old_id, new_id = _seed_editions(
        (date(2026, 11, 9), "Digest: Older day"), (date(2026, 11, 10), "Digest: Newer day"),
    )
    latest = client.get("/api/latest").json()
    assert latest["issue"]["id"] == new_id

    by_id = client.get(f"/api/archive/{old_id}")
    assert by_id.status_code == 200
    assert by_id.headers["cache-control"] == "public, max-age=300"
    issue = by_id.json()["issue"]
    assert set(issue) == set(latest["issue"])                 # the same shape as /api/latest
    assert issue["id"] == old_id and issue["run_date"] == "2026-11-09"
    assert issue["subject"] == "Digest: Older day"
    assert "Story of 2026-11-09" in issue["text"] and "Story of 2026-11-09" in issue["html"]

    assert client.get("/api/archive/2026-11-09").json() == by_id.json()
    # The newest edition by its own address is /api/latest's answer exactly.
    assert client.get(f"/api/archive/{new_id}").json() == latest


def test_json_edition_lookup_misses_are_json_404s_and_search_is_not_shadowed(client, monkeypatch):
    import uuid
    from datetime import date

    from ai_news import config

    (hidden_id,) = _seed_editions((date(2026, 6, 1), "Digest: Before the floor"))
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 6, 14), raising=False)

    for miss in (hidden_id, "2026-06-01", str(uuid.uuid4()), "2026-11-31", "20261110", "nonsense"):
        resp = client.get(f"/api/archive/{miss}", headers=_BROWSER)
        assert resp.status_code == 404, miss
        assert resp.headers["content-type"] == "application/json"
        assert "detail" in resp.json()

    search = client.get("/api/archive/search?q=floor")
    assert search.status_code == 200 and "results" in search.json()


def test_api_edition_text_ends_at_the_ai_caveat_not_the_email_footer(client):
    """The text ended "Just reply to this email …", "Forwarded this email?
    Subscribe at …": mailbox lines, in an API response with no mailbox."""
    from datetime import date

    from ai_news.digest import AI_CAVEAT

    _seed_editions((date(2026, 11, 10), "Digest: A day"))
    text = client.get("/api/latest").json()["issue"]["text"]
    assert text.rstrip().endswith(AI_CAVEAT)
    assert "reply to this email" not in text.lower()
    assert "Forwarded this email" not in text


@pytest.mark.filterwarnings("error:Duplicate Operation ID")
def test_openapi_describes_the_public_json_api_only(client):
    """The public /openapi.json and /docs listed the 13 admin routes and the
    Mailgun webhooks beside the public API."""
    from fastapi.responses import HTMLResponse
    from fastapi.routing import APIRoute

    from ai_news.features import iter_features

    paths = set(client.get("/openapi.json").json()["paths"])
    assert not [p for p in paths if p.startswith(("/admin", "/webhooks"))]
    # Each feature router's own routes: FastAPI 0.16x no longer copies them
    # into app.routes.
    html_pages = {
        r.path for f in iter_features() if f.router is not None for r in f.router.routes
        if isinstance(r, APIRoute) and r.response_class is HTMLResponse
    }
    assert {"/", "/archive", "/archive/{issue_id}", "/sources", "/privacy", "/unsubscribe"} <= html_pages
    assert not paths & html_pages
    assert {"/api/latest", "/api/archive", "/api/archive/search",
            "/api/archive/{id_or_date}", "/api/raw"} <= paths


def test_llms_txt_names_the_per_edition_route(client):
    text = client.get("/llms.txt").text
    assert "/api/archive/YYYY-MM-DD" in text
    assert "/openapi.json" in text
    assert "{base}" not in text


# --- the emailed permalink while the broadcast is still going out -------------


def _seed_unsent(run_date, status):
    import asyncio

    from ai_news import db
    from ai_news.models import Issue

    async def seed():
        async with db.session_scope() as session:
            issue = Issue(run_date=run_date, status=status, subject="Digest: x", item_count=1)
            session.add(issue)
            await session.flush()
            return str(issue.id)

    return asyncio.run(seed())


def test_an_edition_still_being_sent_says_so_instead_of_not_found(client):
    """A subscriber's email links its own edition page, and the edition turns
    public only when the whole broadcast has gone out (SENT is committed after
    the loop): the first people to open the email met "Page not found"."""
    from datetime import timedelta

    from ai_news import config
    from ai_news.models import IssueStatus

    today = config.editorial_today()
    sending = _seed_unsent(today, IssueStatus.IN_REVIEW)
    resp = client.get(f"/archive/{sending}", headers=_BROWSER)
    assert resp.status_code == 503 and resp.headers["retry-after"] == "60"
    assert "still being sent" in resp.text and "Page not found" not in resp.text
    assert "Digest: x" not in resp.text            # nothing of the edition itself
    # The JSON API and an old unsent row keep their plain 404.
    assert client.get(f"/api/archive/{sending}").status_code == 404
    husk = _seed_unsent(today - timedelta(days=9), IssueStatus.ASSEMBLED)
    old = client.get(f"/archive/{husk}", headers=_BROWSER)
    assert old.status_code == 404 and "Page not found" in old.text


def test_a_sent_edition_under_the_visibility_floor_stays_not_found(client, monkeypatch):
    from datetime import timedelta

    from ai_news import config

    today = config.editorial_today()
    (hidden,) = _seed_editions((today, "Digest: hidden"))
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", today + timedelta(days=1))
    resp = client.get(f"/archive/{hidden}", headers=_BROWSER)
    assert resp.status_code == 404 and "still being sent" not in resp.text


def test_a_search_result_for_a_prefix_only_subject_still_has_link_text(client):
    """`headline("Digest:")` is "", which left an empty link in the search
    results; every other caller falls back to the date."""
    from datetime import date

    (issue_id,) = _seed_editions((date(2026, 10, 2), "Digest:"))
    page = client.get("/archive/search?q=story", headers=_BROWSER).text
    assert f'href="/archive/{issue_id}"></a>' not in page
    assert "2026-10-02</a>" in page
