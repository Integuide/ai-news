"""The raw feed's web copy (``GET /raw``) and the email's byte budget.

The raw-feed email was about twice Gmail's clip size, so most of the list and
the footer sat behind "[Message clipped]". The HTML part now stops inside a
byte budget and links the rest ("+N more on the web") to a server-rendered
page that shows everything that day's raw feed carried.
"""

import asyncio
import re
from datetime import datetime, time, timedelta, timezone

import pytest

from ai_news import config, db, raw_feed
from ai_news.models import Item, ItemStatus, Subscriber, SubscriberList, SubscriberStatus
from ai_news.raw_feed import render_raw_feed_html, render_raw_feed_text, send_raw_feed

NOW = datetime.now(timezone.utc)
TODAY = config.editorial_today(NOW)
BASE = "https://news.example.com"


@pytest.fixture(autouse=True)
def _base_url(monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", BASE)


def _item(url, *, score=50, title="An AI story", summary="What happened.",
          fetched=None, sent=None):
    return Item(
        url=url, title=title, summary=summary, status=ItemStatus.SCORED,
        relevance_score=score, categories={},
        fetched_at=fetched or NOW - timedelta(hours=1),
        raw_feed_sent_at=sent,
    )


def _many(n, *, title="A story about a model release and what it means for labs",
          summary="One line of summary that says rather more than the headline does."):
    """``n`` items already in the email's order: most relevant first, and
    within a score the newest first."""
    return [
        _item(f"https://example.org/story/{i:04d}", score=max(15, 99 - i // 8),
              title=f"{title} #{i:04d}", summary=summary,
              fetched=NOW - timedelta(hours=1, seconds=i))
        for i in range(n)
    ]


class _FakeMailgun:
    def __init__(self):
        self.sent = []

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        self.sent.append({"to": to, "subject": subject, "text": text, "html": html})
        return {"id": "fake"}


def _broadcast(items, *, now=NOW):
    """Store ``items`` and one raw-list subscriber, run the real send, and
    return the message it produced."""
    fake = _FakeMailgun()

    async def go():
        async with db.session_scope() as s:
            s.add_all(items)
            s.add(Subscriber(email="raw@x.com", email_normalized="raw@x.com",
                             status=SubscriberStatus.ACTIVE,
                             list_key=str(SubscriberList.RAW)))
            await s.flush()
            await send_raw_feed(s, client=fake, now=now)

    asyncio.run(go())
    return fake.sent[0]


def _store(*items):
    async def go():
        async with db.session_scope() as s:
            s.add_all(items)

    asyncio.run(go())


def _row_ids(html):
    return [int(n) for n in re.findall(r'<li id="n(\d+)"', html)]


# --- the web copy ----------------------------------------------------------------


def test_page_shows_everything_that_days_raw_feed_carried(client):
    _broadcast(_many(40))
    r = client.get(f"/raw/{TODAY.isoformat()}")
    assert r.status_code == 200, r.text
    assert _row_ids(r.text) == list(range(1, 41))
    for i in range(40):
        assert f'href="https://example.org/story/{i:04d}"' in r.text
    # The email's order: most relevant first.
    assert r.text.index("story/0000") < r.text.index("story/0039")
    assert "40 items" in r.text
    # In the site's chrome.
    assert '<main class="wrap">' in r.text and "/static/app.css" in r.text


def test_bare_path_shows_the_latest_send(client):
    _broadcast(_many(3))
    r = client.get("/raw")
    assert r.status_code == 200
    assert _row_ids(r.text) == [1, 2, 3]
    assert TODAY.isoformat() in r.text or str(TODAY.day) in r.text


def test_page_is_one_days_send_and_nothing_else(client):
    yesterday = NOW - timedelta(days=1)
    _store(
        _item("https://e/today", sent=NOW),
        _item("https://e/yesterday", sent=yesterday, fetched=yesterday),
        _item("https://e/pending"),  # scored, not yet in any raw feed
    )
    page = client.get(f"/raw/{TODAY.isoformat()}").text
    assert "https://e/today" in page
    assert "https://e/yesterday" not in page
    assert "https://e/pending" not in page
    other = client.get(f"/raw/{(TODAY - timedelta(days=1)).isoformat()}").text
    assert "https://e/yesterday" in other and "https://e/today" not in other


def test_page_day_is_the_editorial_day_not_the_utc_one(client):
    """The 06:30 Sydney send is stamped ~20:30 UTC the previous day; the email
    names the Sydney date, so the page must file it there."""
    just_after_midnight = datetime.combine(
        TODAY, time(0, 5), tzinfo=config.EDITORIAL_TZ
    ).astimezone(timezone.utc)
    assert just_after_midnight.date() != TODAY  # the case this test is about
    _store(_item("https://e/early", sent=just_after_midnight,
                 fetched=just_after_midnight - timedelta(minutes=5)))
    assert "https://e/early" in client.get(f"/raw/{TODAY.isoformat()}").text
    r = client.get(f"/raw/{(TODAY - timedelta(days=1)).isoformat()}")
    assert "https://e/early" not in r.text


def test_page_keeps_a_week_and_says_so(client):
    old = NOW - timedelta(days=raw_feed.WEB_DAYS + 2)
    _store(_item("https://e/old", sent=old, fetched=old))
    r = client.get(f"/raw/{config.editorial_today(old).isoformat()}")
    assert r.status_code == 404
    assert "https://e/old" not in r.text
    assert f"{raw_feed.WEB_DAYS} days" in r.text
    assert '<main class="wrap">' in r.text  # the site's not-found page, not JSON


@pytest.mark.parametrize(
    "path", ["/raw/not-a-date", "/raw/2026-13-45", "/raw/1", "/raw/9999-12-31", "/raw/0001-01-01"]
)
def test_page_bad_or_empty_day_is_the_sites_not_found_page(client, path):
    r = client.get(path)
    assert r.status_code == 404
    assert "<h1>Page not found</h1>" in r.text


def test_bare_path_with_no_send_is_not_found(client):
    _store(_item("https://e/pending"))
    r = client.get("/raw")
    assert r.status_code == 404
    assert "https://e/pending" not in r.text


def test_page_escapes_hostile_text_and_allowlists_urls(client):
    _store(
        _item("javascript:alert(1)", title="<script>alert(1)</script>",
              summary="<img src=x onerror=alert(2)>", sent=NOW),
        _item('https://e/x"onmouseover="alert(3)', title='Quote " breakout', sent=NOW),
        _item("data:text/html,<b>hi</b>", title="Data URL", sent=NOW),
    )
    page = client.get(f"/raw/{TODAY.isoformat()}").text
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<img src=x" not in page
    assert 'href="javascript:' not in page.lower()
    assert 'href="data:' not in page.lower()
    assert 'onmouseover="alert(3)' not in page
    assert "https://e/x&quot;onmouseover=&quot;alert(3)" in page
    # The unsafe rows are still listed, as inert text.
    assert _row_ids(page) == [1, 2, 3]


def test_page_rows_are_the_emails_rows(client):
    """One set of row pieces: the page shows the email's cleaned title and
    prints a snippet only when it says more than the headline."""
    post = "Our new model is out today and here is what it can do https://t.co/abc123"
    _store(
        _item("https://x.com/lab/status/1", title=post, summary=post, sent=NOW, score=90),
        _item("https://e/paper", title="A paper", sent=NOW, score=80,
              summary="arXiv:2610.04083v1 Announce Type: new Abstract: We study things."),
    )
    page = client.get(f"/raw/{TODAY.isoformat()}").text
    assert "t.co/abc123" not in page
    assert page.count("Our new model is out today") == 1  # not printed twice
    assert "We study things." in page and "Announce Type" not in page
    # A link that leaves the site opens in a new tab.
    assert re.search(
        r'<a href="https://e/paper" target="_blank" rel="noopener noreferrer">', page
    )


def test_page_is_noindex_and_listed_nowhere(client):
    _broadcast(_many(2))
    r = client.get(f"/raw/{TODAY.isoformat()}")
    assert r.headers["X-Robots-Tag"] == "noindex"
    assert client.get("/raw").headers["X-Robots-Tag"] == "noindex"
    paths = client.get("/openapi.json").json()["paths"]
    assert not [p for p in paths if p.startswith("/raw")]
    assert "/api/raw" in paths  # the JSON API stays documented
    assert "/raw" not in client.get("/sitemap.xml").text
    # Crawlers must be able to fetch the page to see the noindex.
    assert "Disallow: /raw" not in client.get("/robots.txt").text


# --- the email's byte budget -----------------------------------------------------


def test_default_budget_is_under_gmails_clip_size():
    assert 0 < config.RAW_FEED_HTML_MAX_BYTES < 102_000


def test_budget_holds_on_a_large_list():
    items = _many(600)
    html = render_raw_feed_html(items, "https://u/unsub?token=t")
    budget = config.RAW_FEED_HTML_MAX_BYTES
    assert raw_feed.sent_size(html) <= budget
    kept = html.count("<li ")
    assert 0 < kept < 600
    # A prefix of the list, in order: the first `kept` rows and no others.
    assert "story/0000" in html and f"story/{kept - 1:04d}" in html
    assert f"story/{kept:04d}" not in html and "story/0599" not in html
    # ... and as many as fit: the room left is less than one more row.
    assert budget - raw_feed.sent_size(html) < 600


def test_more_line_counts_exactly_and_links_the_first_cut_row():
    items = _many(600)
    html = render_raw_feed_html(items, "https://u/unsub?token=t", run_date=TODAY)
    kept = html.count("<li ")
    m = re.search(r'<a href="([^"]+)"[^>]*>\+(\d+) more on the web</a>', html)
    assert m, "no '+N more on the web' link"
    assert int(m.group(2)) == 600 - kept
    assert m.group(1) == f"{BASE}/raw/{TODAY.isoformat()}#n{kept + 1}"
    # The heading still counts the whole feed.
    assert "600 items" in html
    # The line follows the list, and the note above the list says the same
    # before the reader scrolls.
    assert html.index("</ol>") < html.index("more on the web")
    top = re.search(
        r'The (\d+) most relevant are below; <a href="([^"]+)"[^>]*>all 600 are on the web</a>',
        html,
    )
    assert top and int(top.group(1)) == kept
    assert top.group(2) == f"{BASE}/raw/{TODAY.isoformat()}"
    assert top.start() < html.index("<ol")


def test_nothing_is_cut_under_the_budget(monkeypatch):
    items = _many(30)
    html = render_raw_feed_html(items, "https://u/unsub?token=t")
    assert html.count("<li ") == 30
    assert "on the web" not in html
    monkeypatch.setattr(config, "RAW_FEED_HTML_MAX_BYTES", 0)
    assert render_raw_feed_html(items, "https://u/unsub?token=t") == html


def test_budget_zero_disables_the_cut(monkeypatch):
    monkeypatch.setattr(config, "RAW_FEED_HTML_MAX_BYTES", 0)
    html = render_raw_feed_html(_many(600), "https://u/unsub?token=t")
    assert html.count("<li ") == 600
    assert "on the web" not in html


def test_unsubscribe_links_survive_at_both_ends_of_a_cut_email():
    html = render_raw_feed_html(_many(600), "https://u/unsub?token=t")
    assert "more on the web" in html
    link = '<a href="https://u/unsub?token=t"'
    assert html.count(link) == 2
    first, last = html.index(link), html.rindex(link)
    assert first < html.index("<ol") < html.index("more on the web") < last


def test_budget_is_counted_on_the_encoded_bytes(monkeypatch):
    """A non-ASCII character is 2-4 bytes of UTF-8 and three times that in
    quoted-printable: a character count would let this list through."""
    items = [
        _item(f"https://example.org/ja/{i:03d}", title="新しいモデルが公開されました" * 4,
              summary="詳細はこちらの記事をご覧ください" * 4)
        for i in range(60)
    ]
    monkeypatch.setattr(config, "RAW_FEED_HTML_MAX_BYTES", 30_000)
    html = render_raw_feed_html(items, "https://u/unsub?token=t")
    assert len(html) < 30_000  # characters: looks fine
    assert raw_feed.sent_size(html) <= 30_000
    assert "more on the web" in html


def test_text_part_stays_whole():
    items = _many(600)
    text = render_raw_feed_text(items, "https://u/unsub?token=t")
    assert "600. " in text and "story/0599" in text


def test_cut_rows_are_on_the_page_the_link_opens(client, monkeypatch):
    """What "+N more" promises is there on the click, starting where the
    email stopped; and the cut rows count as sent, because the link carried
    them."""
    monkeypatch.setattr(config, "RAW_FEED_HTML_MAX_BYTES", 12_000)
    msg = _broadcast(_many(120))
    assert msg["subject"].endswith("120 items")
    kept = msg["html"].count("<li ")
    m = re.search(r'<a href="([^"]+)"[^>]*>\+(\d+) more on the web</a>', msg["html"])
    assert m and 0 < kept < 120 and int(m.group(2)) == 120 - kept
    url, _, anchor = m.group(1).partition("#")
    assert url.startswith(BASE + "/raw/")

    page = client.get(url.removeprefix(BASE))
    assert page.status_code == 200
    assert _row_ids(page.text) == list(range(1, 121))
    # The page numbers the rows as the email does ...
    stories = r'href="https://example\.org/(story/\d+)"'
    assert re.findall(stories, page.text)[:kept] == re.findall(stories, msg["html"])
    # ... so the anchor is the first row the email did not carry.
    assert f"story/{kept:04d}" not in msg["html"]
    row = re.search(rf'<li id="{anchor}">(.*?)</li>', page.text, re.S).group(1)
    assert f"story/{kept:04d}" in row
    for i in range(kept, 120):
        assert f"story/{i:04d}" in page.text

    async def pending():
        async with db.session_scope() as s:
            return await raw_feed.eligible_items(s, now=NOW)

    assert asyncio.run(pending()) == []  # every row stamped, cut ones included


def test_page_and_email_agree_on_rows_that_tie(client, monkeypatch):
    """Same score, same fetch instant: only the last sort key (the id) orders
    these, and the email and the page must still number them alike."""
    monkeypatch.setattr(config, "RAW_FEED_HTML_MAX_BYTES", 6_000)
    items = [_item(f"https://example.org/story/{i:04d}", score=50, title=f"Tied #{i}")
             for i in range(40)]
    msg = _broadcast(items)
    kept = msg["html"].count("<li ")
    assert 0 < kept < 40
    page = client.get(f"/raw/{TODAY.isoformat()}").text
    stories = r'href="https://example\.org/(story/\d+)"'
    assert re.findall(stories, page)[:kept] == re.findall(stories, msg["html"])
    assert len(set(re.findall(stories, page))) == 40


# --- review findings, 2026-11-11 -------------------------------------------------


def test_second_send_the_same_day_links_past_the_first_sends_rows(client, monkeypatch):
    """The day's page lists its sends in order, so a second email's "+N more"
    link counts from after the first email's rows, not from 1."""
    monkeypatch.setattr(config, "RAW_FEED_HTML_MAX_BYTES", 12_000)
    first = _broadcast(_many(40))
    assert "more on the web" in first["html"]
    fake = _FakeMailgun()
    later = [
        _item(f"https://example.org/later/{i:03d}", score=60 - i % 5,
              title="A later story about a model release and what it means")
        for i in range(60)
    ]

    async def go():
        async with db.session_scope() as s:
            s.add_all(later)
            await s.flush()
            await send_raw_feed(s, client=fake, now=NOW + timedelta(seconds=5))

    asyncio.run(go())
    second = fake.sent[0]["html"]
    kept = second.count("<li ")
    m = re.search(r'<a href="([^"#]+)#n(\d+)"[^>]*>\+(\d+) more on the web</a>', second)
    assert m and 0 < kept < 60 and int(m.group(3)) == 60 - kept
    assert int(m.group(2)) == 40 + kept + 1
    # ... and that row on the page is the first one the second email left out.
    page = client.get(m.group(1).removeprefix(BASE)).text
    row = re.search(rf'<li id="n{m.group(2)}".*?</li>', page, re.S).group(0)
    cut_urls = re.findall(r'href="(https://example\.org/later/\d+)"', second)
    assert "example.org/later/" in row
    assert not any(u in row for u in cut_urls)


def test_the_cut_is_found_once_per_send_not_once_per_recipient(client, monkeypatch):
    """The cut depends on the list alone; finding it is ~9 full renders and
    encodings of a 100-250 KB part, which ran again for every subscriber."""
    monkeypatch.setattr(config, "RAW_FEED_HTML_MAX_BYTES", 12_000)
    sizes = []
    real = raw_feed.sent_size
    monkeypatch.setattr(raw_feed, "sent_size", lambda h: sizes.append(1) or real(h))
    fake = _FakeMailgun()

    async def go():
        async with db.session_scope() as s:
            s.add_all(_many(120))
            for i in range(4):
                s.add(Subscriber(email=f"raw{i}@x.com", email_normalized=f"raw{i}@x.com",
                                 status=SubscriberStatus.ACTIVE,
                                 list_key=str(SubscriberList.RAW)))
            await s.flush()
            await send_raw_feed(s, client=fake, now=NOW)

    asyncio.run(go())
    assert len(fake.sent) == 4
    one = len(sizes)
    assert 0 < one <= 12, one  # one bisection, not four
    bodies = {m["html"].count("<li ") for m in fake.sent}
    assert len(bodies) == 1 and raw_feed.sent_size(fake.sent[-1]["html"]) <= 12_000


def test_page_is_cached_and_has_one_url_per_day(client):
    """The auto-review of #941: the page is public, renders a whole day per
    request, and ``date.fromisoformat`` reads more spellings than one."""
    _broadcast(_many(5))
    day = TODAY.isoformat()
    r = client.get(f"/raw/{day}")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "public, max-age=300"
    assert r.headers["x-robots-tag"] == "noindex"
    assert client.get(f"/raw/{day.replace('-', '')}").status_code == 404
    week = f"{TODAY.isocalendar().year}-W{TODAY.isocalendar().week:02d}-{TODAY.isocalendar().weekday}"
    assert client.get(f"/raw/{week}").status_code == 404
