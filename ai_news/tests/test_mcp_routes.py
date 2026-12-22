"""The public MCP endpoint (server/mcp_routes.py + server/mcp_tools.py) over
the real app: both protocol eras, every tool against a seeded archive, the
events methods, and the endpoint's own guards — plus the routes that ship
with it (domain verification, llms.txt, privacy, terms)."""

import asyncio
import base64
import hashlib
import html
import re
from datetime import date, datetime, timedelta, timezone

import pytest

from ai_news import config, db
from ai_news.models import Issue, IssueStatus, Item, ItemStatus, McpEventSubscription
from server import mcp_routes, mcp_tools, templates

MODERN = "2026-07-28"
META = {"io.modelcontextprotocol/protocolVersion": MODERN,
        "io.modelcontextprotocol/clientCapabilities": {}}
ACCEPT = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
SECRET = "whsec_" + base64.b64encode(b"s" * 32).decode()
# get_raw_feed's absolute window, "(since <UTC stamp>; it is now <UTC stamp>)".
WINDOW_RE = re.compile(r"\(since \d{4}-\d\d-\d\d \d\d:\d\d UTC; it is now \d{4}-\d\d-\d\d \d\d:\d\d UTC\)")


def _modern(client, method, params=None, name=None, rid=1):
    headers = {**ACCEPT, "MCP-Protocol-Version": MODERN, "Mcp-Method": method}
    if name:
        headers["Mcp-Name"] = name
    return client.post("/mcp", json={"jsonrpc": "2.0", "id": rid, "method": method,
                                     "params": {**(params or {}), "_meta": META}}, headers=headers)


def _legacy(client, method, params=None, rid=1, version="2025-06-18"):
    headers = {**ACCEPT}
    if method != "initialize":
        headers["MCP-Protocol-Version"] = version
    body = {"jsonrpc": "2.0", "id": rid, "method": method}
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body, headers=headers)


def _call(client, tool, args=None):
    r = _modern(client, "tools/call", {"name": tool, "arguments": args or {}}, name=tool)
    assert r.status_code == 200, r.text
    return r.json()["result"]


def _seed(editions):
    """Insert SENT editions into the client's DB: [(run_date, [(title, blurb)], extra)]."""
    async def go():
        async with db.session_scope() as s:
            for run_date, stories, extra in editions:
                issue = Issue(
                    run_date=run_date, status=IssueStatus.SENT,
                    subject="Digest: " + ", ".join(t for t, _ in stories),
                    sent_at=datetime.combine(run_date, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=23),
                    item_count=len(stories), **extra,
                )
                s.add(issue)
                await s.flush()
                for pos, (title, blurb) in enumerate(stories):
                    s.add(Item(url=f"https://src.example/{run_date}/{pos}", title=title, blurb=blurb,
                               relevance_score=80, categories={}, status=ItemStatus.INCLUDED,
                               issue_id=issue.id, position=pos))
    asyncio.run(go())


@pytest.fixture
def archive(client):
    _seed([
        (date(2026, 9, 28), [("Lab ships a new frontier model", "It tops the coding evals."),
                             ("Senate hearing on export controls", "Chips to China.")], {}),
        (date(2026, 9, 29), [("Humanoid robot startup raises", "Robotics money keeps flowing.")],
         {"releases": [{"name": "Gemini 4 Argon", "url": "https://blog.google/argon", "kind": "frontier",
                        "note": "restricted preview"}]}),
        (date(2026, 10, 1), [("EU AI Act guidance lands", "The Commission publishes guidance.")], {}),
    ])
    return client


# --- protocol ---------------------------------------------------------------------


def test_legacy_handshake_lists_the_tools(client):
    r = _legacy(client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "t", "version": "1"}})
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["serverInfo"]["name"] == "integuide-ai-news"
    assert "get_latest_edition" in result["instructions"]
    assert r.headers["access-control-allow-origin"] == "*"
    tools = _legacy(client, "tools/list").json()["result"]["tools"]
    assert [t["name"] for t in tools] == list(mcp_tools.TOOLS)


def test_legacy_initialize_advertises_events(client):
    # OpenAI's MCP Events guide: a server that uses initialization puts events
    # in the initialize capabilities; ChatGPT may connect in either era.
    r = _legacy(client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "t", "version": "1"}})
    caps = r.json()["result"]["capabilities"]
    assert caps["events"] == {}
    assert "tools" in caps
    listed = _legacy(client, "events/list").json()["result"]["events"]
    assert [e["name"] for e in listed] == ["edition.published"]


def test_the_instructions_say_what_the_tools_are_in_the_first_512_characters():
    """OpenAI asks that the first 512 characters stand alone, so what the tools
    are and aren't for ends inside them and the routing starts after."""
    start = mcp_routes.INSTRUCTIONS[:512]
    assert start.startswith(mcp_routes.PURPOSE)
    assert "assembled and edited by AI" in start
    assert "Not for news outside AI, or for how to use or build with AI." in start


def test_every_tool_is_annotated_read_only_with_a_title(client):
    tools = _modern(client, "tools/list").json()["result"]["tools"]
    for t in tools:
        assert t["title"] and t["description"]
        ann = t["annotations"]
        assert ann["readOnlyHint"] is True
        assert ann["destructiveHint"] is False
        assert ann["openWorldHint"] is False
        assert ann["title"]
        assert t["inputSchema"]["type"] == "object"
        assert t["outputSchema"]["type"] == "object"


def test_modern_discover_advertises_events(client):
    r = _modern(client, "server/discover")
    assert r.status_code == 200
    result = r.json()["result"]
    assert MODERN in result["supportedVersions"]
    assert result["capabilities"]["events"] == {}
    assert "tools" in result["capabilities"]
    assert result["resultType"] == "complete"


def test_unknown_tool_is_a_protocol_error(client):
    r = _modern(client, "tools/call", {"name": "delete_everything", "arguments": {}}, name="delete_everything")
    assert r.json()["error"]["code"] == -32602


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_non_post_methods_are_refused(client, method):
    r = client.request(method, "/mcp")
    assert r.status_code == 405
    assert r.headers["allow"] == "POST, OPTIONS"


def test_cors_preflight(client):
    r = client.options("/mcp", headers={"Origin": "https://example.org",
                                         "Access-Control-Request-Method": "POST"})
    assert r.status_code == 204
    assert r.headers["access-control-allow-origin"] == "*"


def test_trailing_slash_is_served_not_redirected(client):
    r = client.post("/mcp/", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    headers={**ACCEPT, "MCP-Protocol-Version": "2025-06-18"}, follow_redirects=False)
    assert r.status_code == 200


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(mcp_routes._limiter, "max_hits", 2)
    assert _modern(client, "tools/list").status_code == 200
    assert _modern(client, "tools/list").status_code == 200
    r = _modern(client, "tools/list")
    assert r.status_code == 429
    assert r.json()["error"]["code"] == -32000


# --- tools --------------------------------------------------------------------------


def test_get_latest_edition(archive):
    result = _call(archive, "get_latest_edition")
    text = result["content"][0]["text"]
    assert text.startswith("Edition of 2026-10-01 (Sydney date) — http")
    assert "EU AI Act guidance lands" in text
    # The mailbox footer (reply / forward / archive) is not for an assistant;
    # the AI caveat is, and it ends the text.
    assert "reply to this email" not in text and "Forwarded this email" not in text
    assert text.rstrip().endswith("Integuide AI News is assembled and edited by AI.")
    sc = result["structuredContent"]
    assert sc["date"] == "2026-10-01" and sc["title"] == "EU AI Act guidance lands"
    assert sc["stories"] == [{"title": "EU AI Act guidance lands",
                              "source_url": "https://src.example/2026-10-01/0"}]


def test_get_latest_edition_before_any_send(client):
    result = _call(client, "get_latest_edition")
    assert result["content"][0]["text"] == "No edition has been published yet."


def test_get_edition_by_date_and_its_nearest_neighbours(archive):
    result = _call(archive, "get_edition", {"date": "2026-09-29"})
    assert "GEMINI 4 ARGON" in result["content"][0]["text"].upper()
    miss = _call(archive, "get_edition", {"date": "2026-09-30"})
    assert miss["structuredContent"] == {"date": None, "nearest": ["2026-09-29", "2026-10-01"],
                                         "text": miss["content"][0]["text"]}
    assert "Nearest editions: 2026-09-29, 2026-10-01" in miss["content"][0]["text"]


def test_get_edition_rejects_a_bad_date_readably(archive):
    result = _call(archive, "get_edition", {"date": "last tuesday"})
    assert result["isError"] is True
    assert "YYYY-MM-DD" in result["content"][0]["text"]
    assert "structuredContent" not in result


def test_list_editions_is_a_timeline_with_headlines(archive):
    result = _call(archive, "list_editions", {"from_date": "2026-09-28", "to_date": "2026-09-29"})
    text = result["content"][0]["text"]
    assert text.index("2026-09-29") < text.index("2026-09-28")
    assert "  - Senate hearing on export controls" in text
    assert [e["date"] for e in result["structuredContent"]["editions"]] == ["2026-09-29", "2026-09-28"]
    capped = _call(archive, "list_editions", {"limit": 1})
    assert capped["structuredContent"]["has_more"] is True
    assert "More editions match" in capped["content"][0]["text"]


def test_list_editions_refuses_an_inverted_range(archive):
    result = _call(archive, "list_editions", {"from_date": "2026-10-01", "to_date": "2026-09-01"})
    assert result["isError"] is True


def test_search_archive_finds_passages_with_synonyms(archive):
    result = _call(archive, "search_archive", {"query": "chips"})
    sc = result["structuredContent"]
    assert sc["total"] == 1 and sc["results"][0]["date"] == "2026-09-28"
    text = result["content"][0]["text"]
    assert "Senate hearing on export controls" in text


def test_search_archive_section_and_dates(archive):
    releases = _call(archive, "search_archive", {"query": "Gemini", "section": "releases"})
    assert [r["date"] for r in releases["structuredContent"]["results"]] == ["2026-09-29"]
    # to_date is inclusive (the tool turns it into the search's exclusive before:).
    on_the_day = _call(archive, "search_archive", {"query": "guidance",
                                                   "from_date": "2026-10-01", "to_date": "2026-10-01"})
    assert [r["date"] for r in on_the_day["structuredContent"]["results"]] == ["2026-10-01"]
    day_before = _call(archive, "search_archive", {"query": "guidance", "to_date": "2026-09-30"})
    assert day_before["structuredContent"]["total"] == 0
    # A filtered miss says what was searched, so it can't read as "never covered".
    text = day_before["content"][0]["text"]
    assert "No editions match 'guidance' up to 2026-09-30." in text
    assert "Widen the search" in text
    robots = _call(archive, "search_archive", {"query": "robot", "from_date": "2026-09-29"})
    assert [r["date"] for r in robots["structuredContent"]["results"]] == ["2026-09-29"]


def test_search_archive_suggests_a_fix_for_a_typo(archive):
    result = _call(archive, "search_archive", {"query": "humanod"})
    assert result["structuredContent"]["total"] == 0
    assert result["structuredContent"].get("suggestion") == "humanoid"
    assert "Did you mean: humanoid" in result["content"][0]["text"]


def test_search_archive_rejects_an_unknown_section(archive):
    result = _call(archive, "search_archive", {"query": "x", "section": "ads"})
    assert result["isError"] is True


def test_get_raw_feed(archive):
    async def add():
        async with db.session_scope() as s:
            s.add(Item(url="https://raw.example/1", title="A fresh arXiv paper", relevance_score=40,
                       categories={}, status=ItemStatus.SCORED,
                       fetched_at=datetime.now(timezone.utc) - timedelta(hours=2)))
            s.add(Item(url="https://raw.example/2", title="Unrelated sports news", relevance_score=1,
                       categories={}, status=ItemStatus.SCORED,
                       fetched_at=datetime.now(timezone.utc) - timedelta(hours=2)))
    asyncio.run(add())
    result = _call(archive, "get_raw_feed", {"hours": 6})
    titles = [i["title"] for i in result["structuredContent"]["items"]]
    assert "A fresh arXiv paper" in titles and "Unrelated sports news" not in titles
    assert "Uncurated" in result["content"][0]["text"]


# --- events over the wire -------------------------------------------------------------------


def test_events_subscribe_and_unsubscribe_over_the_wire(client, webhook_capture):
    listed = _modern(client, "events/list").json()["result"]
    assert listed["events"][0]["name"] == "edition.published"
    params = {"name": "edition.published", "arguments": {"topic": "robotics"},
              "delivery": {"mode": "webhook", "url": "https://receiver.example.com/cb", "secret": SECRET},
              "cursor": None, "ttlMs": 86_400_000}
    r = _modern(client, "events/subscribe", params)
    result = r.json()["result"]
    assert result["id"].startswith("sub_") and result["cursor"] is None
    assert len(webhook_capture.verifications) == 1

    async def count():
        async with db.session_scope() as s:
            from sqlalchemy import func, select
            return (await s.execute(select(func.count(McpEventSubscription.id)))).scalar_one()

    assert asyncio.run(count()) == 1
    r = _modern(client, "events/unsubscribe", {"name": "edition.published", "arguments": {"topic": "robotics"},
                                               "delivery": {"mode": "webhook", "url": "https://receiver.example.com/cb"}})
    assert "error" not in r.json()
    assert {k: v for k, v in r.json()["result"].items() if k not in ("resultType", "_meta")} == {}
    assert asyncio.run(count()) == 0


def test_events_subscribe_errors_carry_the_reason(client, webhook_capture):
    params = {"name": "edition.published", "arguments": {},
              "delivery": {"mode": "webhook", "url": "http://receiver.example.com/cb", "secret": SECRET}}
    error = _modern(client, "events/subscribe", params).json()["error"]
    assert error["code"] == -32015
    assert error["data"]["reason"] == "insecure_url"


# --- the routes that ship with it ----------------------------------------------------------


def test_openai_domain_challenge(client, monkeypatch):
    monkeypatch.setattr(config, "OPENAI_APPS_CHALLENGE", "")
    assert client.get("/.well-known/openai-apps-challenge").status_code == 404
    monkeypatch.setattr(config, "OPENAI_APPS_CHALLENGE", "tok_abc123")
    r = client.get("/.well-known/openai-apps-challenge")
    assert r.status_code == 200 and r.text == "tok_abc123"


def test_oauth_discovery_is_absent_not_an_error(client):
    # ChatGPT treats a 404 here as "no auth"; a 5xx surfaces as an error.
    assert client.get("/.well-known/oauth-protected-resource").status_code == 404
    assert client.get("/.well-known/oauth-protected-resource/mcp").status_code == 404


def test_llms_txt_points_agents_at_the_mcp_server(client, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.integuide.com")
    r = client.get("/llms.txt")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert "https://news.integuide.com/mcp" in r.text
    assert "{base}" not in r.text


@pytest.mark.parametrize("path,needle", [("/privacy", "Privacy policy"), ("/terms", "Terms of use")])
def test_legal_pages(client, path, needle):
    r = client.get(path)
    assert r.status_code == 200
    assert needle in r.text
    assert "admin@integuide.com" in r.text


def test_terms_let_anyone_republish_whole_editions(client):
    """The digest's own text is CC0 (2026-10-26, after a reader built an
    unofficial podcast of it); only quoted third-party material, Quick
    Takes posts included, is carved out."""
    text = " ".join(client.get("/terms").text.split())
    assert "including whole editions" in text
    assert "without asking us" in text
    assert "needs our permission" not in text
    assert 'href="https://creativecommons.org/publicdomain/zero/1.0/" target="_blank"' in text
    assert "posts reproduced in Quick Takes" in text


def test_connect_page_gives_the_server_address(client, monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.integuide.com")
    r = client.get("/connect")
    assert r.status_code == 200
    assert "<code>https://news.integuide.com/mcp</code>" in r.text
    assert "claude mcp add --transport http integuide-ai-news https://news.integuide.com/mcp" in r.text
    assert '<link rel="canonical" href="https://news.integuide.com/connect">' in r.text


def test_connect_page_title_and_description_say_what_is_being_connected(client):
    """2026-11-13: as "Use it in your AI assistant" the page drew Search
    Console impressions and no clicks, on queries
    about connecting other products to Claude and ChatGPT. A search result
    shows only the title and the description, so both name the thing."""
    text = client.get("/connect").text
    title = text.split("<title>", 1)[1].split("</title>", 1)[0]
    assert title == "AI news MCP server for ChatGPT and Claude · Integuide AI News"
    assert len(title) <= 65                                   # shown whole in a result
    description = html.unescape(text.split('<meta name="description" content="', 1)[1].split('"', 1)[0])
    assert description.startswith("The Integuide AI News MCP server: ask ChatGPT, Claude")
    assert len(description) <= 160                            # not cut short in a result
    assert f'<meta property="og:title" content="{title}">' in text
    # A link preview shows og:description: the same sentence, not a second copy.
    og_description = html.unescape(
        text.split('<meta property="og:description" content="', 1)[1].split('"', 1)[0])
    assert og_description == description


def test_connect_lastmod_moves_when_the_page_text_does():
    """2026-11-20: the title and description above shipped on 15 November, and
    five days later Google's copy of /connect was still the 3 November crawl,
    while the page kept drawing impressions. The sitemap listed it with no
    lastmod, so nothing said it had changed. The date is a constant, so this
    pins it to the text it dates.

    The digest and the date are pinned as a pair. With the digest alone, an
    edit to the page could be made green by pasting the new digest here and
    leaving the date where it was. As a pair, the date sits on the line being
    edited, and moving either one means editing both."""
    page = "\n".join([mcp_routes.CONNECT_TITLE, mcp_routes.CONNECT_DESCRIPTION, mcp_routes.CONNECT_HTML])
    digest = hashlib.sha256(page.encode("utf-8")).hexdigest()[:16]
    assert (digest, templates.CONNECT_UPDATED) == ("09719eb1bc993770", "2026-12-22"), (
        "The /connect page's title, description or text changed, or templates.CONNECT_UPDATED did. "
        "Set CONNECT_UPDATED to the day the change ships, then put the new digest and that date "
        "in this test together."
    )
    assert date.fromisoformat(templates.CONNECT_UPDATED) <= config.editorial_today()


def test_every_page_footer_links_the_new_pages(client):
    for path in ("/", "/archive"):
        body = client.get(path).text
        for href in ("/connect", "/privacy", "/terms"):
            assert f'href="{href}"' in body, (path, href)


def test_every_page_footer_links_integuide_thanks(client):
    """The home page's footer is static/index.html's own, every other page's is
    page_shell's: both link integuide.com's Thanks page, once, after Terms."""
    for path in ("/", "/archive"):
        footer = client.get(path).text.split("<footer")[1].split("</footer>")[0]
        assert footer.count(f'<a href="{templates.THANKS_URL}"') == 1, path
        assert footer.index('href="/terms"') < footer.index(templates.THANKS_URL), path


def test_the_server_icon_is_the_packaged_square_logo(client):
    """The server's advertised icon and the plugin package's logo are one
    image in two places (the ZIP must carry its own copy)."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for served, packaged in (("logo-square.svg", "logo.svg"), ("icon-512.png", "logo.png")):
        assert (root / "server/static" / served).read_bytes() == (
            root / "integrations/chatgpt-plugin/assets" / packaged).read_bytes(), served
    r = _legacy(client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "t", "version": "1"}})
    png, svg = r.json()["result"]["serverInfo"]["icons"]
    # PNG first: the spec only requires clients to render PNG and JPEG.
    assert png == {"src": png["src"], "mimeType": "image/png", "sizes": ["512x512"]}
    assert png["src"].endswith("/static/icon-512.png")
    assert svg["src"].endswith("/static/logo-square.svg")
    for icon in (png, svg):
        assert client.get("/static/" + icon["src"].rsplit("/", 1)[1]).status_code == 200


@pytest.mark.parametrize("era", ["legacy", "modern"])
def test_search_has_its_own_per_client_limit_in_both_eras(archive, monkeypatch, era):
    """search_archive is the CPU-heavy tool: a tighter bucket than the
    endpoint's, keyed on the real client address in both protocol eras (the
    legacy path gives handlers no headers — the address rides a contextvar)."""
    monkeypatch.setattr(mcp_routes._search_limiter, "max_hits", 2)

    def call(ip, name="search_archive", arguments=None):
        params = {"name": name, "arguments": arguments if arguments is not None else {"query": "robot"}}
        headers = {**ACCEPT, "X-Real-IP": ip}
        if era == "modern":
            headers.update({"MCP-Protocol-Version": MODERN, "Mcp-Method": "tools/call",
                            "Mcp-Name": name})
            params["_meta"] = META
        else:
            headers["MCP-Protocol-Version"] = "2025-06-18"
        r = archive.post("/mcp", headers=headers,
                         json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params})
        return r.json()["result"]

    assert not call("203.0.113.1")["isError"]
    assert not call("203.0.113.1")["isError"]
    limited = call("203.0.113.1")
    assert limited["isError"] and "Too many archive searches" in limited["content"][0]["text"]
    assert not call("203.0.113.2")["isError"]     # another client, its own bucket
    # The limited client's other tools are not in that bucket.
    assert not call("203.0.113.1", "get_latest_edition", {})["isError"]


def test_search_archive_survives_the_largest_date(archive):
    # 9999-12-31 + 1 day overflows; it is simply no upper bound.
    result = _call(archive, "search_archive", {"query": "robot", "to_date": "9999-12-31"})
    assert result["isError"] is False
    assert result["structuredContent"]["total"] == 1



def test_list_editions_summaries_carry_each_storys_why_it_matters(archive):
    result = _call(archive, "list_editions", {"from_date": "2026-09-28", "to_date": "2026-09-28",
                                              "detail": "summaries"})
    text = result["content"][0]["text"]
    assert "  - Senate hearing on export controls\n    Chips to China.\n    source: https://src.example/2026-09-28/1" in text
    plain = _call(archive, "list_editions", {"from_date": "2026-09-28", "to_date": "2026-09-28"})
    assert "Chips to China." not in plain["content"][0]["text"]
    # summaries default to a week and cap at a month
    from server import mcp_tools as t
    capped = _call(archive, "list_editions", {"detail": "summaries", "limit": 500})
    assert len(capped["structuredContent"]["editions"]) <= t.SUMMARIES_MAX


def test_the_vibes_column_is_attributed_to_the_digest(client):
    _seed([(date(2026, 10, 2), [("A story", "Why.")], {"vibes": "I think this matters."})])
    text = _call(client, "get_latest_edition")["content"][0]["text"]
    assert "CLAUDE'S VIBES (the digest's closing opinion column" in text
    assert "attribute its views to the digest)" in text
    assert "I think this matters." in text


def test_a_heading_only_search_hit_is_not_printed_twice(archive):
    result = _call(archive, "search_archive", {"query": "\"Gemini 4 Argon\"", "section": "releases"})
    text = result["content"][0]["text"]
    assert text.count("Gemini 4 Argon") == 1
    assert "restricted preview" in text   # the release's note, not its name again


def test_raw_feed_explains_an_empty_window_and_shows_fetch_times(client):
    async def add():
        async with db.session_scope() as s:
            s.add(Item(url="https://x.com/a/status/1", relevance_score=50, categories={},
                       title="https://t.co/AbC123 Big launch today https://t.co/XyZ",
                       status=ItemStatus.SCORED,
                       fetched_at=datetime.now(timezone.utc) - timedelta(hours=10)))
            for n in range(3):
                s.add(Item(url=f"https://arxiv.org/abs/{n}", relevance_score=30, categories={},
                           title=f"Paper {n}", status=ItemStatus.SCORED,
                           summary="arXiv:2610.00001v1 Announce Type: new Abstract: We study things.",
                           fetched_at=datetime.now(timezone.utc) - timedelta(hours=10)))
    asyncio.run(add())
    empty = _call(client, "get_raw_feed", {"hours": 6})
    text = empty["content"][0]["text"]
    assert "ingested once a day" in text and "the most recent fetch was" in text
    assert WINDOW_RE.search(text)
    assert "Try hours=24." in text
    full = _call(client, "get_raw_feed", {"hours": 24, "limit": 2})
    text = full["content"][0]["text"]
    assert text.startswith("2 of 4 AI-related item(s)")
    # The window is spelled out: no model has to work out "now" itself.
    assert WINDOW_RE.search(text)
    assert "- Big launch today\n" in text and "t.co" not in text
    assert "fetched 20" in text and "UTC" in text
    assert full["structuredContent"]["total"] == 4
    papers = _call(client, "get_raw_feed", {"hours": 24})["content"][0]["text"]
    assert "We study things." in papers and "Announce Type" not in papers


def test_raw_feed_pages_through_the_whole_window(client):
    """A 48h window held 537 items and the cap left the rest unreachable
    (2026-10-18 demo recording). Tied scores and fetch times on purpose: OFFSET
    paging without a total order overlaps and skips."""
    fetched = datetime.now(timezone.utc) - timedelta(hours=3)

    async def add():
        async with db.session_scope() as s:
            for n in range(7):
                s.add(Item(url=f"https://raw.example/p{n}", title=f"Paper {n}", relevance_score=45,
                           categories={}, status=ItemStatus.SCORED, fetched_at=fetched))
    asyncio.run(add())
    seen = []
    for page, (count, has_more) in enumerate([(3, True), (3, True), (1, False)], start=1):
        result = _call(client, "get_raw_feed", {"hours": 24, "limit": 3, "page": page})
        data, text = result["structuredContent"], result["content"][0]["text"]
        assert (len(data["items"]), data["page"], data["has_more"], data["total"]) == (
            count, page, has_more, 7)
        assert (f"call again with page={page + 1}" in text) is has_more
        seen += [i["url"] for i in data["items"]]
    assert "Items 4–6 of 7" in _call(
        client, "get_raw_feed", {"hours": 24, "limit": 3, "page": 2})["content"][0]["text"]
    assert sorted(seen) == sorted(f"https://raw.example/p{n}" for n in range(7))

    past = _call(client, "get_raw_feed", {"hours": 24, "limit": 3, "page": 4})
    assert past["isError"] is False
    assert "Page 4 is past the end" in past["content"][0]["text"]
    assert "the last page is 3" in past["content"][0]["text"]
    assert past["structuredContent"] == {"items": [], "total": 7, "page": 4, "has_more": False,
                                         "text": past["content"][0]["text"]}
    # The clamp is advertised, so a client can't loop on a silently clamped page.
    page_schema = mcp_tools.TOOLS["get_raw_feed"]["definition"]["inputSchema"]["properties"]["page"]
    assert page_schema["maximum"] == mcp_tools.RAW_MAX_PAGE



def test_the_json_search_api_blanks_a_snippet_that_repeats_the_heading(client):
    _seed([(date(2026, 10, 7), [("A story", "Why.")],
            {"releases": [{"name": "Mistral Large 4", "url": "https://mistral.ai/l4", "note": ""}]})])
    r = client.get("/api/archive/search", params={"q": "\"Mistral Large 4\"", "section": "releases"})
    [match] = r.json()["results"][0]["matches"]
    assert match["heading"] == "Mistral Large 4" and match["snippet"] == ""



def test_list_editions_returns_a_whole_month_by_default(client):
    """'What happened in July?' — a 31-day month in one call, no limit given."""
    _seed([(date(2026, 7, d), [(f"Story {d}", "Why.")], {}) for d in range(1, 32)])
    result = _call(client, "list_editions", {"from_date": "2026-07-01", "to_date": "2026-07-31"})
    assert len(result["structuredContent"]["editions"]) == 31
    assert result["structuredContent"]["has_more"] is False
