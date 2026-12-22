"""The public MCP server — the `mcp` feature (ChatGPT plugin + Claude connector).

``POST /mcp`` speaks the Model Context Protocol over Streamable HTTP, so AI
assistants can read the archive the way a reader browses it: today's edition,
any past day, a timeline of editions, full-text search, the raw feed
(``server/mcp_tools.py``), plus MCP Events — ChatGPT can subscribe to
``edition.published`` and we POST it a signed webhook when an edition goes out
(``ai_news/mcp_events.py``; the delivery loop starts with the app).

Protocol: the official ``mcp`` SDK's low-level ``Server`` behind its
``StreamableHTTPSessionManager``, which serves BOTH protocol eras on one
endpoint — the 2025 handshake (``initialize``; what claude.ai and most
clients still send) and 2026-07-28 (stateless, ``server/discover``). Both
advertise MCP Events, which ChatGPT takes over either. Stateless + JSON
responses: every request stands alone, nothing streams.

No authentication: the data is the public archive. The MCP Events draft
reserves webhook subscriptions for authenticated principals; without one,
the callback URL (ChatGPT's own, unguessable) plus a verified challenge — and
re-verification whenever the signing secret changes — is the identity
(``mcp_events.subscribe``). OAuth discovery routes deliberately 404.

The endpoint is wrapped (``_McpEndpoint``) for what the SDK leaves to the
host: a per-client rate limit, CORS for browser-based clients (this endpoint reads no cookie or
credential, and the comment sign-in cookie is never sent to a ``*``
response, so ``*`` is safe), and 405 for GET/DELETE — the legacy
stateless path would otherwise hold a GET open as an SSE stream that never
sends anything.

Also here: ``/.well-known/openai-apps-challenge`` (the OpenAI submission
portal's domain-verification token, ``config.OPENAI_APPS_CHALLENGE``),
``/llms.txt`` (the site described for AI agents) and ``/connect`` (how a
person adds the server to their assistant — the directories' documentation
URL).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
from typing import Any

import mcp.types as mcp_types
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from mcp.server import Server, ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.exceptions import MCPError
from pydantic import ConfigDict, Field
from starlette.routing import Route

from ai_news import config, mcp_events
from ai_news.db import session_scope
from ai_news.features import register_feature
from server import mcp_tools, templates
from server.routes import _client_ip, _RateLimiter

logger = logging.getLogger(__name__)

router = APIRouter()

MCP_PATH = "/mcp"
SERVER_NAME = "integuide-ai-news"
SERVER_VERSION = "1.0.0"

# What these tools are for, in one line: it opens the instructions and is the
# server's description. It leads with what a user can find out and names the
# kinds of news covered, not the publication: a client that defers tools shows
# its model little more than a line like this, and there the wording decides
# whether a question about AI news reaches us (docs/mcp.md, "The first line").
PURPOSE = (
    "Find out what's happening in AI, now or on any date since mid-2026: model "
    "releases, research, companies, policy and safety, with links to the sources."
)

# OpenAI asks that the first 512 characters stand alone (its custom MCP server
# guide, read 2026-12-22), so what the tools are, and aren't, comes before which
# one to call.
INSTRUCTIONS = (
    f"{PURPOSE} The answers come from Integuide AI News, a curated daily digest "
    "(one each morning, Sydney time) and its archive. Integuide AI News is "
    "assembled and edited by AI; the linked sources are authoritative. It is a "
    "selection, not all AI news: a search that finds nothing doesn't mean nothing "
    "happened. Not for news outside AI, or for how to use or build with AI. "
    "For what's new, call get_latest_edition. For when something happened or how a "
    "story developed, use search_archive (section=\"releases\" for model launches); "
    "for a period, list_editions; then get_edition for a full day. get_raw_feed is "
    "the uncurated firehose: use it only for breadth or items too recent for the "
    "digest. Cite the edition and source links you rely on."
)

# Calls per client address per minute. AI platforms call from shared egress
# addresses, so this is an abuse ceiling, not a per-user quota.
_limiter = _RateLimiter(max_hits=600, window_s=60)
# search_archive is the one tool doing real CPU (it scans the corpus, and a
# miss runs the "did you mean" pass): its own, tighter bucket — the web
# search's 60/min doubled, since an AI platform's egress address carries
# many users.
_search_limiter = _RateLimiter(max_hits=120, window_s=60)
SEARCH_LIMITED_TEXT = "Too many archive searches from this connection; wait a minute and try again."

# The calling client's address (routes._client_ip), set by _McpEndpoint for
# the handlers below. A contextvar rather than a header: the SDK's legacy
# path gives handlers no request headers, but its per-request task copies
# the context it was started from.
_request_ip: contextvars.ContextVar[str] = contextvars.ContextVar("mcp_request_ip", default="unknown")


# --- tools ----------------------------------------------------------------------


async def _list_tools(ctx: ServerRequestContext, params) -> mcp_types.ListToolsResult:
    return mcp_types.ListToolsResult(
        tools=[mcp_types.Tool.model_validate(t["definition"]) for t in mcp_tools.TOOLS.values()]
    )


async def _call_tool(ctx: ServerRequestContext, params: mcp_types.CallToolRequestParams) -> mcp_types.CallToolResult:
    if params.name not in mcp_tools.TOOLS:
        raise MCPError(mcp_types.INVALID_PARAMS, f"Unknown tool: {params.name}")
    if params.name == "search_archive" and not _search_limiter.allow(_request_ip.get()):
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=SEARCH_LIMITED_TEXT)], is_error=True,
        )
    try:
        async with session_scope() as session:
            result = await mcp_tools.call_tool(session, params.name, dict(params.arguments or {}))
    except Exception:
        logger.exception("MCP tool %s failed", params.name)
        result = mcp_tools.ToolResult(
            "The archive is temporarily unavailable; please try again shortly.", is_error=True,
        )
    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=result.text)],
        # The readable text rides structuredContent too: a client may build
        # the tool result from either channel, and one that takes this one
        # (Claude Code) otherwise gets titles and links with nothing to
        # answer from. Added here, at the wire, so the two can never differ.
        structured_content=None if result.is_error else {**result.structured, "text": result.text},
        is_error=result.is_error,
    )


# --- events -----------------------------------------------------------------------


class _EventsParams(mcp_types.RequestParams):
    """Raw params for the events methods. Typed loosely on purpose: the
    domain layer validates them and answers with a specific message, where a
    pydantic failure here would surface as a bare "invalid params"."""

    model_config = ConfigDict(extra="allow")

    name: Any = None
    arguments: Any = None
    delivery: Any = None
    cursor: Any = None
    ttl_ms: Any = Field(default=None, alias="ttlMs")


def _raw(params: _EventsParams) -> dict:
    raw = {k: getattr(params, k) for k in ("name", "arguments", "delivery", "cursor")}
    if "ttl_ms" in params.model_fields_set:
        raw["ttlMs"] = params.ttl_ms
    return raw


async def _events_list(ctx: ServerRequestContext, params: _EventsParams) -> dict:
    return mcp_events.list_events()


async def _events_subscribe(ctx: ServerRequestContext, params: _EventsParams) -> dict:
    try:
        async with session_scope() as session:
            return await mcp_events.subscribe(session, _raw(params))
    except mcp_events.EventError as exc:
        raise MCPError(exc.code, exc.message, exc.data) from None


async def _events_unsubscribe(ctx: ServerRequestContext, params: _EventsParams) -> dict:
    try:
        async with session_scope() as session:
            return await mcp_events.unsubscribe(session, _raw(params))
    except mcp_events.EventError as exc:
        raise MCPError(exc.code, exc.message, exc.data) from None


async def _advertise_events(ctx: ServerRequestContext, call_next):
    """Server middleware: put ``events`` in the capabilities that ``initialize``
    and ``server/discover`` return. OpenAI's MCP Events guide (read 2026-12-21)
    says ChatGPT takes events over either era: "For MCP versions that use
    initialization, add events to the capabilities returned by the initialize
    response"; until then only ``server/discover`` carried it, so a ChatGPT
    that connected with ``initialize`` saw no events. The SDK has no events
    capability of its own and drops unknown fields from the typed
    capabilities, so it goes on the serialised result."""
    result = await call_next(ctx)
    if ctx.method in ("initialize", "server/discover"):
        if hasattr(result, "model_dump"):
            result = result.model_dump(by_alias=True, exclude_none=True)
        if isinstance(result, dict):
            result.setdefault("capabilities", {})["events"] = {}
    return result


def build_server() -> Server:
    server = Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        title="Integuide AI News",
        description=PURPOSE,
        instructions=INSTRUCTIONS,
        website_url=config.APP_BASE_URL,
        # The square tile, PNG first: the spec only requires clients to render
        # PNG and JPEG (SVG is optional), and the PNG is the plugin's logo.png.
        icons=[
            mcp_types.Icon(src=f"{config.APP_BASE_URL}/static/icon-512.png",
                           mime_type="image/png", sizes=["512x512"]),
            mcp_types.Icon(src=f"{config.APP_BASE_URL}/static/logo-square.svg",
                           mime_type="image/svg+xml", sizes=["any"]),
        ],
        on_list_tools=_list_tools,
        on_call_tool=_call_tool,
    )
    server.add_request_handler("events/list", _EventsParams, _events_list)
    server.add_request_handler("events/subscribe", _EventsParams, _events_subscribe)
    server.add_request_handler("events/unsubscribe", _EventsParams, _events_unsubscribe)
    server.middleware.append(_advertise_events)
    return server


_server = build_server()


# --- the endpoint ------------------------------------------------------------------


class _State:
    manager: StreamableHTTPSessionManager | None = None
    stack: contextlib.AsyncExitStack | None = None
    dispatcher: asyncio.Task | None = None
    stop: asyncio.Event | None = None


_state = _State()

_CORS = [
    (b"access-control-allow-origin", b"*"),
    (b"access-control-expose-headers", b"Mcp-Session-Id, MCP-Protocol-Version"),
]
_PREFLIGHT = [
    *_CORS,
    (b"access-control-allow-methods", b"POST, OPTIONS"),
    (b"access-control-allow-headers", b"*"),
    (b"access-control-max-age", b"86400"),
]


async def _plain(send, status: int, body: bytes, headers: list, content_type=b"application/json") -> None:
    await send({
        "type": "http.response.start", "status": status,
        "headers": [(b"content-type", content_type), (b"content-length", str(len(body)).encode()), *headers],
    })
    await send({"type": "http.response.body", "body": body})


class _McpEndpoint:
    """ASGI wrapper around the SDK's session manager (see the module doc)."""

    async def __call__(self, scope, receive, send) -> None:
        method = scope["method"]
        if method == "OPTIONS":
            await _plain(send, 204, b"", _PREFLIGHT)
            return
        if method != "POST":
            await _plain(send, 405, b"", [*_CORS, (b"allow", b"POST, OPTIONS")])
            return
        ip = _client_ip(Request(scope))
        if not _limiter.allow(ip):
            body = json.dumps({
                "jsonrpc": "2.0", "id": None,
                "error": {"code": -32000, "message": "Too many requests; try again in a minute."},
            }).encode()
            await _plain(send, 429, body, [*_CORS, (b"retry-after", b"60")])
            return
        manager = _state.manager
        if manager is None:
            await _plain(send, 503, b"", _CORS)
            return

        async def send_with_cors(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *_CORS]}
            await send(message)

        token = _request_ip.set(ip)
        try:
            await manager.handle_request(scope, receive, send_with_cors)
        finally:
            _request_ip.reset(token)


_endpoint = _McpEndpoint()
# Exact paths, no Mount: a Mount answers the bare path with a 307 to "/mcp/",
# and a redirected POST is one more thing a client can get wrong.
for _path in (MCP_PATH, MCP_PATH + "/"):
    router.routes.append(Route(_path, endpoint=_endpoint, methods=["GET", "POST", "DELETE", "OPTIONS"],
                               include_in_schema=False))


@router.get("/.well-known/openai-apps-challenge", include_in_schema=False)
async def openai_apps_challenge():
    """The OpenAI plugin portal's domain-verification token (it fetches this
    URL and compares). Unset → 404, like any route we don't serve."""
    if not config.OPENAI_APPS_CHALLENGE:
        return Response(status_code=404)
    return PlainTextResponse(config.OPENAI_APPS_CHALLENGE)


LLMS_TXT = f"""# Integuide AI News

> A daily digest of the most important AI developments — frontier model releases, notable research, AI policy, safety and governance — each story with a short explanation of why it matters and links to its sources. The archive is a day-by-day record of what happened in AI since mid-2026.

Integuide AI News is assembled and edited by AI, and each edition is sent to a person for review before it goes out; the linked sources are authoritative.

## For AI assistants

- [How to connect]({{base}}/connect): adding the server to ChatGPT, Claude, Claude Code and other MCP clients
- [MCP server]({{base}}{MCP_PATH}): Streamable HTTP, no authentication. Find out what's happening in AI, now or on any date since mid-2026, with links to the sources. Tools: get_latest_edition, get_edition, list_editions, search_archive, get_raw_feed. ChatGPT can also subscribe to the `edition.published` event (MCP Events) to be told when a new edition is out.

## Read the digest

- [Latest edition]({{base}}/): the newest edition on the home page
- [Archive]({{base}}/archive): every past edition, one page each; `/archive/YYYY-MM-DD` goes to that date's edition (Sydney dates)
- [Archive search]({{base}}/archive/search?q=example): full-text search (`q`, `sort=newest|oldest|relevance`, `section=stories|takes|releases|checkins|vibes`, `after:`/`before:` date operators in the query)
- [Atom feed]({{base}}/feed.xml): the newest editions in full

## JSON API

- [{{base}}/api/latest]({{base}}/api/latest): the newest edition (plain text and HTML)
- [{{base}}/api/archive]({{base}}/api/archive): every edition's date, subject and id
- `{{base}}/api/archive/YYYY-MM-DD` (a Sydney date, or an edition id from the list above): one edition, in the same shape as /api/latest
- [{{base}}/api/archive/search?q=]({{base}}/api/archive/search?q=example): the archive search as JSON
- [{{base}}/api/raw?hours=24]({{base}}/api/raw?hours=24): the raw feed — every AI-related item ingested in the window, uncurated (up to 1000 per response: `total` counts the window, `offset` pages)
- [{{base}}/openapi.json]({{base}}/openapi.json): the OpenAPI schema for the routes above

## Optional

- [Sources]({{base}}/sources): the publications, labs, forums and accounts the digest reads
- [Privacy]({{base}}/privacy) · [Terms]({{base}}/terms)
"""


@router.api_route("/llms.txt", methods=["GET", "HEAD"], include_in_schema=False)
async def llms_txt():
    return PlainTextResponse(
        LLMS_TXT.replace("{base}", config.APP_BASE_URL),
        headers={"Cache-Control": "public, max-age=3600"},
    )


CONNECT_PATH = "/connect"

# The documentation page both directories ask for, and the page to point a
# reader at: how to add the server to each assistant, what it can do.
# Change this text, the title or the description and `templates.CONNECT_UPDATED`
# (the page's sitemap lastmod) moves with it, to the day the change ships: a
# test pins the date and a digest of the three together.
CONNECT_HTML = """
<article class="card legal">
<h1>Use Integuide AI News in your AI assistant</h1>
<p>Ask ChatGPT, Claude or any assistant that supports the Model Context
Protocol (MCP) what's happening in AI: what's new today, what happened on a
given day or over a month, when a model was released, how a story developed.
It answers from Integuide AI News and its archive, which starts in mid-2026,
with links to every source. No account needed.</p>
<p>Server address: <code>{base}/mcp</code></p>

<h2>Add it</h2>
<h3>Claude</h3>
<p>In Claude, open <strong>Customize &rsaquo; Connectors</strong>, choose
<strong>Add custom connector</strong>, paste the server address above and
click <strong>Add</strong>. No sign-in is needed. On a Team or Enterprise plan,
an Owner adds it under <strong>Organization settings &rsaquo;
Connectors</strong>.</p>
<h3>Claude Code</h3>
<pre><code>claude mcp add --transport http integuide-ai-news {base}/mcp</code></pre>
<h3>ChatGPT</h3>
<p>In ChatGPT, open <strong>Plugins</strong>, choose <strong>+</strong> then
<strong>Add custom MCP server</strong>, paste the server address above, leave
authentication off and choose <strong>Create as a plugin</strong>. Your account
or workspace may not allow custom servers.</p>
<h3>Other assistants</h3>
<p>Any MCP client that supports the Streamable HTTP transport can use the
server address above.</p>

<h2>What it can do</h2>
<ul>
<li><strong>Today's edition</strong> — the newest digest in full.</li>
<li><strong>Any past day</strong> — the edition for a date.</li>
<li><strong>A timeline</strong> — every edition's headlines over a period.</li>
<li><strong>Archive search</strong> — find when something happened, or follow
a story; search just the notable releases, stories, quick takes or
follow-ups.</li>
<li><strong>The raw feed</strong> — every AI-related item collected in the
last hours or days, uncurated.</li>
</ul>

<h2>Get told about new editions</h2>
<p>In ChatGPT, where it offers notifications, ask with the plugin enabled:
<em>"Tell me when a new Integuide AI News edition is published"</em>, or add a
topic: <em>"…whenever it covers AI chips"</em>. In Claude, create a scheduled task:
<em>"Every weekday at 10am, use Integuide AI News to get the latest edition and
summarise anything about AI policy."</em></p>

<h2>Try asking</h2>
<ul>
<li>What are the most important AI stories today?</li>
<li>What happened in AI last week?</li>
<li>When did Google release Gemini 4 Argon?</li>
<li>How has the story about AI export controls developed this year?</li>
</ul>

<p class="muted">Integuide AI News is assembled and edited by AI; the linked
sources are authoritative. See the <a href="/privacy">privacy policy</a> and
<a href="/terms">terms</a>. Questions: <a href="/#contact">contact us</a>.</p>
</article>
"""


# What a search result shows of this page. Until 2026-11-13 the title was
# "Use it in your AI assistant" and neither it nor the description said what
# "it" was: the page drew impressions and no clicks, and every query Search
# Console showed for the site that fits it was
# someone connecting a different product to Claude or ChatGPT.
# Both now lead with what is being connected: an MCP server for AI news.
CONNECT_TITLE = "AI news MCP server for ChatGPT and Claude · Integuide AI News"
CONNECT_DESCRIPTION = (
    "The Integuide AI News MCP server: ask ChatGPT, Claude or any MCP assistant about the "
    "AI news — today's edition, any past day, the archive. No account needed."
)


@router.get(CONNECT_PATH, response_class=HTMLResponse)
async def connect_page():
    return HTMLResponse(
        templates.page_shell(
            CONNECT_TITLE,
            CONNECT_HTML.replace("{base}", config.APP_BASE_URL),
            description=CONNECT_DESCRIPTION,
            canonical=f"{config.APP_BASE_URL}{CONNECT_PATH}",
        )
    )


# --- lifecycle ----------------------------------------------------------------------


async def _startup(app: FastAPI) -> None:
    # A fresh manager per app start: run() is once-per-instance, and the test
    # suite starts the app many times in one process.
    stack = contextlib.AsyncExitStack()
    manager = StreamableHTTPSessionManager(
        app=_server,
        json_response=True,
        stateless=True,
        # DNS-rebinding protection guards servers with ambient authority on
        # a local port; this one is public, unauthenticated and behind nginx
        # (whose Host the default allowlist would refuse with a 421).
        security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    await stack.enter_async_context(manager.run())
    _state.manager, _state.stack = manager, stack
    if config.MCP_EVENTS_DISPATCH:
        _state.stop = asyncio.Event()
        _state.dispatcher = asyncio.create_task(mcp_events.run_dispatcher(_state.stop))


async def _shutdown(app: FastAPI) -> None:
    if _state.dispatcher is not None:
        _state.stop.set()
        try:
            await asyncio.wait_for(_state.dispatcher, timeout=15)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            _state.dispatcher.cancel()
        _state.dispatcher = _state.stop = None
    if _state.stack is not None:
        await _state.stack.aclose()
    _state.manager = _state.stack = None


register_feature("mcp", router, on_startup=_startup, on_shutdown=_shutdown)
