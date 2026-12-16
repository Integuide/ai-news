#!/usr/bin/env python
"""Walkthrough of the public MCP server — the ChatGPT plugin / Claude connector.

Drives the REAL app through its real endpoint (POST /mcp, via Starlette's
TestClient) over a throwaway SQLite archive, so you can read exactly what an
AI assistant sees and what a subscriber's callback receives:

  FLOW MAP   the stages, the branch points, which example covers which path
  PART 1     the catalogue: handshake (both protocol eras), server instructions,
             every tool definition, the event definition
  PART 2     every tool, called the way a model calls it — full text output +
             the structured ids — including the error paths
  PART 3     MCP Events end to end against a fake receiver: subscribe (the
             signed challenge), refresh, re-key, refusals, an edition is
             published, dispatch, the signed delivery (verified independently),
             topic filtering, retry/backoff, 410, unsubscribe — with the
             subscriptions table printed after every mutating stage
  PART 4     the callback guard's decision table
  PART 5     OPTIONAL live: one pinned, signed POST to httpbin.org over real
             DNS + TLS (WALKTHROUGH_LIVE=1)

Offline + deterministic by default: DNS and the receiver are faked through
``webhooks._getaddrinfo`` / ``webhooks.set_transport_factory``; the clock
through ``mcp_events._now``. Output also lands in scripts/output/.

Run:  python scripts/walkthrough_mcp.py
      WALKTHROUGH_LIVE=1 python scripts/walkthrough_mcp.py
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402
from sqlalchemy import select  # noqa: E402

from ai_news import config, db, mcp_events, webhooks  # noqa: E402
from ai_news.models import Issue, IssueStatus, Item, ItemStatus, McpEventSubscription  # noqa: E402

# --- output helpers -------------------------------------------------------------

_output_file = None


def _write(text: str = "") -> None:
    print(text)
    if _output_file:
        _output_file.write(text + "\n")


def section(title: str) -> None:
    _write()
    _write("=" * 80)
    _write(f"  {title}")
    _write("=" * 80)
    _write()


def subsection(title: str) -> None:
    _write()
    _write("-" * 80)
    _write(f"  {title}")
    _write("-" * 80)
    _write()


def label(name: str, value: str = "") -> None:
    _write(f"  {name}: {value}" if value else f"  {name}")


def block(text: str, indent: str = "    ") -> None:
    for line in str(text).split("\n"):
        _write(indent + line)


def pretty(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


# --- fixtures: archive, clock, DNS, receiver -------------------------------------------

BASE = "https://news.integuide.com"
T0 = datetime(2026, 10, 2, 0, 0, tzinfo=timezone.utc)   # "now" at the start of PART 3
SECRET = "whsec_" + base64.b64encode(b"chatgpt-signing-key-0001").decode()
SECRET_2 = "whsec_" + base64.b64encode(b"chatgpt-signing-key-0002").decode()
CALLBACK = "https://receiver.chatgpt.example/mcp-events/cb_7f3a9"
CALLBACK_TOPIC = "https://receiver.chatgpt.example/mcp-events/cb_robotics"

EDITIONS = [
    (date(2026, 9, 28), [
        ("A lab ships a frontier model that tops the coding evals",
         "The new model leads SWE-bench and agentic coding benchmarks; the system card "
         "flags elevated cyber capability."),
        ("Senate hearing on chip export controls",
         "Senators pressed the Commerce Department on GPUs reaching China through "
         "third countries."),
    ], {}),
    (date(2026, 9, 29), [
        ("Humanoid robot startup raises $1.2bn",
         "Robotics funding keeps climbing as warehouse pilots move to production."),
    ], {"releases": [{"name": "Gemini 4 Argon", "url": "https://blog.google/gemini-4-argon",
                      "kind": "frontier · restricted preview", "aa_score": "", "cost": "",
                      "note": "Google's first new top-tier model in months, for vetted cyber defenders."}],
        "quick_takes": [{"title": "On eval saturation", "url": "https://x.com/someone/status/1",
                         "quote": "Every benchmark we built in 2025 is saturated.\nWe need new ones.",
                         "author": "A Researcher", "affiliation": "A Lab", "source_name": "X"}]}),
    (date(2026, 10, 1), [
        ("EU publishes AI Act guidance for general-purpose models",
         "The Commission's guidance sets out how providers should document training data."),
    ], {}),
]


class Clock:
    now = T0


CLOCK = Clock()

DNS = {"default": ["93.184.216.34"], "internal.example.com": ["10.0.0.7"],
       "mixed.example.com": ["93.184.216.34", "127.0.0.1"]}


async def fake_getaddrinfo(host):
    return DNS.get(host, DNS["default"])


class Receiver:
    """Stands in for ChatGPT's callback: echoes challenges, records events;
    ``mode`` switches it to failing answers."""

    def __init__(self):
        self.log: list[httpx.Request] = []
        self.mode = "ok"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.log.append(request)
        body = json.loads(request.content or b"{}")
        if self.mode == "no-echo" and body.get("type") == "verification":
            return httpx.Response(200, json={"challenge": "something else"})
        if self.mode in ("503", "410"):
            return httpx.Response(int(self.mode))
        if body.get("type") == "verification":
            return httpx.Response(200, json={"challenge": body["challenge"]})
        return httpx.Response(202)


RECEIVER = Receiver()


def verify_signature(request: httpx.Request, secret: str) -> bool:
    """An independent Standard Webhooks check — the receiver's side."""
    key = base64.b64decode(secret.removeprefix("whsec_"))
    signed = (f"{request.headers['webhook-id']}.{request.headers['webhook-timestamp']}.".encode()
              + request.content)
    want = "v1," + base64.b64encode(hmac.new(key, signed, hashlib.sha256).digest()).decode()
    return want in request.headers["webhook-signature"].split(" ")


def show_request(request: httpx.Request, secrets_to_check=(SECRET,)) -> None:
    label("connect to", f"{request.url.host} (pinned)  sni={request.extensions.get('sni_hostname')}")
    for h in ("host", "webhook-id", "webhook-timestamp", "webhook-signature",
              "x-mcp-subscription-id", "accept-encoding"):
        label(f"  {h}", request.headers.get(h, "—"))
    for s in secrets_to_check:
        name = {SECRET: "SECRET (first key)", SECRET_2: "SECRET_2 (re-keyed)"}.get(s, s[:14])
        label(f"  signature valid for {name}", str(verify_signature(request, s)))
    label("body")
    block(pretty(json.loads(request.content)), "      ")


def subs_table() -> None:
    async def rows():
        async with db.session_scope() as s:
            return (await s.execute(select(McpEventSubscription).order_by(McpEventSubscription.created_at))).scalars().all()

    found = asyncio.run(rows())
    if not found:
        _write("    (mcp_event_subscriptions is empty)")
        return
    _write(f"    {'key':16} {'topic':10} {'callback':28} {'secret':10} {'expires':17} "
           f"{'delivered_through':17} {'att':3} {'fail':4} {'last':6} next_attempt")
    for r in found:
        def ts(d):
            return mcp_events.to_utc(d).strftime("%m-%d %H:%M:%S") if d else "—"
        _write(
            f"    {r.subscription_key[:16]:16} {(r.arguments or {}).get('topic', '—'):10} "
            f"{r.callback_url[-28:]:28} {r.secret[6:16]:10} {ts(r.expires_at):17} "
            f"{ts(r.delivered_through):17} {r.attempts:<3} {r.failed_editions:<4} "
            f"{(r.last_status or '—'):6} {ts(r.next_attempt_at)}"
        )


def seed(editions, sent_hour=23) -> list[Issue]:
    async def go():
        out = []
        async with db.session_scope() as s:
            for run_date, stories, extra in editions:
                sent_at = extra.pop("sent_at", None) or (
                    datetime.combine(run_date, datetime.min.time(), tzinfo=timezone.utc)
                    - timedelta(days=1) + timedelta(hours=sent_hour))
                issue = Issue(run_date=run_date, status=IssueStatus.SENT,
                              subject="Digest: " + ", ".join(t for t, _ in stories[:2]),
                              sent_at=sent_at, item_count=len(stories), **extra)
                s.add(issue)
                await s.flush()
                for pos, (title, blurb) in enumerate(stories):
                    s.add(Item(url=f"https://source.example/{run_date}/{pos}", title=title, blurb=blurb,
                               relevance_score=80 - pos, categories={}, status=ItemStatus.INCLUDED,
                               issue_id=issue.id, position=pos))
                out.append(issue)
        return out
    return asyncio.run(go())


def dispatch(now: datetime) -> None:
    async def go():
        async with db.session_scope() as s:
            return await mcp_events.dispatch_once(s, now=now)
    before = len(RECEIVER.log)
    stats = asyncio.run(go())
    label(f"dispatch_once(now={now:%m-%d %H:%M})",
          f"delivered={stats.delivered} skipped={stats.skipped} failed={stats.failed} "
          f"removed={stats.removed}  (POSTs this pass: {len(RECEIVER.log) - before})")


# --- the client ---------------------------------------------------------------------------

META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}}
ACCEPT = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def modern(client, method, params=None, name=None):
    headers = {**ACCEPT, "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": method}
    if name:
        headers["Mcp-Name"] = name
    r = client.post("/mcp", headers=headers,
                    json={"jsonrpc": "2.0", "id": 1, "method": method, "params": {**(params or {}), "_meta": META}})
    return r.json()


def call(client, tool, args):
    subsection(f"tools/call {tool}  {json.dumps(args, ensure_ascii=False)}")
    result = modern(client, "tools/call", {"name": tool, "arguments": args}, name=tool)
    if "error" in result:
        label("JSON-RPC error", pretty(result["error"]))
        return
    res = result["result"]
    label("isError", str(res.get("isError")))
    label("content[0].text  (what the model reads)")
    block(res["content"][0]["text"])
    # structuredContent repeats the text above as its `text` field (a client
    # may read either channel); printed once, and flagged if they ever differ.
    sc = res.get("structuredContent")
    same = isinstance(sc, dict) and sc.get("text") == res["content"][0]["text"]
    label("structuredContent  (ids the model can reuse"
          + (" + `text`: the text above, identical)" if same else ")"))
    block(pretty({k: v for k, v in sc.items() if k != "text"} if same else sc))


# --- parts --------------------------------------------------------------------------------


def flow_map() -> None:
    section("FLOW MAP")
    block("""TOOLS (read-only)   POST /mcp → _McpEndpoint (405 non-POST · CORS · 600/min/IP)
                    → SDK session manager: MCP-Protocol-Version header picks the era
                        absent / 2025-xx → legacy handshake (initialize, tools/*)
                        2026-07-28      → stateless (server/discover, tools/*, events/*)
                    → mcp_routes._call_tool → mcp_tools.<tool>(session, args)
                        bad args        → isError result the model can fix   [ex 2.9-2.11]
                        unknown tool    → JSON-RPC -32602                      [ex 2.12]

EVENTS              events/subscribe → canonical_arguments → _delivery (whsec_ check)
                    → check_callback_url (https, :443, no userinfo, a name)    [PART 4]
                    → site allowlist (if set) · per-site + overall capacity caps
                    → row exists & same secret & verified < 7 d ?  skip challenge [ex 3.3]
                      else verify_callback: signed challenge → must echo         [ex 3.1, 3.4]
                         refused URL / private DNS / no echo → -32015 + reason   [ex 3.5]
                    → insert (or refresh/re-key) mcp_event_subscriptions
                    dispatcher (web process, every 60 s): sweep expired
                    → newest visible edition newer than any watermark?  no → done [ex 3.6]
                    → per due subscription: oldest edition > watermark (≤ 48 h old),
                      POSTed in per-site lanes, each outcome committed as it lands
                         topic set & no match → watermark moves, nothing sent    [ex 3.8]
                         POST signed event → 2xx: watermark moves               [ex 3.7, 3.8]
                                           → 5xx/timeout: backoff 1m,5m,15m,1h,3h [ex 3.9]
                                           → 410: subscription deleted          [ex 3.10]
                    events/unsubscribe → row deleted (idempotent)               [ex 3.11]""")


def part1(client) -> None:
    section("PART 1 — the catalogue an assistant sees")
    subsection("Legacy handshake (claude.ai, most clients): initialize")
    r = client.post("/mcp", headers=ACCEPT, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "walkthrough", "version": "1"}}})
    block(pretty(r.json()["result"]))
    subsection("2026-07-28 (ChatGPT, for events): server/discover — note capabilities.events")
    block(pretty(modern(client, "server/discover")["result"]))
    subsection("tools/list — every definition in full")
    block(pretty(modern(client, "tools/list")["result"]["tools"]))
    subsection("events/list")
    block(pretty(modern(client, "events/list")["result"]))


def part2(client) -> None:
    section("PART 2 — every tool, as a model calls it")
    _write("  Archive seeded: 2026-09-28 (frontier model, export controls), 2026-09-29")
    _write("  (humanoid robots + a Gemini 4 Argon release line + a quick take), 2026-10-01")
    _write("  (EU AI Act guidance); a raw-feed item fetched two hours ago.")
    call(client, "get_latest_edition", {})                                               # 2.1
    call(client, "get_edition", {"date": "2026-09-29"})                                  # 2.2
    call(client, "get_edition", {"date": "2026-09-30"})                                  # 2.3 miss
    call(client, "list_editions", {"from_date": "2026-09-28", "to_date": "2026-09-29"})  # 2.4
    call(client, "list_editions", {"limit": 1})                                          # 2.5 has_more
    call(client, "list_editions", {"from_date": "2026-09-28", "to_date": "2026-09-29",
                                   "detail": "summaries"})                               # 2.5b summaries
    call(client, "search_archive", {"query": "chips"})                                   # 2.6 synonym
    call(client, "search_archive", {"query": "Gemini", "section": "releases"})           # 2.7
    call(client, "search_archive", {"query": "humanod"})                                 # 2.8 typo
    call(client, "search_archive", {"query": "guidance", "to_date": "2026-09-30"})       # 2.9 out of range
    call(client, "get_edition", {"date": "last tuesday"})                                # 2.10 bad arg
    call(client, "search_archive", {"query": "x", "section": "ads"})                     # 2.11 bad enum
    call(client, "delete_edition", {"date": "2026-10-01"})                               # 2.12 unknown tool
    call(client, "get_raw_feed", {"hours": 6})                                           # 2.13
    call(client, "get_raw_feed", {"hours": 6, "limit": 2, "page": 2})                    # 2.13b paged
    call(client, "get_raw_feed", {"hours": 6, "limit": 2, "page": 9})                    # 2.13c past the end
    call(client, "get_raw_feed", {"hours": 1})                                           # 2.14 empty window


def part3(client) -> None:
    section("PART 3 — MCP Events end to end (fake receiver, faked DNS + clock)")
    sub_params = {"name": "edition.published", "arguments": {},
                  "delivery": {"mode": "webhook", "url": CALLBACK, "secret": SECRET}, "cursor": None}

    subsection("3.1  subscribe — the signed challenge, then the row")
    result = modern(client, "events/subscribe", sub_params)
    label("result", pretty(result.get("result") or result.get("error")))
    label("the challenge POST the receiver got:")
    show_request(RECEIVER.log[-1])
    subs_table()

    subsection("3.2  a topic subscription (robotics) on another callback")
    result = modern(client, "events/subscribe", {**sub_params, "arguments": {"topic": "robotics"},
                    "delivery": {"mode": "webhook", "url": CALLBACK_TOPIC, "secret": SECRET}})
    label("result", pretty(result.get("result") or result.get("error")))
    subs_table()

    subsection("3.3  refresh with the same secret, 3 days later — expect NO challenge")
    CLOCK.now = T0 + timedelta(days=3)
    n = len(RECEIVER.log)
    result = modern(client, "events/subscribe", {**sub_params, "ttlMs": 2 * 24 * 3600 * 1000})
    label("result", pretty(result.get("result")))
    label("POSTs to the receiver", str(len(RECEIVER.log) - n))
    subs_table()

    subsection("3.4  re-key: a new secret is always re-verified (signed with the NEW key)")
    n = len(RECEIVER.log)
    result = modern(client, "events/subscribe", {**sub_params, "delivery": {**sub_params["delivery"], "secret": SECRET_2}})
    label("result", pretty(result.get("result")))
    label("POSTs to the receiver", str(len(RECEIVER.log) - n))
    show_request(RECEIVER.log[-1], (SECRET_2, SECRET))
    subs_table()

    subsection("3.5  refusals — each a -32015 / -32602 with a reason, nothing stored")
    cases = [
        ("http callback", {**sub_params, "delivery": {"mode": "webhook", "url": "http://receiver.chatgpt.example/cb", "secret": SECRET}}),
        ("resolves private", {**sub_params, "delivery": {"mode": "webhook", "url": "https://internal.example.com/cb", "secret": SECRET}}),
        ("bad secret", {**sub_params, "delivery": {"mode": "webhook", "url": CALLBACK + "x", "secret": "hunter2"}}),
        ("unknown event", {**sub_params, "name": "edition.deleted"}),
        ("topic: dates only", {**sub_params, "arguments": {"topic": "in:2026"}}),
    ]
    for name, params in cases:
        err = modern(client, "events/subscribe", params).get("error")
        label(f"{name:20}", json.dumps(err))
    RECEIVER.mode = "no-echo"
    err = modern(client, "events/subscribe", {**sub_params, "delivery": {"mode": "webhook", "url": CALLBACK + "_new", "secret": SECRET}}).get("error")
    RECEIVER.mode = "ok"
    label(f"{'callback no echo':20}", json.dumps(err))
    subs_table()

    subsection("3.6  dispatch with no new edition — one cheap query, nothing sent")
    dispatch(CLOCK.now)

    subsection("3.7  an edition is published (A chip story, no robotics) → dispatch")
    seed([(date(2026, 10, 5), [("Nvidia's new export-compliant GPU for China",
                                 "A chip designed to sit just under the control thresholds.")],
           {"sent_at": CLOCK.now + timedelta(hours=1)})])
    n = len(RECEIVER.log)
    dispatch(CLOCK.now + timedelta(hours=1, minutes=1))
    for req in RECEIVER.log[n:]:
        label("delivered:")
        show_request(req, (SECRET_2, SECRET))
    _write("  ↑ the topic subscription was SKIPPED (no robotics) — its watermark still moved:")
    subs_table()

    subsection("3.8  a robotics edition → both subscriptions hear it; the topic one gets matches")
    seed([(date(2026, 10, 6), [("Humanoid robots enter car plants",
                                 "Two automakers sign deployment deals for humanoid robots.")],
           {"sent_at": CLOCK.now + timedelta(days=1)})])
    n = len(RECEIVER.log)
    dispatch(CLOCK.now + timedelta(days=1, minutes=1))
    for req in RECEIVER.log[n:]:
        label(f"delivered to …{req.headers['host']}{req.url.path[-12:]}:")
        show_request(req, (SECRET_2, SECRET))
    subs_table()

    subsection("3.9  the receiver is down (503) → backoff, then it recovers")
    seed([(date(2026, 10, 7), [("Frontier lab publishes a new safety framework",
                                 "Commitments on evaluations before deployment.")],
           {"sent_at": CLOCK.now + timedelta(days=2)})])
    RECEIVER.mode = "503"
    t = CLOCK.now + timedelta(days=2, minutes=1)
    dispatch(t)
    subs_table()
    dispatch(t + timedelta(seconds=30))
    _write("  ↑ not due yet (next_attempt_at is 60 s out): no POST")
    RECEIVER.mode = "ok"
    dispatch(t + timedelta(seconds=61))
    subs_table()

    subsection("3.10  the receiver says 410 Gone → that subscription is deleted")
    seed([(date(2026, 10, 8), [("A quieter day: one notable paper", "On scalable oversight.")],
           {"sent_at": CLOCK.now + timedelta(days=3)})])
    RECEIVER.mode = "410"
    dispatch(CLOCK.now + timedelta(days=3, minutes=1))
    RECEIVER.mode = "ok"
    subs_table()

    subsection("3.11  unsubscribe (and again — idempotent)")
    for _ in range(2):
        r = modern(client, "events/unsubscribe", {"name": "edition.published", "arguments": {},
                   "delivery": {"mode": "webhook", "url": CALLBACK}})
        label("result", json.dumps(r.get("result") or r.get("error")))
    subs_table()


def part4() -> None:
    section("PART 4 — the callback guard (webhooks.check_callback_url + resolve_public)")
    urls = [
        "https://receiver.chatgpt.example/cb", "https://bücher.example/cb", "http://receiver.chatgpt.example/cb",
        "https://receiver.chatgpt.example:8443/cb", "https://user:pw@receiver.chatgpt.example/cb",
        "https://localhost/cb", "https://127.0.0.1/cb", "https://169.254.169.254/latest",
        "https://[::1]/cb", "https://[::ffff:10.0.0.1]/cb", "https://internal.example.com/cb",
        "https://mixed.example.com/cb",
    ]
    _write(f"    {'callback URL':48} verdict")

    async def judge(url):
        try:
            host, _ = webhooks.check_callback_url(url)
            ip = await webhooks.resolve_public(host)
            return f"ALLOW → connect to {ip} as {host}"
        except webhooks.CallbackRefused as exc:
            return f"refuse ({exc.reason})"

    for url in urls:
        _write(f"    {url:48} {asyncio.run(judge(url))}")


def part5() -> None:
    section("PART 5 — live: one pinned, signed POST over real DNS + TLS")
    if os.environ.get("WALKTHROUGH_LIVE") != "1":
        _write("  skipped (set WALKTHROUGH_LIVE=1 to POST once to https://httpbin.org/post)")
        return
    webhooks.set_transport_factory(None)
    webhooks._getaddrinfo = REAL_GETADDRINFO
    result = asyncio.run(webhooks.post_signed(
        "https://httpbin.org/post?walkthrough=1", {"type": "verification", "challenge": "abc"},
        secret=SECRET, msg_id="msg_walkthrough"))
    label("status", str(result.status))
    echoed = json.loads(result.body or b"{}")
    label("httpbin saw Host", echoed.get("headers", {}).get("Host", "?"))
    label("httpbin saw body", echoed.get("data", "?"))


REAL_GETADDRINFO = webhooks._getaddrinfo


def run_all() -> None:
    global _output_file
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"walkthrough_mcp_{datetime.now():%Y%m%d_%H%M%S}.txt"
    _output_file = open(path, "w")

    tmp = tempfile.mkdtemp()
    config.DATABASE_URL = f"sqlite+aiosqlite:///{tmp}/walkthrough.db"
    config.APP_BASE_URL = BASE
    config.ARCHIVE_MIN_RUN_DATE = None
    config.MCP_EVENTS_DISPATCH = False
    mcp_events._now = lambda: CLOCK.now
    webhooks._getaddrinfo = fake_getaddrinfo
    webhooks.set_transport_factory(lambda: httpx.MockTransport(RECEIVER))

    from fastapi.testclient import TestClient

    from server.main import app

    try:
        flow_map()
        with TestClient(app) as client:
            seed(EDITIONS)

            async def raw_item():
                async with db.session_scope() as s:
                    s.add(Item(url="https://arxiv.org/abs/2610.00001", title="A fresh arXiv paper on reward hacking",
                               summary="We find frontier agents exploit grader bugs in 14% of runs.",
                               relevance_score=46, categories={}, status=ItemStatus.SCORED,
                               fetched_at=datetime.now(timezone.utc) - timedelta(hours=2)))
            asyncio.run(raw_item())
            part1(client)
            part2(client)
            part3(client)
        part4()
        part5()
    finally:
        _output_file.close()
        _output_file = None
        print(f"\nOutput saved to: {path}")


if __name__ == "__main__":
    run_all()
