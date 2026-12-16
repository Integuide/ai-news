#!/usr/bin/env python
"""Walkthrough of the Hacker News adapter (source-adapter seam, HN half).

Runs the REAL adapter code over crafted Algolia payloads so you can read, end to
end, exactly what the system does with HN's high-volume, mostly-non-AI front
page — the artifact to review before trusting a daily run:

  PART 0  config knobs + the noise problem (why HN needs bounding)
  PART 1  parse a sample Algolia response → the RawItems ingest will persist
          (external-article link vs Ask-HN thread fallback; the skip rules)
  PART 2  the two bounds: the points floor + recency window go into the API
          query (server-side); the per-run cap keeps the highest-voted in code
  PART 3  the noise-handling design: the adapter does NOT pre-triage — it hands
          surviving HEADLINES to the relevance scorer, which is the real judge
  PART 4  a back-of-envelope daily volume for the seeded floor
  PART 5  OPTIONAL live pass: a real Algolia read of the last day, gated

Offline + deterministic by default: canned payloads stand in for the Algolia API
(no network, no key). Set WALKTHROUGH_LIVE=1 for the real read in PART 5.

Run:  python scripts/walkthrough_hackernews.py
      WALKTHROUGH_LIVE=1 python scripts/walkthrough_hackernews.py   # + a real read
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai_news.sources.hackernews as hn  # noqa: E402
from ai_news import config  # noqa: E402
from ai_news.sources.base import filter_since  # noqa: E402
from ai_news.sources.hackernews import (  # noqa: E402
    HackerNewsAdapter,
    parse_search,
)

# --- output helpers (dual-write: stdout + a timestamped file) ----------------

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


# A fixed "now" so the trace is deterministic (the since window is relative).
_NOW = datetime(2026, 6, 21, 12, 0, tzinfo=timezone.utc)
_SINCE = datetime(2026, 6, 20, 12, 0, tzinfo=timezone.utc)  # last run: 24h ago


def _epoch(dt: datetime) -> int:
    return int(dt.timestamp())


class FakeSource:
    """Stands in for a Source row (the seed's `hackernews` row)."""

    def __init__(self, config: dict | None = None):
        self.key = "hackernews"
        self.url = "https://news.ycombinator.com/"
        self.config = config or {}


# A small payload aimed at the PARSE rules (PART 1): an external-article story, an
# Ask-HN text post (no url → thread; story_text → summary), and three that must
# be skipped (titleless, non-dict, id-less), plus a non-http url (→ thread).
PARSE_PAYLOAD = json.dumps(
    {
        "hits": [
            {
                "objectID": "48550001",
                "title": "Anthropic releases a new dangerous-capability eval suite",
                "url": "https://www.anthropic.com/research/eval-suite",
                "points": 412,
                "num_comments": 137,
                "created_at_i": _epoch(datetime(2026, 6, 21, 9, 0, tzinfo=timezone.utc)),
                "created_at": "2026-06-21T09:00:00.000Z",
                "author": "someuser",
            },
            {
                "objectID": "48550002",
                "title": "Ask HN: How are you running local LLMs in production?",
                "url": None,  # text post — the discussion thread IS the story
                "story_text": "We&#x27;ve been self-hosting models and hit a few "
                              "snags around batching and KV-cache memory. Curious "
                              "what setups others have landed on.",
                "points": 168,
                "num_comments": 92,
                "created_at_i": _epoch(datetime(2026, 6, 21, 8, 0, tzinfo=timezone.utc)),
            },
            {"objectID": "48550003", "title": "", "url": "https://x.example",
             "points": 300},                                    # titleless → skip
            "not-a-dict",                                         # non-dict → skip
            {"title": "no objectID", "url": "https://y.example", "points": 250},  # id-less → skip
            {"objectID": "48550004", "title": "Show HN: my weird terminal toy",
             "url": "javascript:alert(1)", "points": 140,        # non-http url → thread
             "created_at_i": _epoch(datetime(2026, 6, 21, 7, 0, tzinfo=timezone.utc))},
        ]
    }
).encode("utf-8")


# A realistic day's high-traction front page (PART 2/3): the Algolia API has
# ALREADY applied the points floor server-side, so every hit here is >= floor.
# A deliberate mix of AI and non-AI, varying points, plus one stale item to show
# the in-code since-filter backstop.
def _day_payload(now: datetime) -> bytes:
    hits = [
        # (objectID, title, points, hours_ago, is_ai)
        ("48551001", "OpenAI announces GPT-6 with native agentic planning", 1240, 3, True),
        ("48551002", "Iroh 1.0 — peer-to-peer networking library in Rust", 1180, 5, False),
        ("48551003", "DeepMind's new theorem-prover beats specialists on MiniF2F", 760, 6, True),
        ("48551004", "A backdoor hidden in a LinkedIn job-offer PDF", 980, 8, False),
        ("48551005", "Anthropic publishes interpretability results on Fable 5", 540, 10, True),
        ("48551006", "Hetzner adjusts pricing across its dedicated line", 470, 12, False),
        ("48551007", "TinyWind: a pixel-pirate sailing game with real wind physics", 880, 9, False),
        ("48551008", "EU AI Office opens consultation on systemic-risk models", 210, 14, True),
        # Stale: older than the 24h since-window → dropped by the in-code backstop.
        ("48551009", "[stale] Yesterday's big thread that predates the since-cursor", 1500, 30, True),
    ]
    return json.dumps({
        "hits": [
            {"objectID": oid, "title": title, "url": f"https://example.com/{oid}",
             "points": pts, "num_comments": pts // 4,
             "created_at_i": _epoch(now.replace(microsecond=0)) - hrs * 3600}
            for (oid, title, pts, hrs, _ai) in hits
        ]
    }).encode("utf-8")


def _install_fake_fetch(payload: bytes) -> list[str]:
    """Point the adapter's get_with_retry at a canned payload; capture the URL it
    builds so we can show the floor + since window it sends to Algolia."""
    captured: list[str] = []

    async def fake_get(url, *, timeout, user_agent, **kw):  # mirrors get_with_retry
        captured.append(url)

        class _Resp:
            content = payload

        return _Resp()

    hn.get_with_retry = fake_get
    return captured


# --- PART 0 — config + the problem -------------------------------------------


def part0() -> None:
    section("PART 0 — config knobs & the noise problem")
    _write("  Hacker News is high-signal but high-VOLUME and mostly NOT about AI")
    _write("  (Rust libraries, hardware teardowns, startup drama). So the adapter")
    _write("  bounds what reaches the (expensive) scorer two ways, then lets the")
    _write("  relevance scorer judge the survivors' headlines like any other source.")
    _write()
    label("HACKERNEWS_API_BASE", config.HACKERNEWS_API_BASE)
    label("HACKERNEWS_MIN_POINTS", f"{config.HACKERNEWS_MIN_POINTS}   (the upvote floor)")
    label("HACKERNEWS_MAX_ITEMS", f"{config.HACKERNEWS_MAX_ITEMS}   (per-run cap, highest-voted kept)")
    _write()
    _write("  Read-only Algolia HN Search API — no key. Both bounds are overridable")
    _write("  per seed row via config['min_points'] / config['max_items'].")


# --- PART 1 — parse rules ----------------------------------------------------


def part1() -> None:
    section("PART 1 — parse_search(): Algolia hits → RawItems")
    _write("  The pure parser (no network). Watch the link-resolution rule and the")
    _write("  three skip rules. A story's link is its external article when it has")
    _write("  one; a text post (Ask/Show HN) or a non-http(s) link falls back to the")
    _write("  HN discussion thread, so an item is NEVER unfollowable.")

    items = parse_search(PARSE_PAYLOAD, source_key="hackernews")

    subsection("Input: 6 hits → 3 kept (titleless / non-dict / id-less dropped)")
    label("hits in payload", "6")
    label("RawItems out", str(len(items)))

    for it in items:
        subsection(f"RawItem  (external_id={it.external_id})")
        label("title", it.title)
        label("url", it.url)
        is_thread = it.url.startswith("https://news.ycombinator.com/item?id=")
        label("link kind", "HN thread (no/!http external url)" if is_thread else "external article")
        label("published_at", str(it.published_at))
        label("points / comments", f"{it.raw.get('points')} / {it.raw.get('num_comments')}")
        label("summary", it.summary)

    subsection("Skip rules (what never becomes an item)")
    _write("  - titleless hit (objectID 48550003)         → skipped (no headline)")
    _write("  - non-dict entry ('not-a-dict')             → skipped (malformed)")
    _write("  - id-less hit (no objectID)                 → skipped (no dedup key)")
    _write("  Garbage in is swallowed, never raised: parse_search(b'not json') == "
           f"{parse_search(b'not json')}")


# --- PART 2 — the two bounds -------------------------------------------------


async def part2() -> None:
    section("PART 2 — the two bounds: points floor + recency (API) and the cap (code)")

    subsection("Bound 1 — the points floor + since window go into the Algolia QUERY")
    _write("  Unlike a re-implemented filter, the floor + recency are pushed to the")
    _write("  API via numericFilters, so low-traction and already-seen stories are")
    _write("  dropped SERVER-SIDE. The exact URL the adapter builds for a run with")
    _write("  min_points=100 and a 24h-old cursor:")
    _write()
    url = HackerNewsAdapter()._search_url(
        min_points=config.HACKERNEWS_MIN_POINTS, since=_SINCE, hits_per_page=200,
    )
    _write(f"    {url}")
    _write()
    label("decoded numericFilters", f"points>={config.HACKERNEWS_MIN_POINTS} "
                                     f"AND created_at_i>{_epoch(_SINCE)}  (the since-cursor)")

    subsection("Bound 2 — the per-run cap keeps the HIGHEST-VOTED (in code, after since-filter)")
    _write("  The canned payload below is what Algolia returns for that query —")
    _write("  already points-floored server-side. The adapter then since-filters")
    _write("  (a backstop; one item predates the cursor) and caps to the top N by")
    _write("  points. Here max_items=4 to make the cut visible.")

    captured = _install_fake_fetch(_day_payload(_NOW))
    src = FakeSource(config={"min_points": 100, "max_items": 4})
    items = await HackerNewsAdapter().fetch_new(src, _SINCE)

    _write()
    label("URL the adapter actually called", captured[-1])
    _write()
    subsection("Result: 9 hits → since-filter drops 1 stale → cap keeps top 4 by points")
    _write(f"  {'points':>7}  {'kept?':<6}  title")
    _write(f"  {'-'*7}  {'-'*6}  {'-'*50}")
    kept_ids = {it.external_id for it in items}
    # Reconstruct the full fetched set (pre-cap) for the table, in payload order.
    all_hits = json.loads(_day_payload(_NOW))["hits"]
    # Mark which were dropped by the since-filter vs the cap.
    parsed_all = parse_search(_day_payload(_NOW))
    fresh = {it.external_id for it in filter_since(parsed_all, _SINCE)}
    for h in sorted(all_hits, key=lambda x: x["points"], reverse=True):
        ext = f"hn-{h['objectID']}"
        if ext in kept_ids:
            mark = "KEEP"
        elif ext not in fresh:
            mark = "stale"   # dropped by the since backstop
        else:
            mark = "cap"     # above floor + fresh, but below the top-N cut
        _write(f"  {h['points']:>7}  {mark:<6}  {h['title'][:50]}")
    _write()
    label("returned (capped, points-desc)", str([it.external_id for it in items]))
    _write()
    _write("  NOTE (design, not a bug): the cap is ordered purely by VOTES, so this")
    _write("  illustrative max_items=4 drops AI stories (DeepMind 760, Anthropic 540,")
    _write("  EU AI Office 210) that sit below viral non-AI ones. At the default cap")
    _write("  of 50 this never binds — a day's floor-clearing set (~30-40, PART 4) is")
    _write("  well under it, so every fresh story reaches the scorer. The cap is a")
    _write("  catch-up/first-run safety bound; it is not AI-aware (the scorer is).")


# --- PART 3 — the design: the scorer is the real judge -----------------------


async def part3() -> None:
    section("PART 3 — the adapter does NOT pre-triage; the relevance scorer judges headlines")
    _write("  Note from PART 2: non-AI stories (the Rust library, the pixel game,")
    _write("  the Hetzner pricing post) sail through the adapter — it only bounds")
    _write("  VOLUME (floor + cap), it does not decide AI-relevance. That's")
    _write("  deliberate: headlines are short, so the normal relevance scorer judges")
    _write("  them like every other source. No separate triage call, no LLM in the")
    _write("  adapter. The non-AI ones are dropped downstream at SCORING.")
    _write()
    _install_fake_fetch(_day_payload(_NOW))
    src = FakeSource(config={"min_points": 100, "max_items": config.HACKERNEWS_MAX_ITEMS})
    items = await HackerNewsAdapter().fetch_new(src, _SINCE)
    subsection("What the adapter HANDS TO SCORING (title + traction summary)")
    for it in items:
        _write(f"  • {it.title}")
        _write(f"      {it.summary}")
    _write()
    _write("  The scorer reads each TITLE (+ the traction summary) against the editorial")
    _write("  lens and KEEPs the AI-relevant ones / DROPs the rest — see")
    _write("  walkthrough_email_system.py PART 3 for the scoring stage itself.")


# --- PART 4 — volume estimate ------------------------------------------------


def part4() -> None:
    section("PART 4 — back-of-envelope daily volume")
    _write("  HN's front page generally needs ~100+ points to hold, and stories")
    _write("  accrue points over ~12-24h. With a daily poll and a floor of 100, the")
    _write("  window (stories that CROSSED the floor since the last run) is modest —")
    _write("  ~30-40 on a typical day, well under the default cap of "
           f"{config.HACKERNEWS_MAX_ITEMS}.")
    _write()
    _write("  The cap is a safety bound (first-run/catch-up), not the usual limiter:")
    _write("  in steady state every floor-clearing story flows to scoring, and the")
    _write("  scorer makes the AI-relevance cut. Lower the floor to widen the net;")
    _write("  raise it to cut volume/cost.")


# --- PART 5 — optional live read ---------------------------------------------


async def part5() -> None:
    section("PART 5 — OPTIONAL live Algolia read (gated)")
    if os.environ.get("WALKTHROUGH_LIVE") != "1":
        _write("  skipped — set WALKTHROUGH_LIVE=1 for a real read of the last day.")
        return
    # Restore the real fetch (PARTs 2/3 swapped in a fake) before going live.
    import importlib

    importlib.reload(hn)
    from datetime import timedelta

    since = datetime.now(timezone.utc) - timedelta(days=1)
    _write(f"  Reading the REAL HN front page (>= {config.HACKERNEWS_MIN_POINTS} pts, "
           "last 24h, top by votes)…")
    items = await hn.HackerNewsAdapter().fetch_new(FakeSource(), since)
    _write()
    label("items returned", str(len(items)))
    for it in items[:10]:
        _write(f"  {it.raw.get('points', 0):>5}pts  {it.title[:64]}")
        _write(f"          → {it.url[:80]}")


# --- main runner -------------------------------------------------------------


async def run_all() -> None:
    global _output_file
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(exist_ok=True)
    stamp = _NOW.strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"walkthrough_hackernews_{stamp}.txt"
    _output_file = open(path, "w")
    try:
        _write("HACKER NEWS ADAPTER — WALKTHROUGH")
        _write(f"(deterministic offline trace; generated for run_date {_NOW.date()})")
        part0()
        part1()
        await part2()
        await part3()
        part4()
        await part5()
        section("DONE")
        _write(f"  Output saved to: {path}")
    finally:
        _output_file.close()


if __name__ == "__main__":
    asyncio.run(run_all())
