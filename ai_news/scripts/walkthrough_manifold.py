#!/usr/bin/env python
"""Walkthrough of the Manifold market-swing monitor (component 11).

Runs the REAL monitor code over crafted inputs so you can read, end to end,
exactly what the system decides at each stage — the artifact to review before
trusting a daily run:

  PART 1  the swing-investigation SYSTEM prompt (verbatim) + config knobs
  PART 2  the discovery filter — which markets get tracked (decision table)
  PART 3  pure swing detection — binary, multiple-choice, the new-entrant rule,
          numeric expected-value moves, confidence milestones, and the tail gap
  PART 4  the daily tracker over a real (in-memory) DB:
            4A  a 3-day narrative — discover → baseline → swings (with/without a
                catalyst) → no-swing day → market resolution → same-day re-run
            4B  edge cases — an empty-odds poll (must not blind detection) and the
                investigation cost cap (every swing still emits an item)
            4C  capture fixes (real tracker) — a multi-day window is now disclosed;
                a stale baseline re-baselines instead of flagging; numeric/timeline
                markets are tracked by expected value; a changing multiple-choice
                answer set flags the new contender while suppressing renormalisation;
                and a gradual crossing of ≥90% becomes a candidate (fired once)
  PART 5  OPTIONAL live pass against the real Manifold API (and Claude), gated

Offline + deterministic by default: a fake Manifold client supplies market data
and the rule-based ``StubProvider`` explains swings — no network, no DB server,
no API key. Output is also written to ``scripts/output/`` (gitignored).

Run:  python scripts/walkthrough_manifold.py
      WALKTHROUGH_LIVE=1 python scripts/walkthrough_manifold.py          # + real Manifold API
      WALKTHROUGH_LIVE=1 WALKTHROUGH_LIVE_LLM=1 python scripts/walkthrough_manifold.py  # + real Claude explain
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_news import config, db  # noqa: E402
from ai_news.llm import prompts  # noqa: E402
from ai_news.llm.provider import StubProvider  # noqa: E402
from ai_news.manifold import track_manifold  # noqa: E402
from ai_news.manifold.client import CommentData, MarketData  # noqa: E402
from ai_news.manifold.detect import (  # noqa: E402
    SwingDelta,
    detect_milestones,
    detect_numeric_swing,
    detect_swings,
    format_estimate,
)
from ai_news.manifold.tracker import _is_trackable, _swing_score  # noqa: E402
from ai_news.models import (  # noqa: E402
    Item,
    ItemStatus,
    ManifoldMarket,
    ManifoldSnapshot,
    ManifoldSwing,
)
from sqlalchemy import select  # noqa: E402

LIVE = os.getenv("WALKTHROUGH_LIVE") == "1"
LIVE_LLM = os.getenv("WALKTHROUGH_LIVE_LLM") == "1"


# --- Output helpers ---------------------------------------------------------

_output_file = None


def _w(text: str = "") -> None:
    print(text)
    if _output_file:
        _output_file.write(text + "\n")


def section(title: str) -> None:
    _w(); _w("=" * 88); _w(f"  {title}"); _w("=" * 88); _w()


def sub(title: str) -> None:
    _w(); _w("-" * 88); _w(f"  {title}"); _w("-" * 88); _w()


def label(name: str, value: str = "") -> None:
    _w(f"  {name}: {value}" if value != "" else f"  {name}")


def block(text: str, indent: str = "  | ") -> None:
    for line in (text or "").split("\n"):
        _w(f"{indent}{line}")


def table(headers: list[str], rows: list[list]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def fmt(row):
        return "  " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(row))

    _w(fmt(headers))
    _w("  " + "-+-".join("-" * w for w in widths))
    for row in rows:
        _w(fmt(row))


# --- Fakes + builders -------------------------------------------------------


class FakeClient:
    """Stand-in for ManifoldClient; serves a scripted set of markets + comments."""

    def __init__(self, search=None, full=None, comments=None):
        self._search = search or []
        self._full = full or {}
        self._comments = comments or {}

    async def search_markets(self, **kw):
        return list(self._search)

    async def get_market(self, mid):
        return self._full.get(mid)

    async def get_comments(self, cid, *, limit=10):
        return [CommentData(text=t) for t in self._comments.get(cid, [])]


def mkt(mid, q, *, prob=None, answers=None, vol=20000, bettors=300, mc=False,
        resolved=False, resolution=None, outcome=None, sto=False, expected_value=None):
    return MarketData(
        id=mid, question=q, url=f"https://manifold.markets/u/{mid}",
        outcome_type=outcome or ("MULTIPLE_CHOICE" if mc else "BINARY"), slug=mid,
        probability=prob, answers=answers or [], group_slugs=["ai"],
        volume=vol, unique_bettor_count=bettors, is_resolved=resolved, resolution=resolution,
        should_answers_sum_to_one=sto, expected_value=expected_value,
    )


def a(aid, text, prob):
    return {"id": aid, "text": text, "probability": prob}


async def _fresh_db():
    await db.dispose_db()
    db.init_db("sqlite+aiosqlite:///:memory:")
    await db.create_all()
    return db.get_session_factory()


def _summary_line(tag, summ) -> None:
    label(tag, str(summ.as_dict()))


async def _dump_items(session) -> None:
    items = (await session.execute(
        select(Item).where(Item.status == ItemStatus.SCORED).order_by(Item.relevance_score.desc())
    )).scalars().all()
    if not items:
        _w("  (no swing items emitted)")
        return
    for it in items:
        _w(f"  [score {it.relevance_score}] {it.title}")
        block(it.summary, indent="        ")
        _w(f"        link: {it.url}")
        _w()


# --- PART 1 -----------------------------------------------------------------


def part1_prompt_and_config() -> None:
    section("PART 1 — investigation prompt (verbatim) + config knobs")
    sub("MANIFOLD_EXPLAIN_SYSTEM_PROMPT")
    block(prompts.MANIFOLD_EXPLAIN_SYSTEM_PROMPT)
    sub("Effective config (ai_news/config.py)")
    table(
        ["knob", "value"],
        [
            ["MANIFOLD_ENABLED", config.MANIFOLD_ENABLED],
            ["MANIFOLD_API_BASE", config.MANIFOLD_API_BASE],
            ["MANIFOLD_TOPIC_SLUGS", ",".join(config.MANIFOLD_TOPIC_SLUGS)],
            ["MANIFOLD_SWING_THRESHOLD", f"{config.MANIFOLD_SWING_THRESHOLD} ({config.MANIFOLD_SWING_THRESHOLD:.0%})"],
            ["MANIFOLD_MIN_VOLUME", config.MANIFOLD_MIN_VOLUME],
            ["MANIFOLD_MIN_BETTORS", config.MANIFOLD_MIN_BETTORS],
            ["MANIFOLD_MAX_TRACKED", config.MANIFOLD_MAX_TRACKED],
            ["MANIFOLD_DISCOVERY_INTERVAL_DAYS", config.MANIFOLD_DISCOVERY_INTERVAL_DAYS],
            ["MANIFOLD_MAX_EXPLAIN_PER_RUN", config.MANIFOLD_MAX_EXPLAIN_PER_RUN],
            ["MANIFOLD_FEATURED_COUNT", config.MANIFOLD_FEATURED_COUNT],
        ],
    )


# --- PART 2 -----------------------------------------------------------------


def part2_discovery_filter() -> None:
    section("PART 2 — discovery filter: which markets get tracked")
    _w("  _is_trackable() keeps open, non-resolved BINARY/MULTIPLE_CHOICE markets")
    _w(f"  with volume ≥ {config.MANIFOLD_MIN_VOLUME:.0f} and bettors ≥ {config.MANIFOLD_MIN_BETTORS}.")
    _w("  (Manifold is play-money — thin markets are moved by a single bet.)")
    _w()
    candidates = [
        ("liquid binary", mkt("c1", "AGI by 2030?", prob=0.3, vol=80000, bettors=1200)),
        ("liquid MC", mkt("c2", "Best lab?", mc=True, answers=[a("x", "OpenAI", 0.5)], vol=30000, bettors=400)),
        ("numeric 'AGI when?'", MarketData(
            id="c6", question="AGI when?", url="https://manifold.markets/x",
            outcome_type="NUMBER", volume=1130000, unique_bettor_count=1074)),
        ("thin volume", mkt("c3", "Niche bet?", prob=0.5, vol=100, bettors=400)),
        ("few bettors", mkt("c4", "New market?", prob=0.5, vol=30000, bettors=3)),
        ("already resolved", mkt("c5", "Resolved?", prob=0.99, vol=80000, bettors=900, resolved=True)),
    ]
    table(
        ["candidate", "outcome", "volume", "bettors", "resolved", "→ tracked?"],
        [
            [name, m.outcome_type, f"{m.volume:.0f}", m.unique_bettor_count,
             m.is_resolved, "YES" if _is_trackable(m) else "no"]
            for name, m in candidates
        ],
    )
    _w()
    _w("  ✔ FIXED: _TRACKED_OUTCOMES now includes NUMBER / MULTI_NUMERIC / DATE, so")
    _w("    the numeric 'AGI When?' market (>1M volume, the 4th-most-popular AI market")
    _w("    on the live API) is tracked. Numeric markets carry no single probability,")
    _w("    so they're tracked by EXPECTED VALUE over their range buckets — see Part 4C.")


# --- PART 3 -----------------------------------------------------------------


def _show_swings(prev, curr, names=None, *, new_entrant_threshold=None,
                 sum_to_one=False) -> None:
    swings = detect_swings(
        prev, curr, threshold=config.MANIFOLD_SWING_THRESHOLD,
        answer_text_by_id=names or {},
        new_entrant_threshold=new_entrant_threshold, sum_to_one=sum_to_one,
    )
    if not swings:
        _w("  → no swing (all moves below threshold / no prior reading)")
        return
    for s in swings:
        who = f"“{s.answer_text}” " if s.answer_text else ""
        if s.is_new_entrant:
            _w(f"  → NEW CONTENDER {who}entered at {s.prob_after:.0%}")
        else:
            _w(f"  → SWING {who}{s.direction} {s.points} pts "
               f"({s.prob_before:.0%} → {s.prob_after:.0%})")


def part3_detection() -> None:
    section(f"PART 3 — pure swing detection (threshold {config.MANIFOLD_SWING_THRESHOLD:.0%})")
    sub("Binary, above threshold: 30% → 47%")
    _show_swings({None: 0.30}, {None: 0.47})
    sub("Binary, below threshold: 30% → 38%")
    _show_swings({None: 0.30}, {None: 0.38})
    sub("Multiple-choice: OpenAI 40→58, Anthropic 35→32, Google 25→10")
    _show_swings({"a1": 0.40, "a2": 0.35, "a3": 0.25},
                 {"a1": 0.58, "a2": 0.32, "a3": 0.10},
                 names={"a1": "OpenAI", "a2": "Anthropic", "a3": "Google"})
    _w("  (Anthropic moved 3 pts — below threshold, not flagged.)")
    sub("New answer with no prior reading — pure detect_swings (no entrant rule)")
    _show_swings({"a1": 0.40}, {"a1": 0.41, "a2": 0.90})
    _w("  (a2 has no yesterday value, so a *move* can't be measured.)")
    sub("…same input, but with the new-entrant rule the tracker now passes")
    _show_swings({"a1": 0.40}, {"a1": 0.41, "a2": 0.90},
                 names={"a1": "OpenAI", "a2": "DeepSeek"}, new_entrant_threshold=0.25)
    _w("  ✔ FIXED: a brand-new answer vaulting in at 90% (a new lab/model suddenly")
    _w(f"    leading) is now flagged as a new contender when it enters ≥ "
       f"{config.MANIFOLD_NEW_ENTRANT_THRESHOLD:.0%}.")

    sub(f"Numeric market: expected value 2034 → 2030 over a 25-year range "
        f"(threshold {config.MANIFOLD_NUMERIC_SWING_PCT:.0%} of range)")
    nsw = detect_numeric_swing(2034.0, 2030.0, span=25.0,
                               threshold=config.MANIFOLD_NUMERIC_SWING_PCT)
    if nsw:
        _w(f"  → SWING expected value {nsw.direction} from "
           f"{format_estimate(nsw.value_before)} to {format_estimate(nsw.value_after)} "
           f"({nsw.points}% of the range)")
    _w("  ✔ FIXED: numeric/timeline markets (NUMBER/DATE) move via expected value, not")
    _w("    a single probability. A 4-year shift on a 25-year horizon is 16% of the")
    _w("    range — flagged — though it's only ~0.2% of the absolute value (a plain")
    _w("    relative test would never fire on a year-valued market).")

    sub(f"Confidence milestone: a gradual climb crossing ≥{config.MANIFOLD_MILESTONE_HIGH:.0%} "
        f"for the first time")
    for prev, curr in [(0.85, 0.91), (0.95, 0.97)]:
        ms = detect_milestones({None: prev}, {None: curr},
                               high=config.MANIFOLD_MILESTONE_HIGH,
                               low=config.MANIFOLD_MILESTONE_LOW)
        verdict = (f"MILESTONE ({ms[0].milestone}) — now {curr:.0%}" if ms
                   else "no milestone (already in band / not a crossing)")
        _w(f"  {prev:.0%} → {curr:.0%}  →  {verdict}")
    _w(f"  ✔ FIXED: an {0.85:.0%}→{0.91:.0%} climb is only 6 pts (no swing) but it crosses")
    _w("    ≥90% for the FIRST time — a candidate story on its own. The level detector")
    _w("    runs alongside swing detection and fires once per market/answer/band.")

    sub("Tail-risk market: 3% → 8% (a +167% relative jump, only +5 pts absolute)")
    _show_swings({None: 0.03}, {None: 0.08})
    _w("  ⚠ PARTIAL: the milestone detector now flags a market CROSSING into the")
    _w(f"    ≤{config.MANIFOLD_MILESTONE_LOW:.0%} band for the first time, but a move *within* the tail")
    _w("    (3%→8%, both already ≤10%) still clears no bar — the absolute swing")
    _w("    threshold misses it, and a relative sub-10% test was deferred to avoid")
    _w("    flooding the digest with tiny-probability noise (a tuning decision).")

    sub("Swing → relevance floor score (magnitude × market heft)")
    big = ManifoldMarket(manifold_id="x", url="u", question="q", volume=80000, unique_bettor_count=1200)
    small = ManifoldMarket(manifold_id="y", url="u", question="q", volume=600, unique_bettor_count=20)
    rows = []
    for pts in (10, 17, 25, 40):
        sw = SwingDelta(answer_id=None, answer_text=None, prob_before=0.30, prob_after=0.30 + pts / 100)
        rows.append([f"{pts} pts", _swing_score(sw, big), _swing_score(sw, small)])
    table(["move", "score (heavy mkt)", "score (light mkt)"], rows)
    _w(f"  (RELEVANCE_THRESHOLD is {config.RELEVANCE_THRESHOLD}; every swing clears it and becomes a candidate.)")


# --- PART 4A: 3-day narrative -----------------------------------------------


async def part4a_narrative() -> None:
    section("PART 4A — daily tracker, a 3-day narrative (real in-memory DB)")
    factory = await _fresh_db()
    prov = StubProvider()

    # Day 1 markets (discovery). "thin" is below the filter and won't be tracked.
    d1 = {
        "agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.30, vol=80000, bettors=1200),
        "lab": mkt("lab", "Which lab has the best model end of 2026?", mc=True, vol=40000, bettors=600,
                   answers=[a("a1", "OpenAI", 0.40), a("a2", "Anthropic", 0.35), a("a3", "Google", 0.25)]),
        "compute": mkt("compute", "Will a $10B+ training run be announced in 2026?", prob=0.60, vol=25000, bettors=350),
        "winner": mkt("winner", "Will any lab claim AGI in 2026?", prob=0.40, vol=22000, bettors=300),
        "thin": mkt("thin", "Obscure AI bet?", prob=0.50, vol=100, bettors=400),
    }
    c1 = FakeClient(search=list(d1.values()), full=d1)
    async with factory() as s:
        r = await track_manifold(s, client=c1, provider=prov, run_date=date(2026, 6, 1),
                                 now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
        await s.commit()
    sub("Day 1 — discover (thin market filtered out) + baseline; no prior reading ⇒ no swings")
    _summary_line("summary", r)
    async with factory() as s:
        tracked = (await s.execute(select(ManifoldMarket))).scalars().all()
        table(["market", "tracked?", "featured?", "outcome"],
              [[m.manifold_id, m.tracked, m.featured, m.outcome_type] for m in tracked])

    # Day 2: agi swings up (with a comment → reason); lab OpenAI up / Google down
    # (no comments → "no clear catalyst"); compute & winner barely move (no swing).
    d2 = {
        "agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.47, vol=80000, bettors=1200),
        "lab": mkt("lab", "Which lab has the best model end of 2026?", mc=True, vol=40000, bettors=600,
                   answers=[a("a1", "OpenAI", 0.58), a("a2", "Anthropic", 0.32), a("a3", "Google", 0.10)]),
        "compute": mkt("compute", "Will a $10B+ training run be announced in 2026?", prob=0.62, vol=25000, bettors=350),
        "winner": mkt("winner", "Will any lab claim AGI in 2026?", prob=0.41, vol=22000, bettors=300),
    }
    c2 = FakeClient(full=d2, comments={"agi": [
        "Big new METR-style task-horizon result dropped — that's the jump.",
    ]})
    async with factory() as s:
        r = await track_manifold(s, client=c2, provider=prov, run_date=date(2026, 6, 2),
                                 now=datetime(2026, 6, 2, 12, tzinfo=timezone.utc))
        await s.commit()
    sub("Day 2 — detect swings, investigate, emit digest items")
    _summary_line("summary", r)
    async with factory() as s:
        swings = (await s.execute(select(ManifoldSwing).order_by(ManifoldSwing.delta.desc()))).scalars().all()
        _w()
        for sw in sorted(swings, key=lambda x: -abs(x.delta)):
            who = f"“{sw.answer_text}” " if sw.answer_text else ""
            _w(f"  • {who}{('rose' if sw.delta > 0 else 'fell')} {round(abs(sw.delta)*100)} pts → {sw.prob_after:.0%}"
               f"   reason: {sw.reason or '(none found)'}")
        _w()
        _w("  Emitted digest candidates (compete in assembly like any other item):")
        _w()
        await _dump_items(s)

    # Day 2 re-run (same day, odds unchanged) — must be idempotent.
    async with factory() as s:
        r = await track_manifold(s, client=c2, provider=prov, run_date=date(2026, 6, 2),
                                 now=datetime(2026, 6, 2, 18, tzinfo=timezone.utc))
        await s.commit()
        items = (await s.execute(select(Item).where(Item.status == ItemStatus.SCORED))).scalars().all()
    sub("Day 2 RE-RUN (same day) — idempotent: no new swings/items")
    _summary_line("summary", r)
    label("total swing items still", len(items))

    # Day 3: agi flat (no swing); winner resolves YES (untracked, no swing).
    d3 = {
        "agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.48, vol=80000, bettors=1200),
        "lab": d2["lab"],
        "compute": d2["compute"],
        "winner": mkt("winner", "Will any lab claim AGI in 2026?", prob=0.02, vol=22000, bettors=300,
                      resolved=True, resolution="NO"),
    }
    c3 = FakeClient(full=d3)
    async with factory() as s:
        r = await track_manifold(s, client=c3, provider=prov, run_date=date(2026, 6, 3),
                                 now=datetime(2026, 6, 3, 12, tzinfo=timezone.utc))
        await s.commit()
        winner = (await s.execute(
            select(ManifoldMarket).where(ManifoldMarket.manifold_id == "winner")
        )).scalars().first()
    sub("Day 3 — agi flat (no swing); 'winner' resolved ⇒ untracked (a resolution isn't a swing to chase)")
    _summary_line("summary", r)
    label("'winner' tracked now?", f"{winner.tracked}  (resolved={winner.is_resolved}, resolution={winner.resolution})")


# --- PART 4B: edge cases ----------------------------------------------------


async def part4b_edge_cases() -> None:
    section("PART 4B — edge cases")
    prov = StubProvider()

    sub("Empty-odds poll must NOT overwrite a good snapshot (or it would blind next-day detection)")
    factory = await _fresh_db()
    m1 = {"lab": mkt("lab", "Best lab?", mc=True, vol=30000, bettors=400,
                     answers=[a("a1", "OpenAI", 0.40), a("a2", "Anthropic", 0.60)])}
    async with factory() as s:
        await track_manifold(s, client=FakeClient(search=list(m1.values()), full=m1), provider=prov,
                             run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
        await s.commit()
    # Day 2: the API returns the market but every answer probability is null.
    m2 = {"lab": mkt("lab", "Best lab?", mc=True, vol=30000, bettors=400,
                     answers=[a("a1", "OpenAI", None), a("a2", "Anthropic", None)])}
    async with factory() as s:
        r = await track_manifold(s, client=FakeClient(full=m2), provider=prov,
                                 run_date=date(2026, 6, 2), now=datetime(2026, 6, 2, 12, tzinfo=timezone.utc))
        await s.commit()
        snaps = (await s.execute(select(ManifoldSnapshot))).scalars().all()
    _summary_line("day-2 summary (note snapshots=0)", r)
    label("snapshots kept", f"{len(snaps)} (only the good day-1 reading: {snaps[0].run_date})")

    sub("Investigation cost cap: MANIFOLD_MAX_EXPLAIN_PER_RUN bounds web searches, NOT items")
    orig = config.MANIFOLD_MAX_EXPLAIN_PER_RUN
    config.MANIFOLD_MAX_EXPLAIN_PER_RUN = 1
    try:
        factory = await _fresh_db()
        base = {
            "m1": mkt("m1", "Market one?", prob=0.30, vol=50000, bettors=900),
            "m2": mkt("m2", "Market two?", prob=0.30, vol=40000, bettors=900),
            "m3": mkt("m3", "Market three?", prob=0.30, vol=30000, bettors=900),
        }
        async with factory() as s:
            await track_manifold(s, client=FakeClient(search=list(base.values()), full=base), provider=prov,
                                 run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
            await s.commit()
        moved = {  # all three swing, by different magnitudes
            "m1": mkt("m1", "Market one?", prob=0.58, vol=50000, bettors=900),   # +28
            "m2": mkt("m2", "Market two?", prob=0.50, vol=40000, bettors=900),   # +20
            "m3": mkt("m3", "Market three?", prob=0.42, vol=30000, bettors=900), # +12
        }
        async with factory() as s:
            r = await track_manifold(s, client=FakeClient(full=moved, comments={"m1": ["model release"]}),
                                     provider=prov, run_date=date(2026, 6, 2),
                                     now=datetime(2026, 6, 2, 12, tzinfo=timezone.utc))
            await s.commit()
            swings = (await s.execute(select(ManifoldSwing).order_by(ManifoldSwing.delta.desc()))).scalars().all()
        _summary_line("summary (3 swings, cap=1)", r)
        _w("  → all 3 swings became candidate items; only the biggest was web-search-investigated:")
        table(["move", "investigated (has reason)?"],
              [[f"{round(abs(sw.delta)*100)} pts", "YES" if sw.reason else "no — emitted as 'no catalyst'"]
               for sw in sorted(swings, key=lambda x: -abs(x.delta))])
    finally:
        config.MANIFOLD_MAX_EXPLAIN_PER_RUN = orig


# --- PART 4C: comparison-window + answer-set blind spots --------------------


async def part4c_blind_spots() -> None:
    section("PART 4C — comparison window, numeric & answer-set fixes (real tracker)")
    _w("  The behaviours below were capture blind spots; each now runs the REAL")
    _w("  track_manifold() over an in-memory DB and shows the fixed handling.")
    prov = StubProvider()

    sub("Stale baseline — a poll gap now discloses the multi-day window in the blurb")
    factory = await _fresh_db()
    # Day 1: baseline at 30%.
    d1 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.30, vol=80000, bettors=1200)}
    async with factory() as s:
        await track_manifold(s, client=FakeClient(search=list(d1.values()), full=d1), provider=prov,
                             run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
        await s.commit()
    # Day 2: no usable odds → snapshot skipped, so the day-1 reading stays the baseline.
    d2 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=None, vol=80000, bettors=1200)}
    async with factory() as s:
        await track_manifold(s, client=FakeClient(full=d2), provider=prov,
                             run_date=date(2026, 6, 2), now=datetime(2026, 6, 2, 12, tzinfo=timezone.utc))
        await s.commit()
    # Day 3: 42% — a 12-pt move, but measured against the *two-day-old* day-1 baseline.
    d3 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.42, vol=80000, bettors=1200)}
    async with factory() as s:
        r = await track_manifold(s, client=FakeClient(full=d3), provider=prov,
                                 run_date=date(2026, 6, 3), now=datetime(2026, 6, 3, 12, tzinfo=timezone.utc))
        await s.commit()
        sw = (await s.execute(select(ManifoldSwing))).scalars().first()
        item = (await s.execute(
            select(Item).where(Item.status == ItemStatus.SCORED))).scalars().first()
    _summary_line("day-3 summary", r)
    label("swing window_days", f"{sw.window_days}   (baseline snapshot was 2026-06-01)")
    _w()
    _w(f"  emitted item summary:")
    block(item.summary, indent="    ")
    _w("  ✔ FIXED: the summary now says “over 2 days”, so a gradual drift across a")
    _w("    poll gap is no longer dressed up as a sharp day-over-day swing.")

    sub(f"Baseline ageing — a gap longer than MANIFOLD_MAX_BASELINE_AGE_DAYS "
        f"({config.MANIFOLD_MAX_BASELINE_AGE_DAYS}d) re-baselines instead of flagging")
    factory = await _fresh_db()
    e1 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.30, vol=80000, bettors=1200)}
    async with factory() as s:
        await track_manifold(s, client=FakeClient(search=list(e1.values()), full=e1), provider=prov,
                             run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
        await s.commit()
    # 10 days later, very different odds — but the only prior snapshot is too old.
    e2 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.60, vol=80000, bettors=1200)}
    async with factory() as s:
        r = await track_manifold(s, client=FakeClient(full=e2), provider=prov,
                                 run_date=date(2026, 6, 11), now=datetime(2026, 6, 11, 12, tzinfo=timezone.utc))
        await s.commit()
    _summary_line("10-days-later summary", r)
    _w("  ✔ FIXED: 0 swings — a 30%→60% jump across a 10-day gap is NOT reported as a")
    _w("    daily swing; we re-baseline (the move's true window is unknown). Detection")
    _w("    resumes the next day against the fresh reading.")

    sub("Numeric / timeline market — tracked by EXPECTED VALUE over its buckets")
    factory = await _fresh_db()
    # A NUMBER market: range buckets 2025–2035 (a 10-year span), expected value moves.
    buckets = [a("b1", "2025", 0.5), a("b2", "2035", 0.5)]
    n1 = {"agiwhen": mkt("agiwhen", "AGI When? [High Quality Turing Test]", outcome="NUMBER",
                         sto=True, answers=buckets, expected_value=2032.0, vol=1130000, bettors=1074)}
    async with factory() as s:
        r = await track_manifold(s, client=FakeClient(search=list(n1.values()), full=n1), provider=prov,
                                 run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
        await s.commit()
        mk = (await s.execute(select(ManifoldMarket))).scalars().first()
    label("tracked / featured", f"tracked={mk.tracked}  featured={mk.featured}  "
          f"(numeric markets are tracked for swings but not shown on the trends card)")
    # Day 2: the forecast median pulls 3 years earlier (2032 → 2029) — 30% of range.
    n2 = {"agiwhen": mkt("agiwhen", "AGI When? [High Quality Turing Test]", outcome="NUMBER",
                         sto=True, answers=buckets, expected_value=2029.0, vol=1130000, bettors=1074)}
    async with factory() as s:
        r = await track_manifold(s, client=FakeClient(full=n2), provider=prov,
                                 run_date=date(2026, 6, 2), now=datetime(2026, 6, 2, 12, tzinfo=timezone.utc))
        await s.commit()
        item = (await s.execute(
            select(Item).where(Item.status == ItemStatus.SCORED))).scalars().first()
    _summary_line("day-2 summary", r)
    _w(f"  item title : {item.title}")
    block(item.summary, indent="    ")
    _w("  ✔ FIXED: the expected AGI year sliding 2032→2029 (3y on a 10y range = 30%)")
    _w("    is surfaced — the kind of timeline move an absolute-probability bar can't see.")

    sub("Multiple-choice answer set changes — entrant flagged, renormalisation suppressed")
    factory = await _fresh_db()
    # Day 1: three answers summing to 1.0 (a sum-to-one market).
    l1 = {"lab": mkt("lab", "Which lab has the best model end of 2026?", mc=True, sto=True,
                     vol=40000, bettors=600,
                     answers=[a("a1", "OpenAI", 0.40), a("a2", "Anthropic", 0.35), a("a3", "Google", 0.25)])}
    async with factory() as s:
        await track_manifold(s, client=FakeClient(search=list(l1.values()), full=l1), provider=prov,
                             run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
        await s.commit()
    # Day 2: a 4th answer enters at 40%; the original three renormalise downward.
    l2 = {"lab": mkt("lab", "Which lab has the best model end of 2026?", mc=True, sto=True,
                     vol=40000, bettors=600,
                     answers=[a("a1", "OpenAI", 0.27), a("a2", "Anthropic", 0.20),
                              a("a3", "Google", 0.13), a("a4", "DeepSeek", 0.40)])}
    async with factory() as s:
        r = await track_manifold(s, client=FakeClient(full=l2), provider=prov,
                                 run_date=date(2026, 6, 2), now=datetime(2026, 6, 2, 12, tzinfo=timezone.utc))
        await s.commit()
        swings = (await s.execute(select(ManifoldSwing))).scalars().all()
        item = (await s.execute(
            select(Item).where(Item.status == ItemStatus.SCORED))).scalars().first()
    _summary_line("day-2 summary", r)
    table(["answer", "before → after", "outcome"],
          [["OpenAI", "40% → 27%", "suppressed (≈ pure renormalisation)"],
           ["Anthropic", "35% → 20%", "suppressed (≈ pure renormalisation)"],
           ["Google", "25% → 13%", "suppressed (≈ pure renormalisation)"],
           ["DeepSeek (NEW)", "—  → 40%", "FLAGGED — new contender"]])
    _w()
    _w(f"  → {r.items_created} digest item ({swings[0].answer_text}); emitted title:")
    _w(f"     {item.title}")
    _w("  ✔ FIXED: the real news — a strong new entrant at 40% — is now the one item")
    _w("    emitted, and the three downward moves (pure renormalisation in a sum-to-one")
    _w("    market) are suppressed instead of flooding the digest with phantom swings.")

    sub("Confidence milestone — a gradual climb to ≥90% becomes a candidate, fired once")
    factory = await _fresh_db()
    m1 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.85, vol=80000, bettors=1200)}
    async with factory() as s:
        await track_manifold(s, client=FakeClient(search=list(m1.values()), full=m1), provider=prov,
                             run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
        await s.commit()
    # Day 2: 91% — only a 6-pt move (no swing), but the first crossing above 90%.
    m2 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.91, vol=80000, bettors=1200)}
    async with factory() as s:
        r = await track_manifold(s, client=FakeClient(full=m2), provider=prov,
                                 run_date=date(2026, 6, 2), now=datetime(2026, 6, 2, 12, tzinfo=timezone.utc))
        await s.commit()
        item = (await s.execute(
            select(Item).where(Item.status == ItemStatus.SCORED))).scalars().first()
    _summary_line("day-2 summary (6-pt move, below the 10-pt swing bar)", r)
    _w(f"  [score {item.relevance_score}] {item.title}")
    # Day 3 dips to 87%, Day 4 re-enters at 93% — the milestone must not re-fire.
    m3 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.87, vol=80000, bettors=1200)}
    async with factory() as s:
        await track_manifold(s, client=FakeClient(full=m3), provider=prov,
                             run_date=date(2026, 6, 3), now=datetime(2026, 6, 3, 12, tzinfo=timezone.utc))
        await s.commit()
    m4 = {"agi": mkt("agi", "Will AGI arrive by 2030?", prob=0.93, vol=80000, bettors=1200)}
    async with factory() as s:
        r = await track_manifold(s, client=FakeClient(full=m4), provider=prov,
                                 run_date=date(2026, 6, 4), now=datetime(2026, 6, 4, 12, tzinfo=timezone.utc))
        await s.commit()
    _summary_line("day-4 summary (re-enters ≥90% — no new item)", r)
    _w("  ✔ FIXED: the gradual crossing surfaces as a candidate even though it's below")
    _w("    the 10-pt swing bar, and it fires exactly once — a market wobbling around")
    _w("    90% doesn't re-report every time it pokes above.")


# --- PART 5: optional live pass ---------------------------------------------


async def part5_live() -> None:
    section("PART 5 — LIVE pass against the real Manifold API")
    if not LIVE:
        _w("  (skipped — set WALKTHROUGH_LIVE=1 to hit the real Manifold API)")
        return
    from ai_news.manifold.client import ManifoldClient

    client = ManifoldClient()
    sub("Discovery — search-markets?topicSlug=ai&sort=most-popular&filter=open")
    found = await client.search_markets(topic_slug="ai", sort="most-popular", filter="open", limit=10)
    table(
        ["question (truncated for the table)", "type", "volume", "bettors", "tracked?"],
        [[m.question[:48], m.outcome_type, f"{(m.volume or 0):.0f}", m.unique_bettor_count,
          "YES" if _is_trackable(m) else "no"] for m in found[:10]],
    )
    if not found:
        _w("  (no markets returned — API may be unreachable from here)")
        return

    sub("Full market detail + comments for the top result")
    full = await client.get_market(found[0].id)
    if full is None:
        _w("  (get_market returned None)")
        return
    label("question", full.question)
    label("url", full.url)
    label("outcome", full.outcome_type)
    if full.is_multiple_choice:
        for ans in sorted(full.answers, key=lambda x: x.get("probability") or 0, reverse=True)[:6]:
            p = ans.get("probability")
            _w(f"    - {ans['text']}: {p:.1%}" if p is not None else f"    - {ans['text']}: ?")
    else:
        label("probability", f"{(full.probability or 0):.1%}")
    comments = await client.get_comments(full.id, limit=3)
    sub(f"Recent comments ({len(comments)})")
    for c in comments:
        _w(f"  • [{c.author or '?'}] {c.text[:160]}")

    if LIVE_LLM and config.has_llm():
        sub("Live Claude investigation of a synthetic +15pt swing on this market")
        from ai_news.manifold.explain import investigate_swing
        from ai_news.llm.provider import ClaudeProvider

        before = full.probability if not full.is_multiple_choice and full.probability is not None else 0.40
        swing = SwingDelta(answer_id=None, answer_text=None, prob_before=before, prob_after=min(0.99, before + 0.15))
        explanation = await investigate_swing(
            question=full.question, url=full.url, manifold_id=full.id,
            swing=swing, client=client, provider=ClaudeProvider(),
            close_date=full.close_time.date().isoformat() if full.close_time else None,
        )
        label("reason", explanation.reason or "(none found)")
        for srcsrc in explanation.sources:
            _w(f"    source: {srcsrc.get('title')} — {srcsrc.get('url')}")
    else:
        sub("Live Claude investigation")
        _w("  (skipped — set WALKTHROUGH_LIVE_LLM=1 and ANTHROPIC_API_KEY to run a real explain)")


# --- Main -------------------------------------------------------------------


async def run_all() -> None:
    part1_prompt_and_config()
    part2_discovery_filter()
    part3_detection()
    await part4a_narrative()
    await part4b_edge_cases()
    await part4c_blind_spots()
    await part5_live()
    await db.dispose_db()
    _w()
    _w("Done. Offline + deterministic by default (the stub explained swings); the live")
    _w("client polls Manifold and Claude web-searches the cause in production.")


def main() -> None:
    global _output_file
    # Quiet the pipeline's own logging so the trace reads cleanly; the expected
    # skip/poll messages are narrated in the walkthrough itself.
    logging.getLogger("ai_news").setLevel(logging.ERROR)
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"walkthrough_manifold_{stamp}.txt"
    _output_file = open(path, "w")
    try:
        asyncio.run(run_all())
    finally:
        _output_file.close()
        print(f"\nOutput saved to: {path}")


if __name__ == "__main__":
    main()
