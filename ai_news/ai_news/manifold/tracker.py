"""The daily Manifold tracking step — owns the monitor's persistence.

Run once per day (before ``ingest`` in ``run_daily``), it:

1. **Discovers** AI-relevant markets (throttled to ~weekly) from Manifold's AI
   topics, filtered to ones with enough activity to be meaningful.
2. **Polls** every tracked market's current odds and writes one snapshot per day.
3. **Detects** rapid swings versus the previous snapshot (binary + per-answer).
4. **Investigates** the biggest swings (comments + web search → suspected reason
   + sources), bounded by a per-run cost cap.
5. **Emits** each investigated swing as a pre-scored ``Item`` so it competes for
   a slot in the day's digest like any other candidate.

Unlike a :class:`~ai_news.sources.base.SourceAdapter` (a pure reader), this step
is inherently stateful — detecting a swing needs yesterday's reading — so it owns
its tables (``manifold_*``) directly rather than going through the adapter seam.
The manifold ``Source`` row exists only so emitted items have a display name; it
is ``enabled=False`` so the RSS-style ``ingest`` loop skips it.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.llm import get_provider
from ai_news.llm.provider import LLMProvider, SwingExplanation
from ai_news.manifold.client import ManifoldClient, MarketData, numeric_range_span
from ai_news.manifold.detect import (
    SwingDelta,
    detect_milestones,
    detect_numeric_swing,
    detect_swings,
    format_estimate,
)
from ai_news.manifold.explain import investigate_swing
from ai_news.models import (
    EMPTY_CATEGORIES,
    NUMERIC_OUTCOMES,
    Item,
    ItemStatus,
    ManifoldMarket,
    ManifoldOutcome,
    ManifoldSnapshot,
    ManifoldSwing,
    Source,
    SourceCursor,
    SourceType,
)

logger = logging.getLogger(__name__)

MANIFOLD_SOURCE_KEY = "manifold"
_TRACKED_OUTCOMES = {
    ManifoldOutcome.BINARY,
    ManifoldOutcome.MULTIPLE_CHOICE,
} | NUMERIC_OUTCOMES


@dataclass
class ManifoldRunSummary:
    enabled: bool = True
    discovered: int = 0
    tracked: int = 0
    polled: int = 0
    snapshots: int = 0
    swings_detected: int = 0
    swings_explained: int = 0
    items_created: int = 0
    skipped_reason: str | None = None

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --- Probability-map helpers ------------------------------------------------


def _curr_prob_map(m: MarketData) -> dict[str | None, float]:
    """Current odds as a {key: prob} map (key = answer id, or None for binary)."""
    if m.is_multiple_choice:
        return {a["id"]: a["probability"] for a in m.answers if a.get("probability") is not None}
    return {None: m.probability} if m.probability is not None else {}


def _snapshot_prob_map(s: ManifoldSnapshot) -> dict[str | None, float]:
    if s.answer_probs:
        return {k: v for k, v in s.answer_probs.items() if v is not None}
    return {None: s.probability} if s.probability is not None else {}


def _answer_text_by_id(m: MarketData) -> dict[str | None, str]:
    return {a["id"]: a.get("text") or "" for a in m.answers}


# --- Source row + discovery throttle ----------------------------------------


async def _ensure_manifold_source(session: AsyncSession) -> tuple[Source, SourceCursor]:
    """Get-or-create the (display-only, ingest-disabled) manifold source + cursor.

    The cursor's ``last_seen_at`` doubles as the last-discovery timestamp.
    """
    src = (
        await session.execute(select(Source).where(Source.key == MANIFOLD_SOURCE_KEY))
    ).scalars().first()
    if src is None:
        src = Source(
            key=MANIFOLD_SOURCE_KEY,
            name="Manifold Markets",
            type=str(SourceType.MANIFOLD),
            url="https://manifold.markets",
            enabled=False,  # polled by this step, not the RSS-style ingest loop
        )
        session.add(src)
        await session.flush()
    cursor = (
        await session.execute(
            select(SourceCursor).where(SourceCursor.source_id == src.id)
        )
    ).scalars().first()
    if cursor is None:
        cursor = SourceCursor(source_id=src.id)
        session.add(cursor)
        await session.flush()
    return src, cursor


def _should_discover(cursor: SourceCursor, tracked_count: int, now: datetime) -> bool:
    if tracked_count == 0 or cursor.last_seen_at is None:
        return True
    last = cursor.last_seen_at
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return now - last >= timedelta(days=config.MANIFOLD_DISCOVERY_INTERVAL_DAYS)


# --- Discovery --------------------------------------------------------------


def _is_trackable(m: MarketData) -> bool:
    return (
        m.outcome_type in _TRACKED_OUTCOMES
        and not m.is_resolved
        and (m.volume or 0) >= config.MANIFOLD_MIN_VOLUME
        and (m.unique_bettor_count or 0) >= config.MANIFOLD_MIN_BETTORS
    )


async def _discover(session: AsyncSession, client: ManifoldClient) -> int:
    """Search the AI topics, filter, and upsert tracked markets. Returns # added.

    Tracks the top ``MANIFOLD_MAX_TRACKED`` by volume and never untracks one
    that left that ranking — only a resolution does (``track_manifold``) — so
    the tracked set is the union of every discovery's top N, minus the
    resolved. See the knob's comment in ``config.py``."""
    found: dict[str, MarketData] = {}
    # 1) Topic browse: the AI topic slugs, by popularity and by liquidity.
    for slug in config.MANIFOLD_TOPIC_SLUGS:
        for sort in ("most-popular", "liquidity"):
            results = await client.search_markets(
                topic_slug=slug, sort=sort, filter="open", limit=200
            )
            for m in results:
                if _is_trackable(m) and m.id not in found:
                    found[m.id] = m
    # 2) Model-family term search WITHIN those topics — catches markets that name
    #    a flagship model (Claude/GPT/Gemini/…) but rank below the popularity cut
    #    above. Topic-constrained so an ambiguous term can't pull in non-AI markets.
    for term in config.MANIFOLD_SEARCH_TERMS:
        for slug in config.MANIFOLD_TOPIC_SLUGS:
            results = await client.search_markets(
                term=term, topic_slug=slug, sort="most-popular", filter="open", limit=50
            )
            for m in results:
                if _is_trackable(m) and m.id not in found:
                    found[m.id] = m

    # Strongest signal first; cap the additions per discovery.
    ranked = sorted(found.values(), key=lambda m: (m.volume or 0), reverse=True)
    ranked = ranked[: config.MANIFOLD_MAX_TRACKED]

    existing = {
        mk.manifold_id: mk
        for mk in (await session.execute(select(ManifoldMarket))).scalars().all()
    }
    added = 0
    for m in ranked:
        mk = existing.get(m.id)
        if mk is None:
            mk = ManifoldMarket(manifold_id=m.id)
            session.add(mk)
            existing[m.id] = mk
            added += 1
        _apply_market_meta(mk, m)
        mk.tracked = True
    await session.flush()

    # Recompute the featured set (most active currently-tracked markets).
    await _recompute_featured(session)
    logger.info("Manifold discovery: %d candidates, %d new, %d tracked in all",
                len(ranked), added,
                sum(1 for mk in existing.values() if mk.tracked and not mk.is_resolved))
    return added


def _apply_market_meta(mk: ManifoldMarket, m: MarketData) -> None:
    mk.slug = m.slug or mk.slug
    mk.url = m.url or mk.url or f"https://manifold.markets/market/{m.id}"
    mk.question = m.question or mk.question
    mk.outcome_type = m.outcome_type or mk.outcome_type
    if m.answers:  # only the full-market fetch populates these
        mk.answers = [{"id": a["id"], "text": a.get("text") or ""} for a in m.answers]
    if m.group_slugs:
        mk.group_slugs = m.group_slugs
    if m.volume is not None:
        mk.volume = m.volume
    if m.unique_bettor_count is not None:
        mk.unique_bettor_count = m.unique_bettor_count
    if m.close_time is not None:
        mk.close_time = m.close_time
    mk.is_resolved = m.is_resolved
    mk.resolution = m.resolution


async def _recompute_featured(session: AsyncSession) -> None:
    markets = (
        await session.execute(
            select(ManifoldMarket).where(
                ManifoldMarket.tracked.is_(True),
                ManifoldMarket.is_resolved.is_(False),
            )
        )
    ).scalars().all()
    # Numeric markets were never featured: the card that showed the featured
    # set (removed 2026-11-15) had no single probability line to draw for one.
    eligible = [mk for mk in markets if mk.outcome_type not in NUMERIC_OUTCOMES]
    ranked = sorted(eligible, key=lambda mk: (mk.volume or 0), reverse=True)
    top_ids = {mk.id for mk in ranked[: config.MANIFOLD_FEATURED_COUNT]}
    for mk in markets:
        mk.featured = mk.id in top_ids


# --- Poll + detect ----------------------------------------------------------


async def _poll_markets(
    client: ManifoldClient, markets: list[ManifoldMarket]
) -> dict[str, MarketData]:
    """Fetch full current data for each tracked market, concurrently. Read-only."""
    sem = asyncio.Semaphore(config.MANIFOLD_POLL_CONCURRENCY)

    async def _one(mk: ManifoldMarket) -> tuple[str, MarketData | None]:
        async with sem:
            return mk.manifold_id, await client.get_market(mk.manifold_id)

    pairs = await asyncio.gather(*[_one(mk) for mk in markets])
    return {mid: data for mid, data in pairs if data is not None}


async def _prior_snapshot(
    session: AsyncSession, market_id, run_date: date
) -> ManifoldSnapshot | None:
    """The most recent snapshot from a *previous* day (any age).

    Used for two things with different age rules, so it stays unbounded here and the
    caller applies the bound: the **swing baseline** ignores a reading older than
    ``MANIFOLD_MAX_BASELINE_AGE_DAYS`` (a poll gap re-baselines rather than dressing a
    slow drift up as a sharp daily move), while **milestone** detection uses the prior
    reading at any age (a level crossed during a gap is still a real crossing).
    """
    return (
        await session.execute(
            select(ManifoldSnapshot)
            .where(
                ManifoldSnapshot.market_id == market_id,
                ManifoldSnapshot.run_date < run_date,
            )
            .order_by(ManifoldSnapshot.run_date.desc())
            .limit(1)
        )
    ).scalars().first()


async def _milestone_fired_before(
    session: AsyncSession, market_id, answer_id, band: str, run_date: date,
    high: float, low: float,
) -> bool:
    """Whether a milestone for this market/answer/band already fired on a prior day.

    Gives the 'first time' guarantee: a market can leave a band and re-enter, but we
    only report the first crossing. Band side is inferred from the stored prob_after.
    """
    side = (
        ManifoldSwing.prob_after >= high if band == "high"
        else ManifoldSwing.prob_after <= low
    )
    return (
        await session.execute(
            select(ManifoldSwing.id).where(
                ManifoldSwing.market_id == market_id,
                ManifoldSwing.kind == "milestone",
                ManifoldSwing.run_date < run_date,
                ManifoldSwing.answer_id.is_(None) if answer_id is None
                else ManifoldSwing.answer_id == answer_id,
                side,
            )
        )
    ).scalars().first() is not None


async def _add_milestones(
    session: AsyncSession, market: ManifoldMarket, prev_any: ManifoldSnapshot,
    curr_map: dict[str | None, float], data: MarketData, run_date: date,
    swings: list[SwingDelta],
) -> None:
    """Detect first-time ≥HIGH / ≤LOW band crossings and merge them into ``swings``.

    A crossing that coincides with a same-day swing enriches that swing (so the event
    yields one item, not two); a gradual crossing with no swing is appended as its own
    candidate. Each band fires once per market/answer (see ``_milestone_fired_before``).
    """
    high = config.MANIFOLD_MILESTONE_HIGH if config.MANIFOLD_MILESTONE_HIGH < 1.0 else None
    low = config.MANIFOLD_MILESTONE_LOW if config.MANIFOLD_MILESTONE_LOW > 0.0 else None
    if high is None and low is None:
        return
    by_key = {s.answer_id: s for s in swings}
    for ms in detect_milestones(
        _snapshot_prob_map(prev_any), curr_map, high=high, low=low,
        answer_text_by_id=_answer_text_by_id(data),
        sum_to_one=data.should_answers_sum_to_one,
    ):
        if await _milestone_fired_before(
            session, market.id, ms.answer_id, ms.milestone, run_date,
            config.MANIFOLD_MILESTONE_HIGH, config.MANIFOLD_MILESTONE_LOW,
        ):
            continue
        existing = by_key.get(ms.answer_id)
        if existing is not None:
            existing.milestone = ms.milestone  # enrich the same-day swing
        else:
            swings.append(ms)
            by_key[ms.answer_id] = ms


async def _upsert_snapshot(
    session: AsyncSession, market: ManifoldMarket, data: MarketData,
    run_date: date, now: datetime,
) -> ManifoldSnapshot:
    snap = (
        await session.execute(
            select(ManifoldSnapshot).where(
                ManifoldSnapshot.market_id == market.id,
                ManifoldSnapshot.run_date == run_date,
            )
        )
    ).scalars().first()
    is_mc = data.is_multiple_choice
    is_numeric = data.is_numeric
    prob = None if (is_mc or is_numeric) else data.probability
    answer_probs = (
        {a["id"]: a["probability"] for a in data.answers if a.get("probability") is not None}
        if is_mc else {}
    )
    expected_value = data.expected_value if is_numeric else None
    if snap is None:
        snap = ManifoldSnapshot(
            market_id=market.id, run_date=run_date, captured_at=now,
            probability=prob, answer_probs=answer_probs, expected_value=expected_value,
        )
        session.add(snap)
    else:  # same-day re-poll — latest reading wins
        snap.probability = prob
        snap.answer_probs = answer_probs
        snap.expected_value = expected_value
        snap.captured_at = now
    return snap


# --- Digest item from a swing -----------------------------------------------


def _swing_score(swing: SwingDelta, market: ManifoldMarket) -> int:
    """A relevance floor proportional to the move's size and the market's heft.

    Swing importance is quantitative (magnitude × market activity), which the
    text scorer judges poorly — so we set it here and skip generic scoring,
    leaving the editorial cut to the assembly pass.
    """
    score = 50 + min(30, swing.points)
    if swing.milestone:
        score += 15  # a confidence milestone is notable regardless of the day's step
    if (market.volume or 0) >= 5000:
        score += 8
    if (market.unique_bettor_count or 0) >= 100:
        score += 6
    return max(0, min(100, score))


def _swing_url(market: ManifoldMarket, swing: SwingDelta, run_date: date) -> str:
    base = market.url or f"https://manifold.markets/market/{market.manifold_id}"
    # answer_id is the stored unique key; quote it so an exotic id (with #, ?, …)
    # can't produce a malformed URL. Manifold ids are alphanumeric in practice.
    suffix = run_date.isoformat()
    if swing.answer_id:
        suffix += "-" + quote(swing.answer_id, safe="")
    return f"{base}#swing-{suffix}"


def _window_phrase(window_days: int) -> str:
    """' over N days' when the two readings span a poll gap; '' for a daily move.

    Surfaced so a slow multi-day drift (after a missed poll) isn't reported as a
    sharp day-over-day swing.
    """
    return f" over {window_days} days" if window_days and window_days > 1 else ""


def _swing_title(market: ManifoldMarket, swing: SwingDelta) -> str:
    """The digest headline: ``“<event>” reaches <odds> on Manifold Markets``.

    Deliberately uniform and simple — no "Prediction market:" type prefix (the
    platform name carries that), and the direction / step size / milestone
    detail lives in :func:`_swing_summary`, not the headline. Naming the
    platform IN the title also lets the digest renderer drop its redundant
    "— Manifold Markets" source suffix (see ``digest._fmt_source``).
    """
    q = market.question.strip().rstrip("?")
    if swing.kind == "numeric":
        return (
            f"“{q}?” forecast reaches {format_estimate(swing.value_after)} "
            f"on Manifold Markets"
        )[:2000]
    after = round(swing.prob_after * 100)
    if swing.answer_text:
        verb = "enters at" if swing.is_new_entrant else "reaches"
        return (
            f"“{swing.answer_text}” {verb} {after}% on Manifold Markets — “{q}?”"
        )[:2000]
    return (f"“{q}?” reaches {after}% on Manifold Markets")[:2000]


def _swing_summary(
    swing: SwingDelta, explanation_reason: str, sources: list[dict],
    tracked_since: date | None = None,
) -> str:
    window = _window_phrase(swing.window_days)
    if swing.kind == "numeric":
        base = (
            f"On Manifold, the market's expected value {swing.direction} from "
            f"{format_estimate(swing.value_before)} to {format_estimate(swing.value_after)}"
            f"{window}. "
        )
    elif swing.milestone:
        after = round(swing.prob_after * 100)
        band = (f"above {round(config.MANIFOLD_MILESTONE_HIGH * 100)}%"
                if swing.milestone == "high"
                else f"below {round(config.MANIFOLD_MILESTONE_LOW * 100)}%")
        who = f" for “{swing.answer_text}”" if swing.answer_text else ""
        # "First time" is scoped to OUR snapshot history, and the summary must
        # say so: a market discovered only recently may have held this level
        # long before we started watching (the 2026-08-19 review dropped a card
        # whose "reaches 91%" read as a market first when the chart had been
        # above 90% for months). The claim we can actually stand behind is
        # "first in our tracking" — the editor checks the market's own chart
        # before framing a crossing as new. Kept terse on purpose: the raw
        # feed clips summaries at ~240 chars, and a long hedge would push the
        # investigated catalyst — the part carrying information — off the end.
        tracking = (
            f"since we began tracking it ({tracked_since.isoformat()})"
            if tracked_since is not None
            else "since we began tracking it"
        )
        base = (
            f"On Manifold, the probability{who} reached {after}% — its first "
            f"time {band} {tracking}; the market may have crossed before that. "
        )
    elif swing.is_new_entrant:
        after = round(swing.prob_after * 100)
        who = f"“{swing.answer_text}”" if swing.answer_text else "a new option"
        base = f"On Manifold, {who} appeared as a new contender at {after}%. "
    else:
        before, after = round(swing.prob_before * 100), round(swing.prob_after * 100)
        ans = f" for “{swing.answer_text}”" if swing.answer_text else ""
        base = (
            f"On Manifold, the probability{ans} {swing.direction} from {before}% to "
            f"{after}% (a {swing.points}-point move{window}). "
        )
    if explanation_reason:
        base += explanation_reason
    else:
        base += (
            "No clear public catalyst was identified — the move may reflect a "
            "large single bet or thin trading rather than fresh news."
        )
    if sources:
        srcs = "; ".join(
            f"{s.get('title') or s.get('url')} ({s.get('url', '')})" for s in sources[:2]
        )
        base += f" Sources: {srcs}"
    return base[:4000]


def _swing_categories(swing: SwingDelta) -> dict:
    cats = dict(EMPTY_CATEGORIES)
    cats["topic"] = "AI prediction market"
    tags = ["manifold", "prediction market", swing.direction]
    if swing.kind == "numeric":
        tags.append("numeric forecast")
    if swing.is_new_entrant:
        tags.append("new entrant")
    if swing.milestone:
        tags.append(f"milestone {swing.milestone}")
    cats["tags"] = tags
    return cats


# --- Orchestration ----------------------------------------------------------


async def track_manifold(
    session: AsyncSession,
    *,
    client: ManifoldClient | None = None,
    provider: LLMProvider | None = None,
    run_date: date | None = None,
    now: datetime | None = None,
) -> ManifoldRunSummary:
    """Run the full daily Manifold step. Never raises — returns a summary.

    Pass ``client`` / ``provider`` to inject test doubles; otherwise the live
    Manifold client + the configured LLM provider are used.
    """
    if not config.manifold_enabled():
        return ManifoldRunSummary(enabled=False, skipped_reason="MANIFOLD_ENABLED is off")

    client = client or ManifoldClient()
    provider = provider or get_provider()
    now = now or _utcnow()
    # The per-day snapshot/swing dedup keys on the *editorial* calendar day
    # (same as Issue.run_date) — a swing item's URL embeds this date, so a
    # UTC date here would let the same swing emit twice across the UTC/Sydney
    # boundary (and split snapshots for one edition day across two rows).
    run_date = run_date or config.editorial_today(now)
    summary = ManifoldRunSummary()

    src, cursor = await _ensure_manifold_source(session)

    tracked_count = await _count_tracked(session)
    if _should_discover(cursor, tracked_count, now):
        summary.discovered = await _discover(session, client)
        cursor.last_seen_at = now
        await session.flush()

    markets = (
        await session.execute(
            select(ManifoldMarket).where(
                ManifoldMarket.tracked.is_(True),
                ManifoldMarket.is_resolved.is_(False),
            )
        )
    ).scalars().all()
    summary.tracked = len(markets)
    if not markets:
        return summary

    polled = await _poll_markets(client, markets)
    summary.polled = len(polled)

    all_new_swings: list[tuple[ManifoldMarket, SwingDelta]] = []
    for market in markets:
        data = polled.get(market.manifold_id)
        if data is None:
            continue
        _apply_market_meta(market, data)
        market.last_polled_at = now
        if data.is_resolved:
            # A resolution isn't a swing to chase; stop tracking it going forward,
            # and drop it from the featured set, so a resolved market is not
            # counted as featured until the next discovery run recomputes it.
            market.tracked = False
            market.featured = False
            continue

        is_numeric = data.is_numeric
        curr_map = {} if is_numeric else _curr_prob_map(data)
        if (data.expected_value is None) if is_numeric else (not curr_map):
            # Transient API state (no usable reading): skip rather than overwrite a
            # good snapshot with an empty one (which would blind the next day's swing
            # detection). Keep the prior reading intact.
            logger.warning("Manifold market %s returned no usable odds; skipping", market.manifold_id)
            continue

        prev_any = await _prior_snapshot(session, market.id, run_date)
        await _upsert_snapshot(session, market, data, run_date, now)
        summary.snapshots += 1

        if prev_any is None:
            continue  # first reading — nothing to compare against yet
        window = max(1, (run_date - prev_any.run_date).days)
        # The swing baseline ignores a reading older than the max age (a poll gap
        # re-baselines); milestone detection still uses prev_any at any age.
        baseline = prev_any if window <= config.MANIFOLD_MAX_BASELINE_AGE_DAYS else None

        swings: list[SwingDelta] = []
        if is_numeric:
            if baseline is not None:
                sw = detect_numeric_swing(
                    baseline.expected_value, data.expected_value,
                    span=numeric_range_span(data.answers),
                    threshold=config.MANIFOLD_NUMERIC_SWING_PCT,
                )
                if sw is not None:
                    swings.append(sw)
        else:
            if baseline is not None:
                swings = detect_swings(
                    _snapshot_prob_map(baseline), curr_map,
                    threshold=config.MANIFOLD_SWING_THRESHOLD,
                    answer_text_by_id=_answer_text_by_id(data),
                    sum_to_one=data.should_answers_sum_to_one,
                    new_entrant_threshold=(
                        config.MANIFOLD_NEW_ENTRANT_THRESHOLD
                        if config.MANIFOLD_NEW_ENTRANT_THRESHOLD > 0 else None
                    ),
                )
            await _add_milestones(session, market, prev_any, curr_map, data, run_date, swings)

        for swing in swings:
            swing.window_days = window
            if await _swing_exists(session, market.id, run_date, swing.answer_id):
                continue
            stored_before = swing.value_before if swing.kind == "numeric" else swing.prob_before
            stored_after = swing.value_after if swing.kind == "numeric" else swing.prob_after
            session.add(ManifoldSwing(
                market_id=market.id, run_date=run_date,
                answer_id=swing.answer_id, answer_text=swing.answer_text,
                # A new-entrant arrival keeps its own kind — its prob_before is
                # 0.0 by construction, so a "probability" row would render as a
                # bogus "rose N pts" move in the ops panel.
                kind=("milestone" if swing.milestone
                      else "entrant" if swing.is_new_entrant
                      else swing.kind),
                prob_before=stored_before, prob_after=stored_after,
                delta=swing.delta, window_days=window,
            ))
            all_new_swings.append((market, swing))
    await session.flush()
    summary.swings_detected = len(all_new_swings)

    # Every detected swing becomes a candidate digest item (the user wants each
    # swing surfaced as potential news). The expensive investigation (comments +
    # web search) is cost-capped to the biggest moves; the rest are emitted with
    # an honest "no catalyst identified" blurb and no extra API calls.
    # Milestones first (a first-time band crossing deserves investigation even when
    # its day-step is small), then by move size.
    all_new_swings.sort(
        key=lambda pair: (pair[1].milestone is not None, pair[1].magnitude), reverse=True
    )
    for idx, (market, swing) in enumerate(all_new_swings):
        if idx < config.MANIFOLD_MAX_EXPLAIN_PER_RUN:
            explanation = await investigate_swing(
                question=market.question, url=market.url, manifold_id=market.manifold_id,
                swing=swing, client=client, provider=provider,
                close_date=market.close_time.date().isoformat() if market.close_time else None,
            )
            summary.swings_explained += 1
        else:
            explanation = SwingExplanation(reason="", sources=[])
        item = await _finalize_swing(session, src, market, swing, run_date, explanation)
        if item is not None:
            summary.items_created += 1
            market.last_swing_at = now
    await session.flush()
    logger.info(
        "Manifold: tracked=%d polled=%d snapshots=%d swings=%d explained=%d items=%d",
        summary.tracked, summary.polled, summary.snapshots,
        summary.swings_detected, summary.swings_explained, summary.items_created,
    )
    return summary


async def _count_tracked(session: AsyncSession) -> int:
    return int(
        (await session.execute(
            select(func.count()).select_from(ManifoldMarket).where(
                ManifoldMarket.tracked.is_(True)
            )
        )).scalar() or 0
    )


async def _swing_exists(session: AsyncSession, market_id, run_date, answer_id) -> bool:
    # Same-day idempotency guard. Note: for binary/numeric swings (answer_id NULL)
    # this code check is the *only* dedup — the uq_..._market_run_answer constraint
    # doesn't enforce uniqueness across NULL answer_id rows (SQLite + Postgres treat
    # NULLs as distinct). Holds because there's ≤1 such swing per market/day.
    return await _swing_row(session, market_id, run_date, answer_id) is not None


async def _swing_row(session, market_id, run_date, answer_id) -> ManifoldSwing | None:
    return (
        await session.execute(
            select(ManifoldSwing).where(
                ManifoldSwing.market_id == market_id,
                ManifoldSwing.run_date == run_date,
                ManifoldSwing.answer_id.is_(None) if answer_id is None
                else ManifoldSwing.answer_id == answer_id,
            )
        )
    ).scalars().first()


async def _finalize_swing(
    session, src: Source, market: ManifoldMarket, swing: SwingDelta,
    run_date: date, explanation,
) -> Item | None:
    """Backfill the swing row with reason+sources and create its digest candidate.

    The item is pre-scored (skips the generic relevance scorer) and idempotent by URL.
    Returns the new item, or None if one already existed for this swing.
    """
    row = await _swing_row(session, market.id, run_date, swing.answer_id)
    if row is not None:
        row.reason = explanation.reason or None
        row.sources = explanation.sources or []
    else:  # shouldn't happen — the row was added+flushed in the detection loop
        logger.warning(
            "No swing row for market %s %s answer=%s — reason/link not stored",
            market.manifold_id, run_date, swing.answer_id,
        )

    url = _swing_url(market, swing, run_date)
    if (await session.execute(select(Item.id).where(Item.url == url))).scalars().first():
        return None
    item = Item(
        source_id=src.id,
        url=url,
        title=_swing_title(market, swing),
        summary=_swing_summary(
            swing, explanation.reason, explanation.sources,
            # The honest bound on any "first time" claim: when we first saw
            # this market, not when the market first existed.
            tracked_since=market.created_at.date() if market.created_at else None,
        ),
        published_at=_utcnow(),
        relevance_score=_swing_score(swing, market),
        relevance_reason=f"Manifold prediction-market swing ({swing.points}pt move).",
        categories=_swing_categories(swing),
        # Market activity → importance evidence for the assembly editor (the
        # prompts hold prediction-market items to a "high-profile market" bar —
        # bettor count and volume are exactly that evidence).
        engagement={
            k: int(v)
            for k, v in (
                ("manifold_bettors", market.unique_bettor_count),
                ("manifold_volume", market.volume),
            )
            if isinstance(v, (int, float)) and math.isfinite(v)
        } or None,
        status=ItemStatus.SCORED,  # pre-scored — skips the generic relevance scorer
    )
    session.add(item)
    await session.flush()
    if row is not None:
        row.item_id = item.id
    return item
