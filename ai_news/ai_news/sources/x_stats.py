"""Per-account, per-type cost tracking for X ingestion.

The X API bills per post returned, so to decide whether replies/retweets are
worth their cost we record, each run, how many posts of each type we ingest per
account — into the ``x_ingest_stats`` table. ``cost_report`` aggregates that over
a window and turns the counts into dollar estimates (``config.X_COST_PER_POST_USD``)
so the replies/retweets policy can be tuned per account from real data.

``record_x_ingest_stats`` is called by ``ingest`` (the adapter stays a pure
reader); it tallies the RawItems each ``x`` source returned. Counts are slightly
conservative vs. raw API spend — boundary posts dropped by the since-filter were
paid for but not counted — but for a daily cadence that's ~0.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.models import Source, SourceType, XIngestStat
from ai_news.sources.base import RawItem

logger = logging.getLogger(__name__)


async def record_x_ingest_stats(
    session: AsyncSession,
    fetched: list[tuple[Source, list[RawItem]]],
    run_date: date | None = None,
) -> int:
    """Add per-(run_date, source, kind) post counts for the X sources in ``fetched``.

    Returns the number of stat rows written/updated. Counts **accumulate** within a
    day rather than overwrite: the daily cron runs once, but a same-day re-run
    fetches only genuinely-new posts (the cursor has advanced + items are
    transactional with the cursor, so no double-count), and adding them is more
    honest than clobbering the morning's real count with a near-empty re-fetch.
    Only kinds actually seen get a row, so the table stays proportional to real
    post volume (a kind never seen is simply absent → treated as 0 in the report).
    """
    # Stats bucket on the editorial calendar day (same as Issue.run_date), so a
    # ~21:30 UTC scheduled ingest lands in the day of the edition it feeds.
    run_date = run_date or config.editorial_today()
    x_sources = [(s, items) for s, items in fetched if s.type == str(SourceType.X)]
    if not x_sources:
        return 0

    # Prefetch today's existing rows for these sources in one query (avoids an
    # N+1 SELECT per (source, kind)); fall through to insert for anything missing.
    existing = (
        await session.execute(
            select(XIngestStat).where(
                XIngestStat.run_date == run_date,
                XIngestStat.source_id.in_([s.id for s, _ in x_sources]),
            )
        )
    ).scalars().all()
    by_key: dict[tuple, XIngestStat] = {(r.source_id, r.kind): r for r in existing}

    written = 0
    for source, items in x_sources:
        handle = (source.config or {}).get("handle")
        for kind, n in Counter(it.kind or "original" for it in items).items():
            if n <= 0:
                continue
            row = by_key.get((source.id, kind))
            if row is not None:
                row.count += n
                row.handle = handle
            else:
                row = XIngestStat(
                    run_date=run_date, source_id=source.id, handle=handle, kind=kind, count=n
                )
                session.add(row)
                by_key[(source.id, kind)] = row  # dup source in one batch accumulates
            written += 1
    return written


async def cost_report(session: AsyncSession, days: int = 30) -> list[dict]:
    """Aggregate ingest stats over the last ``days`` into a per-account report.

    Returns one dict per account, sorted by estimated cost (desc):
      {handle, total, by_kind: {kind: count}, est_cost_usd, est_monthly_usd}
    where est_cost is over the window and est_monthly extrapolates from the days
    THAT HANDLE actually has data for (not the requested window, and not other
    accounts' history), so a freshly-added account isn't lowballed ~30x against
    long-tracked ones.
    """
    since = config.editorial_today() - timedelta(days=days)
    rows = (
        await session.execute(
            select(
                XIngestStat.handle,
                XIngestStat.kind,
                func.sum(XIngestStat.count),
            )
            .where(XIngestStat.run_date >= since)
            .group_by(XIngestStat.handle, XIngestStat.kind)
        )
    ).all()
    # Per-handle distinct run_dates with data in the window — the monthly
    # extrapolation denominator (a partially-filled window, or an account added
    # mid-window, must not deflate that account's rate).
    day_rows = (
        await session.execute(
            select(
                XIngestStat.handle,
                func.count(func.distinct(XIngestStat.run_date)),
            )
            .where(XIngestStat.run_date >= since)
            .group_by(XIngestStat.handle)
        )
    ).all()
    active_days: dict[str, int] = {}
    for handle, n in day_rows:
        key = handle or "?"
        active_days[key] = max(active_days.get(key, 0), int(n or 0))

    per_handle: dict[str, dict] = {}
    for handle, kind, total in rows:
        h = per_handle.setdefault(
            handle or "?", {"handle": handle or "?", "total": 0, "by_kind": {}}
        )
        h["by_kind"][kind] = int(total or 0)
        h["total"] += int(total or 0)

    out = []
    for h in per_handle.values():
        h["est_cost_usd"] = round(h["total"] * config.X_COST_PER_POST_USD, 4)
        h["est_monthly_usd"] = round(
            h["total"] / (active_days.get(h["handle"]) or 1)
            * 30 * config.X_COST_PER_POST_USD, 2
        )
        out.append(h)
    out.sort(key=lambda r: r["est_cost_usd"], reverse=True)
    return out
