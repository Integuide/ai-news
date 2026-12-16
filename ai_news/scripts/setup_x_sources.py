#!/usr/bin/env python
"""Set up the X / Twitter ingestion sources (the deferred component-3 feature).

Two steps, both idempotent:

  1. **Seed** (offline, no network): insert one ``Source`` row per handle from
     ``ai_news.sources.x_seed`` (Pliny seeded disabled — adversarial source).
  2. **Resolve** (``--resolve``, needs ``X_API_BEARER_TOKEN``): look up each X
     source's numeric ``user_id`` once and cache it onto ``Source.config`` so the
     daily run never pays for handle→id lookups again. Cheap (one batched profile
     read per ≤100 handles, ~$0.50 once).

Usage:
  python scripts/setup_x_sources.py                 # seed only (offline)
  python scripts/setup_x_sources.py --resolve       # seed + cache user_ids
  python scripts/setup_x_sources.py --list          # show what's configured
  python scripts/setup_x_sources.py --database-url postgresql://...

Uses DATABASE_URL from .env unless --database-url is given. Enable/disable
individual accounts by flipping ``Source.enabled`` (e.g. in the /admin panel or
a quick SQL update) — this script never disables an account you've enabled.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from ai_news import config, db  # noqa: E402
from ai_news.models import Source, SourceType  # noqa: E402
from ai_news.sources.x import resolve_user_ids  # noqa: E402
from ai_news.sources.x_seed import ensure_x_sources_seeded  # noqa: E402
from ai_news.sources.x_stats import cost_report  # noqa: E402


async def _seed(session) -> int:
    n = await ensure_x_sources_seeded(session)
    await session.commit()
    return n


async def _resolve(session) -> tuple[int, int]:
    """Cache user_ids for X sources missing one. Returns (resolved, still_missing)."""
    if not config.X_API_BEARER_TOKEN:
        raise SystemExit(
            "X_API_BEARER_TOKEN is not set — can't resolve user ids. Set it in .env "
            "(console.x.com → your Project's App → Keys & Tokens → Bearer Token)."
        )
    sources = (
        await session.execute(select(Source).where(Source.type == str(SourceType.X)))
    ).scalars().all()
    pending = [s for s in sources if not (s.config or {}).get("user_id")]
    handles = [(s.config or {}).get("handle") for s in pending]
    handles = [h for h in handles if h]
    if not handles:
        return 0, 0

    resolved = await resolve_user_ids(handles)
    n = 0
    for src in pending:
        handle = (src.config or {}).get("handle", "")
        uid = resolved.get(handle.lower())
        if uid:
            # Reassign (not in-place mutate) so SQLAlchemy detects the JSON change.
            src.config = {**(src.config or {}), "user_id": uid}
            n += 1
    await session.commit()
    return n, len(handles) - n


async def _list(session) -> None:
    sources = (
        await session.execute(
            select(Source).where(Source.type == str(SourceType.X)).order_by(Source.key)
        )
    ).scalars().all()
    enabled = sum(1 for s in sources if s.enabled)
    resolved = sum(1 for s in sources if (s.config or {}).get("user_id"))
    print(f"\n{len(sources)} X sources — {enabled} enabled, {resolved} with cached user_id\n")
    for s in sources:
        flag = "on " if s.enabled else "off"
        rid = "id✓" if (s.config or {}).get("user_id") else "id–"
        print(f"  [{flag}] {rid}  @{(s.config or {}).get('handle','?'):<18} {s.name}")
    print()


async def _costs(session, days: int) -> None:
    report = await cost_report(session, days=days)
    if not report:
        print(f"\nNo X ingest stats in the last {days} days yet — run the daily pipeline first.\n")
        return
    print(f"\nX ingest cost over the last {days} days (@${config.X_COST_PER_POST_USD}/post):\n")
    print(f"  {'account':<20} {'orig':>5} {'quote':>6} {'reply':>6} {'rt':>4} {'total':>6}  {'window':>8} {'~/mo':>7}")
    grand = 0.0
    for r in report:
        bk = r["by_kind"]
        grand += r["est_cost_usd"]
        print(f"  @{r['handle']:<19} {bk.get('original',0):>5} {bk.get('quote',0):>6} "
              f"{bk.get('reply',0):>6} {bk.get('retweet',0):>4} {r['total']:>6}  "
              f"${r['est_cost_usd']:>7.3f} ${r['est_monthly_usd']:>6.2f}")
    print(f"\n  window total ≈ ${grand:.2f}   (replies are the lever — see the 'reply' column)\n")


async def main(args) -> None:
    url = args.database_url or config.DATABASE_URL
    if not url:
        raise SystemExit("No database URL: set DATABASE_URL in .env or pass --database-url.")
    db.init_db(url)
    try:
        factory = db.get_session_factory()
        async with factory() as session:
            if args.costs:
                await _costs(session, args.days)
                return
            if args.list:
                await _list(session)
                return
            inserted = await _seed(session)
            print(f"Seeded {inserted} new X source(s).")
            if args.resolve:
                got, missing = await _resolve(session)
                print(f"Resolved + cached {got} user id(s)" + (f"; {missing} still unresolved." if missing else "."))
            await _list(session)
    finally:
        await db.dispose_db()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Seed + resolve X/Twitter ingestion sources.")
    p.add_argument("--database-url", help="Override DATABASE_URL.")
    p.add_argument("--resolve", action="store_true", help="Cache user_ids (needs X_API_BEARER_TOKEN).")
    p.add_argument("--list", action="store_true", help="Just print configured X sources and exit.")
    p.add_argument("--costs", action="store_true", help="Print the per-account, per-type cost report and exit.")
    p.add_argument("--days", type=int, default=30, help="Window (days) for --costs (default 30).")
    asyncio.run(main(p.parse_args()))
