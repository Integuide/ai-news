"""Re-derive ``llm_usage.cost_usd`` from each row's raw counts with the CURRENT
price table (``ai_news/llm/pricing.py``).

The ledger stores the cost we believed a call had when it ran AND the raw
token counts, precisely so a price-table correction can re-price history
(``models.LlmUsage``). This is that re-pricing. First use, 2026-09-11: the
table had scheduled Sonnet 5's announced $3/$15 for 2026-09-01, Anthropic kept
$2/$10 as the standard price instead, and every Sonnet 5 row recorded
2026-09-01..11 carried a 50% over-stated token cost (~15-18% of the week's
total — found by the weekly ``/check-costs`` reconciliation, issue #631).

Every row is recomputed with ``compute_cost_usd(model, ..., batch=row.batch,
on=row.run_date)`` — the same call the provider makes at record time — so an
unaffected row lands on its stored value and only a mis-priced one moves. The
web-search fee is a flat per-request charge and comes through unchanged.

Dry-run by default (prints the per-model, per-day deltas); ``--apply`` writes.
``--since YYYY-MM-DD`` bounds the scan (default: every row). ``--csv PATH``
writes every row that would move / moved as ``id, run_date, stage, model,
batch, cost_usd_before, cost_usd_after`` — ``--apply`` overwrites the stored
cost in place, so that file is the only per-row record of what the ledger
said before. Run the dry-run with ``--csv`` first, check the new total against
the invoice for the affected dates (the weekly reconciliation is ledger vs the
published price table when ``ANTHROPIC_ADMIN_KEY`` is unset — nothing in the
repo can confirm the external fact), and only then ``--apply``. Reads
``DATABASE_URL`` from ``.env`` like every other script, so run it from the
project root (on the droplet, first::

    sudo -u ainews bash -lc 'cd /home/ainews/mono/ai_news && .venv/bin/python \\
        scripts/reprice_llm_usage.py --since 2026-09-01 --csv /tmp/reprice-2026-09-11.csv'

then the same line with ``--apply`` added).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import os
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# The pre-deploy runbook runs a copy of this file from /tmp with the project
# root as cwd — `python /tmp/x.py` puts /tmp on the path, never the cwd.
# Appended (not first) so it can't shadow the checkout.
sys.path.append(os.getcwd())

from sqlalchemy import select  # noqa: E402

from ai_news import config, db  # noqa: E402
from ai_news.llm.pricing import charged_upstream, compute_cost_usd  # noqa: E402
from ai_news.models import LlmUsage  # noqa: E402

logging.basicConfig(level=logging.WARNING)

# A stored float and a recomputed one for the same inputs can differ by float
# noise (the value went through the DB); anything under this is "unchanged".
_EPSILON = 1e-9


def repriced_cost(row: LlmUsage) -> float:
    """The row's cost under the current table — the provider's own formula."""
    return compute_cost_usd(
        row.model,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cache_read_tokens=row.cache_read_tokens,
        cache_write_tokens=row.cache_write_tokens,
        web_search_requests=row.web_search_requests,
        web_fetch_requests=row.web_fetch_requests,
        batch=row.batch,
        on=row.run_date,
    )


async def reprice(session, *, apply: bool, since: date | None = None) -> dict:
    """Recompute every ``llm_usage`` row (from ``since``, if given).

    Returns ``{"rows", "changed", "before", "after", "by_model", "by_day",
    "changes"}`` — ``by_model`` / ``by_day`` map to ``(before, after)`` dollar
    pairs over the CHANGED rows only, and ``changes`` lists each changed row
    as a dict (``CHANGE_FIELDS``) in scan order — the per-row audit trail
    ``--csv`` writes, since ``apply`` overwrites the stored cost in place.
    Writes only with ``apply`` and leaves the commit to the caller.
    """
    q = select(LlmUsage).order_by(LlmUsage.run_date, LlmUsage.created_at)
    if since is not None:
        q = q.where(LlmUsage.run_date >= since)
    rows = (await session.execute(q)).scalars().all()
    before = after = 0.0
    by_model: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    by_day: dict[date, list[float]] = defaultdict(lambda: [0.0, 0.0])
    changes: list[dict] = []
    for r in rows:
        # An OpenRouter row stores the charge OpenRouter reported; the table
        # would re-price its search QUERIES as billed calls (~3-4x too high).
        new = r.cost_usd if charged_upstream(r.model) else repriced_cost(r)
        before += r.cost_usd
        after += new
        if abs(new - r.cost_usd) <= _EPSILON:
            continue
        by_model[r.model][0] += r.cost_usd
        by_model[r.model][1] += new
        by_day[r.run_date][0] += r.cost_usd
        by_day[r.run_date][1] += new
        changes.append({
            "id": str(r.id), "run_date": r.run_date.isoformat(), "stage": r.stage,
            "model": r.model, "batch": int(r.batch),
            "cost_usd_before": repr(r.cost_usd), "cost_usd_after": repr(new),
        })
        if apply:
            r.cost_usd = new
    return {
        "rows": len(rows), "changed": len(changes), "before": before, "after": after,
        "by_model": {m: tuple(v) for m, v in by_model.items()},
        "by_day": {d: tuple(v) for d, v in by_day.items()},
        "changes": changes,
    }


CHANGE_FIELDS = ("id", "run_date", "stage", "model", "batch", "cost_usd_before", "cost_usd_after")


def write_changes_csv(changes: list[dict], out: TextIO) -> None:
    """The per-row before/after of every changed row. ``repr`` floats so the
    old value round-trips exactly (the point of an audit trail)."""
    w = csv.DictWriter(out, fieldnames=CHANGE_FIELDS)
    w.writeheader()
    w.writerows(changes)


def _report(result: dict, *, apply: bool) -> None:
    verb = "repriced" if apply else "would reprice"
    print(f"{result['rows']} row(s) scanned; {verb} {result['changed']}")
    if not result["changed"]:
        return
    print(f"  total: ${result['before']:.4f} -> ${result['after']:.4f} "
          f"({result['after'] - result['before']:+.4f})")
    print("  by model (changed rows only):")
    for m, (b, a) in sorted(result["by_model"].items(), key=lambda kv: kv[1][0] - kv[1][1], reverse=True):
        print(f"    {m:<28} ${b:9.4f} -> ${a:9.4f} ({a - b:+.4f})")
    print("  by editorial date (changed rows only):")
    for d, (b, a) in sorted(result["by_day"].items()):
        print(f"    {d.isoformat()}  ${b:9.4f} -> ${a:9.4f} ({a - b:+.4f})")


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--apply", action="store_true", help="write the corrected costs (default: dry-run)")
    ap.add_argument("--since", type=date.fromisoformat, default=None,
                    help="only rows with run_date >= this editorial date (default: every row)")
    ap.add_argument("--csv", type=Path, default=None, metavar="PATH",
                    help="write every changed row's id/model/date/before/after here "
                         "(dry-run and --apply alike; --apply keeps no other record of the old cost)")
    args = ap.parse_args()

    config.require_database()
    db.init_db()
    async with db.get_session_factory()() as session:
        result = await reprice(session, apply=args.apply, since=args.since)
        if args.csv is not None:
            # Before the commit: if the dump fails, nothing has been overwritten.
            with args.csv.open("w", newline="") as f:
                write_changes_csv(result["changes"], f)
        if args.apply:
            await session.commit()
    await db.dispose_db()
    _report(result, apply=args.apply)
    if args.csv is not None:
        print(f"  per-row before/after written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
