#!/usr/bin/env python
"""Live lab harness: run the REAL pipeline on a throwaway SQLite DB.

The fastest way to sanity-check the whole gather→rate→compare system against
TODAY's actual news (real network ingest, real LLM scoring/assembly) without
touching the dev/prod Postgres. Stages are independent so prompt/model
iteration doesn't re-pay ingestion:

  python scripts/live_lab_run.py ingest          # network fetch -> items (NEW)
  python scripts/live_lab_run.py score           # live LLM scoring of NEW items
  python scripts/live_lab_run.py assemble        # live LLM assembly -> issue
  python scripts/live_lab_run.py report [--probe KEYWORD]...   # funnel report
  python scripts/live_lab_run.py reset-scores    # items -> NEW, issues deleted
  python scripts/live_lab_run.py all [--probe KEYWORD]...

``--probe`` greps title/summary/url case-insensitively and reports where each
matching item sits in the funnel — use it with stories you KNOW broke today to
verify the system surfaces them (and to find which stage loses them).

Env knobs (read before app config):
  LAB_DB              SQLite path (default /tmp/ainews_lab/lab.db)
  LAB_SCORING_MODEL   default claude-sonnet-5-5     (prod-like)
  LAB_ASSEMBLY_MODEL  default claude-fable-5-2      (prod-like)
  LAB_SEARCH_MODEL    default claude-sonnet-5-5     (prod-like)
  LAB_LOOKBACK_DAYS   first-run ingest window (default 2)

Costs real API money (scoring ~600 first-run items on Sonnet 5.5 ≈ a dollar or
two, much less on a steady-state day) and advances no prod state.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DB_PATH = os.environ.get("LAB_DB", "/tmp/ainews_lab/lab.db")

# Mask .env BEFORE importing ai_news.config (load_dotenv won't override these):
# no Manifold (not under test, slow), no Mailgun (never send from the lab),
# prod-like models unless overridden, batch scoring (one batch, parallel).
os.environ["MANIFOLD_ENABLED"] = "false"
os.environ["MAILGUN_API_KEY"] = ""
os.environ["MAILGUN_DOMAIN"] = ""
os.environ.setdefault("AI_SCORING_MODEL",
                      os.environ.get("LAB_SCORING_MODEL", "claude-sonnet-5-5"))
os.environ.setdefault("AI_ASSEMBLY_MODEL",
                      os.environ.get("LAB_ASSEMBLY_MODEL", "claude-fable-5-2"))
os.environ.setdefault("AI_SEARCH_MODEL",
                      os.environ.get("LAB_SEARCH_MODEL", "claude-sonnet-5-5"))
os.environ.setdefault("AI_ASSEMBLY_WEB_SEARCH", "1")
os.environ.setdefault("AI_SCORING_USE_BATCH", "true")
os.environ.setdefault("FIRST_RUN_LOOKBACK_DAYS",
                      os.environ.get("LAB_LOOKBACK_DAYS", "2"))

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from sqlalchemy import select, text  # noqa: E402

from ai_news import config, db  # noqa: E402
from ai_news.models import Issue, Item, Source  # noqa: E402
from ai_news.pipeline.assemble import assemble_issue  # noqa: E402
from ai_news.pipeline.ingest import ingest  # noqa: E402
from ai_news.pipeline.score import score_new_items  # noqa: E402
from ai_news.sources.seed import ensure_sources_seeded  # noqa: E402


async def _init():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    db.init_db(f"sqlite+aiosqlite:///{DB_PATH}")
    await db.create_all()


async def stage_ingest():
    async with db.session_scope() as s:
        n = await ensure_sources_seeded(s)
        print(f"seeded {n} new sources")
    async with db.session_scope() as s:
        items = await ingest(s)
        print(f"\n=== INGESTED {len(items)} new items ===")


async def stage_score():
    async with db.session_scope() as s:
        kept = await score_new_items(s)
        print(f"\n=== SCORED: {len(kept)} kept above threshold ===")


async def stage_assemble():
    async with db.session_scope() as s:
        issue = await assemble_issue(s)
        print(f"\n=== ASSEMBLED issue {issue.run_date}: {issue.item_count} items ===")
        print("subject:", issue.subject)


async def stage_reset_scores():
    async with db.session_scope() as s:
        await s.execute(text(
            "UPDATE items SET status='new', relevance_score=NULL, "
            "relevance_reason=NULL, categories='{}', issue_id=NULL, "
            "position=NULL, blurb=NULL, blurb_spans=NULL"
        ))
        await s.execute(text("DELETE FROM issues"))
        print("reset: all items -> NEW, issues deleted")


async def stage_report(probes: list[str]):
    async with db.session_scope() as s:
        rows = (await s.execute(
            select(Item, Source.name).join(Source, Item.source_id == Source.id, isouter=True)
        )).all()
        issues = (await s.execute(select(Issue))).scalars().all()

        by_status: dict[str, int] = {}
        for it, _src in rows:
            by_status[str(it.status)] = by_status.get(str(it.status), 0) + 1
        print(f"\n=== FUNNEL ({len(rows)} items) ===")
        print("by status:", by_status)

        per_source: dict[str, int] = {}
        for _it, src in rows:
            per_source[src or "(no source)"] = per_source.get(src or "(no source)", 0) + 1
        print("\nper source:")
        for k, v in sorted(per_source.items(), key=lambda kv: -kv[1]):
            print(f"  {v:4d}  {k}")

        scored = [(it, src) for it, src in rows if it.relevance_score is not None]
        scored.sort(key=lambda r: -(r[0].relevance_score or 0))
        print("\n=== TOP 30 BY SCORE ===")
        for it, src in scored[:30]:
            print(f"  {it.relevance_score:3d} [{it.status:>8}] ({src}) {it.title[:110]}")
            print(f"        reason: {(it.relevance_reason or '')[:160]}")

        if probes:
            print("\n=== PROBES ===")
            for kw in probes:
                kw_l = kw.lower()
                hits = [
                    (it, src) for it, src in rows
                    if kw_l in f"{it.title} {it.summary or ''} {it.url}".lower()
                ]
                print(f"\n-- '{kw}': {len(hits)} item(s)")
                for it, src in sorted(hits, key=lambda h: -(h[0].relevance_score or 0))[:10]:
                    print(f"   score={it.relevance_score} status={it.status} ({src})")
                    print(f"   title: {it.title[:140]}")
                    print(f"   url:   {it.url[:120]}")
                    print(f"   reason: {(it.relevance_reason or '')[:200]}")

        print("\n=== ISSUES ===")
        for iss in issues:
            print(f"\nissue {iss.run_date} [{iss.status}] {iss.item_count} items")
            print("subject:", iss.subject)
            print("intro:", iss.intro)
            its = (await s.execute(
                select(Item).where(Item.issue_id == iss.id).order_by(Item.position)
            )).scalars().all()
            for it in its:
                print(f"  {it.position}. ({it.relevance_score}) {it.title[:110]}")
                print(f"     blurb: {(it.blurb or '')[:250]}")
                print(f"     url: {it.url[:120]}")


async def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", default="all",
                    choices=["ingest", "score", "assemble", "report", "reset-scores", "all"])
    ap.add_argument("--probe", action="append", default=[],
                    help="keyword to trace through the funnel (repeatable)")
    args = ap.parse_args()

    config.require_llm()  # fail fast: every stage but report needs the live key
    await _init()
    if args.stage in ("ingest", "all"):
        await stage_ingest()
    if args.stage in ("score", "all"):
        await stage_score()
    if args.stage in ("assemble", "all"):
        await stage_assemble()
    if args.stage == "reset-scores":
        await stage_reset_scores()
    if args.stage in ("report", "all"):
        await stage_report(args.probe)


if __name__ == "__main__":
    asyncio.run(main())
