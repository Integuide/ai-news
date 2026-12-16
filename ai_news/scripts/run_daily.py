#!/usr/bin/env python
"""Daily pipeline entrypoint — invoked by cron / systemd timer on the droplet.

Examples:
    python scripts/run_daily.py --dry-run     # ingest+score+assemble, render, no send
    python scripts/run_daily.py --send        # ...and send straight to subscribers
    python scripts/run_daily.py               # assemble only (no send)

Human-review loop (two scheduled steps + a catch-up poll; see DEPLOY.md):
    python scripts/run_daily.py --preview     # step 1: assemble + email the maintainer
    python scripts/run_daily.py --finalize    # step 2 (~1h later): apply replies + send
    python scripts/run_daily.py --finalize --catchup # dense catch-up tick (quiet when idle)
    python scripts/run_daily.py --finalize --force   # ...ignoring the wait window

Requires DATABASE_URL (Postgres) and ANTHROPIC_API_KEY — the run fails fast if
either is missing (no silent SQLite/stub fallback). With no Mailgun config,
sends are still just logged instead of delivered (dev fallback).

In production (ENVIRONMENT=production) scoring runs on Sonnet 5.5 through the
async Message Batches API, so a run blocks while the batch processes (capped by
AI_BATCH_MAX_WAIT, then falls back to synchronous). For a quick manual check set
AI_SCORING_USE_BATCH=0 to score synchronously. The editorial calls
(assembly with its web check, revise) are always synchronous.
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_news import config  # noqa: E402
from ai_news.db import dispose_db, init_db  # noqa: E402
from ai_news.monitoring import ping_heartbeat  # noqa: E402
from ai_news import run_state  # noqa: E402
from ai_news.pipeline import finalize_due_reviews, run_daily, today_edition_sent  # noqa: E402


# How long --preview / --send wait for the pipeline lock (pipeline/run.py
# pipeline_lock) when another run holds it — a test run started just before
# the 06:30 timer, typically 40 min and 110 at the p95, delays the morning
# rather than failing it. Manual dry runs and panel runs never wait.
SCHEDULED_LOCK_WAIT_S = 2 * 3600


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx logs one INFO line per request, and the batch poll fires one every
    # 30s — a stuck 2h scoring batch once wrote ~240 identical lines that buried
    # the run's own signal in the journal. Every event httpx would show already
    # has a first-party log line (batch submit/progress, email sends, heartbeat),
    # so keep httpx at WARNING unless --verbose asks for the wire log. The
    # Anthropic SDK (1.x) logs its request lines through httpx2.
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.NOTSET if verbose else logging.WARNING)


def _unsent_count(results: list[dict]) -> int:
    """Finalize results that did NOT cleanly send: a held edition
    (sent_to == -2), a not-yet-elapsed window (-1), or a duplicate-run_date hold
    (sent_to == 0 plus a "skipped" marker). A hold that EXPIRED this pass
    (sent_to == 0 plus "expired": a newer edition went out, so it will never
    be sent and nobody owes it an answer) is not one. Each means a digest that didn't go
    out — the dead-man's-switch must see those as failures, or a stuck digest
    looks like a healthy run. A plain sent_to == 0 (no active subscribers) is
    still a clean send."""
    return sum(1 for r in results if r.get("sent_to", 0) < 0 or "skipped" in r)


def _mode_name(args) -> str:
    """What this invocation is doing — for the log line and the run record."""
    if args.finalize:
        return "finalize-catchup" if args.catchup else "finalize"
    if args.preview:
        return "preview"
    if args.send:
        return "send"
    return "dry-run" if args.dry_run else "assemble"


async def _main(args) -> int:
    init_db()
    # Publish "a run is happening" for the ops panel, which otherwise only sees
    # runs it started itself and reads `idle` right through a scheduled morning
    # (see ai_news/run_state.py). Best-effort throughout: never raises.
    run_state.begin(_mode_name(args))
    # A scheduled (cron/timer) run pings the dead-man's-switch monitor: success
    # at the end, "/fail" on a crash. Dry-run / plain-assemble are manual checks,
    # not the daily obligation, so they don't ping. No-op if HEARTBEAT_URL unset.
    scheduled = (args.finalize or args.preview or args.send) and not args.dry_run
    # Whether to ping at all: catch-up ticks fire every minute through the
    # review window and are idle on
    # a normal day — pinging every idle tick would drown the once-a-day signal
    # the dead-man's-switch watches. They ping only when they act (see below).
    ping = scheduled
    unsent = 0
    idle_tick = False
    try:
        if args.finalize:
            results = await finalize_due_reviews(
                dry_run=args.dry_run, force=args.force, catchup=args.catchup
            )
            payload = {"finalized": results}
            if args.catchup:
                # Real failures only: a newly-held edition (-2: a reply that
                # couldn't be applied, or a stub-assembled edition nobody
                # replied to) or a duplicate
                # hold. A window still open (-1) or nothing IN_REVIEW is the
                # catch-up's normal idle state — stay silent (no ping) so an
                # idle tick can't repaint a missed morning green.
                unsent = sum(1 for r in results if r.get("sent_to") == -2 or "skipped" in r)
                # An expired hold is not a tick acting on a digest either: it
                # sent nothing, so it must not ping green (the maintainer is
                # emailed about it; the primary's ping stays the day's signal).
                acted = any(
                    r.get("sent_to", -1) >= 0 and "skipped" not in r and "expired" not in r
                    for r in results
                )
                ping = scheduled and (acted or unsent > 0)
                # The same predicate decides whether this tick is worth a
                # run-state record: an idle tick must not overwrite the
                # morning run's summary either (see run_state.abandon).
                idle_tick = not (acted or unsent > 0)
            else:
                unsent = _unsent_count(results)
                if scheduled and not unsent and not await today_edition_sent():
                    # Nothing was IN_REVIEW *and* today's edition isn't out:
                    # the preview run is late (e.g. a slow scoring batch) or
                    # failed. This used to ping green — the silent day-slip of
                    # 2026-07-02. Count it as a miss; the catch-up timer will
                    # send once the (email-anchored) review window elapses.
                    unsent = 1
                    logging.error(
                        "Finalize found nothing to send and today's edition is not "
                        "SENT — the preview run is late or failed; the catch-up "
                        "finalize timer will send it once the review window elapses"
                    )
                # A primary finalize that found nothing IN_REVIEW and nothing
                # amiss is as idle as an idle tick: a catch-up tick already
                # sent (after the reply, or at the 09:30 no-reply floor) and
                # its record IS the morning's send summary. Since the primary
                # waits for the flock instead of losing the 10:00:00 race
                # (2026-09-18) it actually runs every morning, and finishing
                # its own empty record here would displace that summary at
                # 10:00 every punctual day. The MISS
                # above is not idle — its record stays.
                idle_tick = not results and not unsent
        else:
            summary = await run_daily(
                send=args.send, dry_run=args.dry_run, preview=args.preview,
                lock_wait_s=SCHEDULED_LOCK_WAIT_S if scheduled else 0,
            )
            payload = summary.as_dict()
    except Exception as exc:
        # A crash pings fail even on a catch-up tick — a crash is never idle.
        run_state.finish("error", error=f"{type(exc).__name__}: {exc}")
        if scheduled:
            await ping_heartbeat(success=False)
        raise
    finally:
        await dispose_db()
    if idle_tick:
        run_state.abandon()
    else:
        run_state.finish("done", summary=payload)
    if unsent:
        logging.error("Finalize did NOT send %d issue(s) (held edition, early window, "
                      "or duplicate run_date — see the results); review/send manually",
                      unsent)
    if ping:
        await ping_heartbeat(success=not unsent)
    print(json.dumps(payload, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the daily ai_news pipeline")
    parser.add_argument("--send", action="store_true", help="send the digest straight to active subscribers")
    parser.add_argument("--dry-run", action="store_true", help="render + count recipients but don't send")
    parser.add_argument("--preview", action="store_true",
                        help="review step 1: assemble + email the maintainer, mark IN_REVIEW")
    parser.add_argument("--finalize", action="store_true",
                        help="review step 2: apply any replies to in-review issues and send")
    parser.add_argument("--force", action="store_true",
                        help="with --finalize, send even if the review window hasn't elapsed")
    parser.add_argument("--catchup", action="store_true",
                        help="with --finalize, run as a quiet catch-up tick: skip issues "
                             "already held (maintainer alerted), ping the heartbeat only when acting")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.catchup and not args.finalize:
        parser.error("--catchup requires --finalize")

    _configure_logging(args.verbose)
    # Fail fast before doing any work: real runs require Postgres + a live key.
    try:
        config.require_database()
        config.require_llm()
    except config.ConfigError as exc:
        logging.error("%s", exc)
        return 2
    logging.info(
        "ai_news daily run | db=%s | llm=%s | mode=%s",
        "sqlite" if config.is_sqlite() else "postgres",
        "claude" if config.has_llm() else "stub",
        _mode_name(args),
    )
    return asyncio.run(_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
