#!/usr/bin/env python
"""Ask a cohort of active subscribers to reconfirm their signup.

Built for a bot signup wave (#484). Every address still ACTIVE that signed
up during the wave gets one email (ai_news/reconfirm.py): clicking keeps them,
and silence unsubscribes them RECONFIRM_DAYS later through the pipeline's daily
sweep. Without --send it only reports, so the same command is the status check
afterwards:

    python scripts/reconfirm_subscribers.py --from YYYY-MM-DD --to YYYY-MM-DD
    python scripts/reconfirm_subscribers.py --from YYYY-MM-DD --to YYYY-MM-DD \\
        --send --expect N

--from and --to are UTC dates (--to exclusive) matched against each
membership's created_at. --send refuses to run unless --expect equals the
report's "to ask" count, so a wrong window fails loudly instead of mailing the
wrong people. The maintainer's own addresses are always skipped. Addresses are
never printed: each row shows the churn report's keyed 8-hex id and its
domain bucket (a public provider, else "other"), so the output is safe to
paste.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.append(os.getcwd())

from sqlalchemy import select  # noqa: E402

from ai_news import config, db, reconfirm  # noqa: E402
from ai_news.models import Subscriber  # noqa: E402

# The classification is reconfirm.survey's, shared with GET
# /admin/api/reconfirmation; the labels are this report's.
TO_ASK, PENDING, RECONFIRMED, LAPSED, LEFT, SKIPPED = (
    reconfirm.TO_ASK, reconfirm.PENDING, reconfirm.RECONFIRMED,
    reconfirm.LAPSED, reconfirm.LEFT, reconfirm.SKIPPED,
)
_LABELS = {TO_ASK: "to ask", SKIPPED: "skipped (maintainer)"}
survey = reconfirm.survey
Row = reconfirm.CohortRow


def _label(state: str) -> str:
    return _LABELS.get(state, state)


_aware = reconfirm._aware


def _pseudonym(sub: Subscriber) -> str:
    """The churn report's keyed id, so rows can be matched across the two."""
    from server.admin import _email_pseudonym

    return _email_pseudonym(sub.email_normalized)


def _domain(sub: Subscriber) -> str:
    """A public mail provider's domain, else "other" (the churn report's bucket)."""
    from server.admin import _email_domain_bucket

    return _email_domain_bucket(sub.email_normalized)


async def wave_shape(session, *, start: datetime, end: datetime, margin_days: int = 3) -> list[tuple[date, int]]:
    """Memberships created per UTC day, from margin_days before the window to
    margin_days after it (any status), so the report shows the wave's edges."""
    lo, hi = start - timedelta(days=margin_days), end + timedelta(days=margin_days)
    counts: Counter[date] = Counter()
    for (created,) in (await session.execute(select(Subscriber.created_at))).all():
        if created is not None and lo <= _aware(created) < hi:
            counts[_aware(created).date()] += 1
    days = (hi.date() - lo.date()).days
    return [(lo.date() + timedelta(days=i), counts.get(lo.date() + timedelta(days=i), 0)) for i in range(days)]


def report(rows: list[Row], shape: list[tuple[date, int]], *, start: datetime, end: datetime) -> str:
    lines = [f"Signups created {start:%Y-%m-%d} to {end:%Y-%m-%d} UTC (end exclusive), any list:", ""]
    lines.append("Signups per day (window marked *):")
    for day, n in shape:
        mark = "*" if start.date() <= day < end.date() else " "
        lines.append(f"  {mark} {day:%Y-%m-%d}  {n:3d}  {'#' * n}")
    lines.append("")
    counts = Counter(r.state for r in rows)
    lines.append("In the window: " + ", ".join(
        f"{counts.get(s, 0)} {_label(s)}" for s in reconfirm.STATES
    ))
    lines.append("")
    lines.append(f"{'id':8}  {'list':6}  {'signed up':10}  {'domain':24}  {'source':14}  state")
    for r in rows:
        s = r.sub
        state = _label(r.state)
        if r.state == PENDING and s.confirm_sent_at:
            state += f" (lapses {reconfirm.deadline(s.confirm_sent_at):%Y-%m-%d %H:%M} UTC)"
        lines.append(
            f"{_pseudonym(s):8}  {s.list_key:6}  {_aware(s.created_at):%Y-%m-%d}  "
            f"{_domain(s)[:24]:24}  {(s.signup_source or '-')[:14]:14}  {state}"
        )
    return "\n".join(lines)


async def send(session, rows: list[Row]) -> tuple[int, int]:
    """Email every TO_ASK row, committing after each so a crash keeps progress."""
    from integuide.email import MailgunClient

    from ai_news.restore_hold import refuse_while_held

    refuse_while_held("reconfirmation emails")  # before the first, not mid-cohort
    client = MailgunClient()
    sent = failed = 0
    for r in rows:
        if r.state != TO_ASK:
            continue
        if await reconfirm.send_reconfirmation(r.sub, client=client):
            await session.commit()
            sent += 1
        else:
            failed += 1
    return sent, failed


def send_refusal(to_ask: int, expect: int, *, mailgun_configured: bool) -> str | None:
    """Why --send must not go ahead, or None. These are the guards between a
    wrong window and mailing real readers, so they live apart from main()."""
    if to_ask != expect:
        return f"NOT SENT: {to_ask} to ask, but --expect {expect}."
    if not mailgun_configured:
        return "NOT SENT: Mailgun isn't configured (MAILGUN_API_KEY / MAILGUN_DOMAIN)."
    return None


def _utc_midnight(value: str) -> datetime:
    return datetime.combine(date.fromisoformat(value), time.min, tzinfo=timezone.utc)


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="start", required=True, help="first signup day, UTC (YYYY-MM-DD)")
    ap.add_argument("--to", dest="end", required=True, help="day after the last signup day, UTC (exclusive)")
    ap.add_argument("--list", choices=("digest", "raw", "all"), default="all")
    ap.add_argument("--send", action="store_true", help="email every 'to ask' row (default: report only)")
    ap.add_argument("--expect", type=int, help="with --send: the 'to ask' count the report showed")
    args = ap.parse_args()
    start, end = _utc_midnight(args.start), _utc_midnight(args.end)
    if end <= start:
        ap.error("--to must be after --from")
    if args.send and args.expect is None:
        ap.error("--send needs --expect N (the 'to ask' count from a report run)")

    config.require_database()
    db.init_db()
    try:
        async with db.get_session_factory()() as session:
            rows = await survey(
                session, start=start, end=end,
                list_key=None if args.list == "all" else args.list,
            )
            shape = await wave_shape(session, start=start, end=end)
            print(report(rows, shape, start=start, end=end))
            if not args.send:
                return 0
            to_ask = sum(1 for r in rows if r.state == TO_ASK)
            refusal = send_refusal(to_ask, args.expect, mailgun_configured=config.has_mailgun())
            if refusal:
                print(f"\n{refusal}")
                return 2
            sent, failed = await send(session, rows)
            print(f"\nSent {sent}, failed {failed}. Rows lapse after {config.RECONFIRM_DAYS} days.")
            if failed:
                print("Re-run the same --send command to retry the failures (adjust --expect).")
            return 1 if failed else 0
    finally:
        await db.dispose_db()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
