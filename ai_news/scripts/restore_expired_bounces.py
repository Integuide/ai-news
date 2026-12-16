#!/usr/bin/env python
"""Put back readers who were removed because Mailgun's retries ran out.

Until 2026-11-15 (#951) the events webhook unsubscribed a reader on every
permanent failure, including the one Mailgun reports when it stops retrying a
message (reason "old", code 602): the receiving server kept deferring and no
server ever refused the address (churn report #949). The webhook now keeps
such a reader; this script restores the ones removed before it did. Without
--apply it only reports, so the same command is the check afterwards:

    python scripts/restore_expired_bounces.py
    python scripts/restore_expired_bounces.py --apply --expect N

A reader is restored only when the expiry is the last thing that happened to
the address: every membership it removed is still unsubscribed and no event
was recorded since (someone who came back, or left again by themselves, is
left alone). A removal after a RUN of expiries (`expired_days` in the bounce's
meta) is the webhook's deliberate suppression and is never listed.

Restoring sets each membership back to active, records one `resubscribed`
event (source "restore-expired", carrying the original signup's attribution)
and clears Mailgun's own bounce suppression for the address (never a spam
complaint: see restore()). The reader is not emailed. A reconfirmation that
was pending when they were removed is pending again, with its original
deadline; one whose deadline has already passed is listed as "reconfirmation
lapsed" and left alone (the sweep would remove the reader on the next run,
and the link they were sent still brings them back). --apply refuses to run
unless --expect equals the report's "to restore" count. Addresses are never
printed: each row shows the churn report's keyed 8-hex id and its domain
bucket.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.append(os.getcwd())

from sqlalchemy import select  # noqa: E402

from ai_news import config, db, reconfirm  # noqa: E402
from ai_news.events import lock_address, record_subscriber_event  # noqa: E402
from ai_news.models import (  # noqa: E402
    Subscriber,
    SubscriberEvent,
    SubscriberEventType,
    SubscriberStatus,
)

TO_RESTORE, ACTIVE_AGAIN, CHANGED, LAPSED = (
    "to restore", "active again", "changed since", "reconfirmation lapsed",
)
_ORDER = (TO_RESTORE, ACTIVE_AGAIN, CHANGED, LAPSED)
RESTORE_SOURCE = "restore-expired"


@dataclass
class Row:
    """One removed address. Plain values only: the rows are restored one
    transaction each, and a commit or rollback expires every loaded object."""

    email_normalized: str
    bounce_id: uuid.UUID
    bounce_at: datetime
    anchor_id: uuid.UUID  # the membership the bounce was recorded against
    sub_ids: list[uuid.UUID]  # the memberships the bounce removed
    lists: list[str]
    signed_up: datetime | None
    reconfirm_lapses: datetime | None  # a reconfirmation was pending at removal
    state: str


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _is_expiry_bounce(ev: SubscriberEvent) -> bool:
    """A bounce the webhook recorded for a message Mailgun stopped retrying,
    by the webhook's own rule, and not its suppression after a run of them."""
    from server.review_routes import _is_expired_delivery

    meta = ev.meta or {}
    if meta.get("expired_days"):
        return False
    return _is_expired_delivery(str(meta.get("reason") or ""), {"code": meta.get("code")})


async def survey(
    session, *, since: datetime | None = None, now: datetime | None = None
) -> list[Row]:
    """One row per address whose LATEST Mailgun bounce was an expiry, oldest
    first, classified by what has happened to the address since."""
    now = now or datetime.now(timezone.utc)
    query = select(SubscriberEvent).where(
        SubscriberEvent.event == SubscriberEventType.BOUNCED,
        SubscriberEvent.source == "mailgun",
        SubscriberEvent.subscriber_id.is_not(None),
    )
    if since is not None:
        query = query.where(SubscriberEvent.created_at >= since)
    bounces = (
        await session.execute(query.order_by(SubscriberEvent.created_at.desc()))
    ).scalars().all()

    rows: list[Row] = []
    seen: set[str] = set()
    for bounce in bounces:
        anchor = await session.get(Subscriber, bounce.subscriber_id)
        if anchor is None or anchor.email_normalized in seen:
            continue
        seen.add(anchor.email_normalized)  # newest bounce per address decides
        if not _is_expiry_bounce(bounce):
            continue
        members = (
            await session.execute(
                select(Subscriber).where(Subscriber.email_normalized == anchor.email_normalized)
            )
        ).scalars().all()
        # The bounce names the lists it removed; a membership that had already
        # left before it is not this script's to bring back.
        lists = set((bounce.meta or {}).get("lists") or [anchor.list_key])
        removed = [s for s in members if s.list_key in lists]
        if not removed:
            continue
        later = (
            await session.execute(
                select(SubscriberEvent.id).where(
                    SubscriberEvent.subscriber_id.in_([s.id for s in members]),
                    SubscriberEvent.created_at > bounce.created_at,
                ).limit(1)
            )
        ).first()
        if all(s.status == SubscriberStatus.ACTIVE for s in removed):
            state = ACTIVE_AGAIN
        elif later is not None or any(s.status == SubscriberStatus.ACTIVE for s in removed):
            state = CHANGED
        else:
            state = TO_RESTORE
        bounce_at = _aware(bounce.created_at)
        pending = [s for s in removed if _pending_reconfirmation(s, bounce_at)]
        lapses = reconfirm.deadline(_aware(pending[0].confirm_sent_at)) if pending else None
        if state == TO_RESTORE and lapses is not None and lapses <= now:
            # Restored, the next sweep would unsubscribe them for not having
            # clicked: two events and the same outcome. Unsubscribed with the
            # token kept is where the sweep leaves a lapsed row too, and that
            # link still brings them back.
            state = LAPSED
        rows.append(Row(
            email_normalized=anchor.email_normalized,
            bounce_id=bounce.id,
            bounce_at=bounce_at,
            anchor_id=anchor.id,
            sub_ids=[s.id for s in removed],
            lists=sorted(s.list_key for s in removed),
            signed_up=min(
                (_aware(s.confirmed_at or s.created_at) for s in removed
                 if s.confirmed_at or s.created_at),
                default=None,
            ),
            reconfirm_lapses=lapses,
            state=state,
        ))
    rows.sort(key=lambda r: r.bounce_at)
    return rows


def _pending_reconfirmation(sub: Subscriber, bounce_at: datetime) -> bool:
    """The row carries a reconfirmation link mailed BEFORE it was removed, so
    restoring it makes that reconfirmation pending again."""
    return bool(
        sub.confirm_token and sub.confirm_sent_at
        and _aware(sub.confirm_sent_at) <= bounce_at
    )


def report(rows: list[Row]) -> str:
    from server.admin import _email_domain_bucket, _email_pseudonym

    lines = [
        "Readers removed because Mailgun stopped retrying a message"
        ' (reason "old" / code 602), not because a server refused them:',
        "",
        f"{'id':8}  {'removed (UTC)':16}  {'lists':10}  {'domain':24}  {'tenure':6}  state",
    ]
    for r in rows:
        tenure = f"{max(0, (r.bounce_at - r.signed_up).days)}d" if r.signed_up else "?"
        state = r.state
        if state == TO_RESTORE and r.reconfirm_lapses:
            state += f" (reconfirmation pending, lapses {r.reconfirm_lapses:%Y-%m-%d %H:%M} UTC)"
        elif state == LAPSED:
            state += f" ({r.reconfirm_lapses:%Y-%m-%d %H:%M} UTC)"
        lines.append(
            f"{_email_pseudonym(r.email_normalized):8}  {r.bounce_at:%Y-%m-%d %H:%M}  "
            f"{','.join(r.lists):10}  "
            f"{_email_domain_bucket(r.email_normalized):24}  {tenure:6}  {state}"
        )
    if not rows:
        lines.append("(none)")
    counts = {s: sum(1 for r in rows if r.state == s) for s in _ORDER}
    lines += ["", ", ".join(f"{counts[s]} {s}" for s in _ORDER)]
    return "\n".join(lines)


def apply_refusal(to_restore: int, expect: int | None) -> str | None:
    if expect is None:
        return "--apply needs --expect N (the 'to restore' count from a report run)."
    if expect != to_restore:
        return f"--expect {expect} does not match the {to_restore} to restore. Nothing changed."
    return None


def _mailgun():
    from integuide.email import MailgunClient

    return MailgunClient()


async def restore(session, row: Row) -> tuple[bool, bool]:
    """Restore one address in its own transaction. Returns (restored,
    mailgun_cleared). Re-checks under the address lock: a reader who came back
    by themselves since the survey is left as they are."""
    await lock_address(session, row.email_normalized)
    members = (
        await session.execute(
            select(Subscriber)
            .where(Subscriber.email_normalized == row.email_normalized)
            .with_for_update()
            # The survey loaded these rows in this session, and a plain
            # select hands back the loaded objects with the values they had
            # then: without this the re-check reads the survey's status.
            .execution_options(populate_existing=True)
        )
    ).scalars().all()
    removed_ids = set(row.sub_ids)
    subs = [s for s in members if s.id in removed_ids]
    later = (
        await session.execute(
            select(SubscriberEvent.id).where(
                SubscriberEvent.subscriber_id.in_([s.id for s in members]),
                SubscriberEvent.created_at > row.bounce_at,
            ).limit(1)
        )
    ).first()
    if later is not None or not subs or any(s.status != SubscriberStatus.UNSUBSCRIBED for s in subs):
        await session.rollback()
        return False, True

    for s in subs:
        s.status = SubscriberStatus.ACTIVE
        s.unsubscribed_at = None
        # confirmed_at stays: the reader's tenure runs from their signup. A
        # link mailed BEFORE the removal is a pending reconfirmation and is
        # pending again (an active row with a token: reconfirm.is_pending). A
        # link mailed since is a confirm-to-return they asked for, which this
        # restore fulfils: left on an active row it would read as a
        # reconfirmation and the sweep would unsubscribe them for not clicking.
        if s.confirm_token and not _pending_reconfirmation(s, row.bounce_at):
            s.confirm_token = None
            s.confirm_sent_at = None

    # One event per address, on the row the bounce was recorded against, as
    # the webhook counted the departure. It carries the original signup's
    # attribution, which the churn report reads from the newest signup event.
    anchor = next((s for s in subs if s.id == row.anchor_id), subs[0])
    signup = (
        await session.execute(
            select(SubscriberEvent)
            .where(
                SubscriberEvent.subscriber_id == anchor.id,
                SubscriberEvent.event.in_(
                    (SubscriberEventType.SUBSCRIBED, SubscriberEventType.RESUBSCRIBED)
                ),
            )
            .order_by(SubscriberEvent.created_at.desc())
            .limit(1)
        )
    ).scalars().first()
    meta: dict = {
        "restored_bounce": str(row.bounce_id),
        "lists": sorted(s.list_key for s in subs),
    }
    for key in ("utm", "referrer"):
        if signup is not None and (signup.meta or {}).get(key):
            meta[key] = signup.meta[key]
    await record_subscriber_event(
        session, subscriber=anchor, event=SubscriberEventType.RESUBSCRIBED,
        source=RESTORE_SOURCE, meta=meta,
    )
    addresses = sorted({s.email for s in subs})
    await session.commit()

    # After the commit, and best-effort: Mailgun drops mail to an address on
    # its own bounce list whatever our row says. A 602 should not have put
    # the address there; if it did, this is what lets tomorrow's digest out.
    # The BOUNCE list only. A spam complaint that arrived after the removal
    # left no event here (the webhook skips an address that has already
    # left), so "no event since" cannot rule one out, and the complaint is
    # the reader's own word: Mailgun keeps dropping their mail, and the
    # failure it reports for the next digest unsubscribes them again.
    cleared = True
    client = _mailgun()
    for address in addresses:
        try:
            cleared = await client.delete_suppressions(address, kinds=("bounces",)) and cleared
        except Exception:
            cleared = False
    return True, cleared


def _utc_midnight(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--since", help="only removals on or after this UTC day (YYYY-MM-DD)")
    ap.add_argument("--apply", action="store_true", help="restore every 'to restore' row (default: report only)")
    ap.add_argument("--expect", type=int, help="with --apply: the 'to restore' count the report showed")
    args = ap.parse_args()
    if args.apply and args.expect is None:
        ap.error(apply_refusal(0, None))
    since = _utc_midnight(args.since) if args.since else None

    from server.admin import _email_pseudonym

    config.require_database()
    db.init_db()
    try:
        async with db.get_session_factory()() as session:
            rows = await survey(session, since=since)
            print(report(rows))
            todo = [r for r in rows if r.state == TO_RESTORE]
            if not args.apply:
                if todo:
                    print(f"\nReport only. To restore them: --apply --expect {len(todo)}")
                return 0
            refusal = apply_refusal(len(todo), args.expect)
            if refusal:
                print(f"\n{refusal}")
                return 2
            restored = 0
            uncleared = []
            for row in todo:
                done, cleared = await restore(session, row)
                restored += done
                if done and not cleared:
                    uncleared.append(_email_pseudonym(row.email_normalized))
            print(f"\nRestored {restored} of {len(todo)}.")
            if uncleared:
                print(
                    "Mailgun's suppression could not be cleared for: "
                    + ", ".join(uncleared)
                    + ". Check Mailgun → Suppressions → Bounces for each."
                )
            return 1 if uncleared or restored != len(todo) else 0
    finally:
        await db.dispose_db()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
