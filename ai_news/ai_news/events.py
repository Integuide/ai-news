"""Recording subscriber-lifecycle events (the demand-side history).

A thin helper so signup/unsubscribe (``server/routes.py``) and the Mailgun
deliverability webhook (``server/review_routes.py``) write the append-only
:class:`~ai_news.models.SubscriberEvent` log the same way. The row is added to
the caller's session; the caller's commit persists it. ``lock_address`` is the
lock those same two writers share.
"""

from __future__ import annotations

import hashlib
import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news.models import Subscriber, SubscriberEvent, SubscriberEventType


async def record_subscriber_event(
    session: AsyncSession,
    *,
    event: SubscriberEventType | str,
    subscriber: Subscriber | None = None,
    subscriber_id: uuid.UUID | None = None,
    source: str | None = None,
    meta: dict | None = None,
) -> SubscriberEvent:
    """Append one lifecycle event. Pass either ``subscriber`` or ``subscriber_id``."""
    if subscriber is not None and subscriber.id is None:
        # The FK needs a flushed id (UUIDMixin applies its default at flush). Flush
        # defensively so a not-yet-flushed caller can't silently write a NULL id.
        await session.flush()
    row = SubscriberEvent(
        subscriber_id=subscriber.id if subscriber is not None else subscriber_id,
        event=str(event),
        source=source,
        meta=meta or {},
    )
    session.add(row)
    return row


# pg_advisory_xact_lock's two-int form: a fixed namespace ("AINS") plus 32 bits
# of a hash of the normalized address, apart from digest's send lock ("AINF").
_ADDRESS_LOCK_NAMESPACE = 0x41494E53


async def lock_address(session: AsyncSession, email_normalized: str) -> None:
    """Hold the per-address lock until the caller's transaction ends.

    For every writer that decides from the SET of rows sharing one
    ``email_normalized``: ``/subscribe`` (is there a row for this list? has the
    address left the other list?) and the Mailgun events webhook (which rows
    are still active?). Row locks can't serialise those, because the row that
    matters may not exist yet: two signups spelling one address differently
    each found no row and each inserted one (SUB-8: the unique constraint is
    on the literal ``email``), and a bounce read the rows before a concurrent
    signup added one. Two overlapping submits for a departed address each
    minted a confirm token and sent it, the first link dead (SUB-6), and two
    concurrent events each recorded the departure (SUB-2's events half).

    Blocking and transaction-scoped: the second writer waits for the first to
    commit (~1 s when it holds a Mailgun call), then reads what it wrote. A
    hash collision only makes two addresses wait for each other. SQLite (the
    suite) has no advisory locks: a no-op there.
    """
    conn = await session.connection()
    if conn.dialect.name != "postgresql":
        return
    digest = hashlib.sha256(email_normalized.encode("utf-8")).digest()
    await session.execute(
        text("SELECT pg_advisory_xact_lock(:ns, :key)"),
        {"ns": _ADDRESS_LOCK_NAMESPACE, "key": int.from_bytes(digest[:4], "big", signed=True)},
    )
