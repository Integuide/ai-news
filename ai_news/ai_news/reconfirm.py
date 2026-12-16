"""Reconfirmation: ask existing subscribers to prove a signup was intentional.

It is for a cohort whose signups may not have been their own (a bot wave
that signed up harvested addresses, say). Each one gets a single email: click
the link to stay, or do nothing and the daily sweep
unsubscribes the row ``RECONFIRM_DAYS`` after the email went out
(``scripts/reconfirm_subscribers.py`` picks the cohort and sends).

It reuses the confirm-to-return machinery instead of adding a flow:

- **Pending = ACTIVE with a ``confirm_token``.** No other path leaves a token
  on an active row (``/confirm`` clears it, and the subscribe path mints one
  only for a suppressed row), so the pair is the marker and no migration is
  needed. ``confirm_sent_at`` is the send time the deadline counts from. Both
  are stamped only after Mailgun accepted the email, so nobody can be expired
  who was never asked.
- **The click** goes through ``/confirm`` (GET page, POST mutate, so a mail
  scanner's prefetch can't confirm anyone). It clears the token and records a
  ``reconfirmed`` event.
- **The sweep** (``expire_reconfirmations``, run on scheduled pipeline runs
  before assembly) flips an overdue row to UNSUBSCRIBED with an
  ``unsubscribed`` event, ``source="reconfirm-expired"``. It KEEPS the token,
  which leaves the row in exactly the confirm-to-return state: a late click
  resubscribes them, with the "resume" copy that state already has.
"""
from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.events import record_subscriber_event
from ai_news.models import (
    Subscriber,
    SubscriberEvent,
    SubscriberEventType,
    SubscriberList,
    SubscriberStatus,
)
from integuide.privacy import mask_email
from ai_news.restore_hold import refuse_while_held

logger = logging.getLogger(__name__)

# The UNSUBSCRIBED event's source when the sweep removes someone, so the churn
# report and analytics can tell list hygiene from a reader leaving.
EXPIRED_SOURCE = "reconfirm-expired"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: datetime) -> datetime:
    """SQLite hands persisted datetimes back naive; every stored one is UTC."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def is_pending(sub: Subscriber) -> bool:
    """True while an active subscriber has an unanswered reconfirmation."""
    return sub.status == SubscriberStatus.ACTIVE and bool(sub.confirm_token)


def last_day(sent_at: datetime) -> date:
    """The last day (Sydney) a reader has to click: the date the email names."""
    later = _aware(sent_at) + timedelta(days=config.RECONFIRM_DAYS)
    return later.astimezone(config.EDITORIAL_TZ).date()


def deadline(sent_at: datetime) -> datetime:
    """When a reconfirmation lapses: the END of the Sydney day the email names.

    Rounding to the day is what keeps the email honest whatever hour it went
    out. Sent at 05:00, an exact-instant deadline would fall before the 06:30
    sweep on the stated day itself, and the reader would lose that day's
    digest despite clicking in time by the email's own words.
    """
    next_day = last_day(sent_at) + timedelta(days=1)
    return datetime.combine(next_day, time.min, tzinfo=config.EDITORIAL_TZ).astimezone(timezone.utc)


def _list_label(sub: Subscriber) -> str:
    return "raw feed" if sub.list_key == SubscriberList.RAW else "daily digest"


def _human_date(day: date, *, weekday: bool = True) -> str:
    """'Saturday 21 November', or '21 November'."""
    text = f"{day.day} {day:%B}"
    return f"{day:%A} {text}" if weekday else text


def _local_date(dt: datetime) -> date:
    return _aware(dt).astimezone(config.EDITORIAL_TZ).date()


def reconfirm_email(sub: Subscriber, *, token: str, sent_at: datetime) -> tuple[str, str]:
    """The (subject, text) of one subscriber's reconfirmation email."""
    from ai_news.digest import confirm_url, unsubscribe_url

    label = _list_label(sub)
    signed_up = (
        _human_date(_local_date(sub.created_at), weekday=False)
        if sub.created_at else "earlier this year"
    )
    subject = f"Do you want to keep receiving the Integuide AI News {label}?"
    text = (
        f"Hi,\n\n"
        f"This address is subscribed to the Integuide AI News {label}.\n\n"
        "Your email was flagged as potentially an automated sign-up: it was "
        f"added on {signed_up}, while a bot was entering other people's "
        "addresses into our signup form. We want to make sure your "
        "subscription was intentional.\n\n"
        f"If you want to keep receiving the {label}, click here to confirm:\n\n"
        f"{confirm_url(token)}\n\n"
        f"Otherwise there's nothing to do. If we haven't heard from you by "
        f"{_human_date(last_day(sent_at))}, you'll be unsubscribed "
        "automatically and we won't email you again. Until then the "
        f"{label} keeps arriving as usual.\n\n"
        "To leave now instead:\n"
        f"{unsubscribe_url(sub.unsubscribe_token)}\n\n"
        "Sorry for the extra email, and thanks for reading.\n"
        "Integuide AI News\n"
    )
    return subject, text


async def send_reconfirmation(sub: Subscriber, *, client=None, now: datetime | None = None) -> bool:
    """Email ``sub`` a reconfirmation link; True once Mailgun accepted it.

    The token and ``confirm_sent_at`` are written only on success, so a failed
    send leaves the row exactly as it was (still active, not pending) and a
    re-run retries it. The caller commits.
    """
    from integuide.email import MailgunClient

    from ai_news.digest import unsubscribe_url

    refuse_while_held("a reconfirmation email")  # after a restore: ai_news/restore_hold.py
    now = now or _utcnow()
    token = sub.confirm_token or secrets.token_urlsafe(32)
    subject, text = reconfirm_email(sub, token=token, sent_at=now)
    unsub = unsubscribe_url(sub.unsubscribe_token)
    client = client or MailgunClient()
    try:
        result = await client.send(
            to=sub.email,
            subject=subject,
            text=text,
            reply_to=config.DIGEST_REPLY_TO or None,
            headers={
                "List-Unsubscribe": f"<{unsub}>",
                "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
            },
        )
    except Exception as exc:
        logger.warning("Reconfirmation email to %s failed: %s", mask_email(sub.email_normalized), exc)
        return False
    if result is None:  # MailgunClient returns None on an API error, never raises
        logger.warning("Reconfirmation email to %s was not accepted", mask_email(sub.email_normalized))
        return False
    sub.confirm_token = token
    sub.confirm_sent_at = now
    return True


async def confirm(session: AsyncSession, sub: Subscriber) -> None:
    """The click: the subscriber stays, the token is spent, the event recorded."""
    sub.confirm_token = None
    sub.confirm_sent_at = None
    await record_subscriber_event(
        session,
        subscriber=sub,
        event=SubscriberEventType.RECONFIRMED,
        source="email-confirm",
    )
    logger.info("Reconfirmed via link: %s (list=%s)", mask_email(sub.email_normalized), sub.list_key)


async def expire_reconfirmations(session: AsyncSession, *, now: datetime | None = None) -> int:
    """Unsubscribe every pending reconfirmation past its deadline; returns how many.

    Filtered in Python, not SQL: the candidates are a few dozen rows at most,
    and it keeps the naive-vs-aware datetime handling in one place.
    """
    now = now or _utcnow()
    candidates = (
        await session.execute(
            select(Subscriber).where(
                Subscriber.status == SubscriberStatus.ACTIVE,
                Subscriber.confirm_token.is_not(None),
                Subscriber.confirm_sent_at.is_not(None),
            )
        )
    ).scalars().all()
    expired = 0
    for sub in candidates:
        if deadline(sub.confirm_sent_at) > now:
            continue
        sub.status = SubscriberStatus.UNSUBSCRIBED
        sub.unsubscribed_at = now
        # confirm_token stays: the row is now a pending confirm-to-return, so
        # a late click on the same link resubscribes them.
        await record_subscriber_event(
            session,
            subscriber=sub,
            event=SubscriberEventType.UNSUBSCRIBED,
            source=EXPIRED_SOURCE,
        )
        logger.info(
            "Reconfirmation lapsed, unsubscribed: %s (list=%s)",
            mask_email(sub.email_normalized), sub.list_key,
        )
        expired += 1
    return expired


# --- The cohort: the report script's survey and the admin counts ------------

# A membership's state in a reconfirmation cohort, in report order.
TO_ASK, PENDING, RECONFIRMED, LAPSED, LEFT, SKIPPED = (
    "to_ask", "pending", "reconfirmed", "lapsed", "left", "skipped",
)
STATES = (TO_ASK, PENDING, RECONFIRMED, LAPSED, LEFT, SKIPPED)


@dataclass
class CohortRow:
    sub: Subscriber
    state: str


def maintainer_addresses() -> set[str]:
    """The maintainer's own addresses: in every cohort, never asked."""
    return {
        a.strip().lower() for a in (config.REVIEW_EMAIL, config.MAINTAINER_EMAIL)
        if a and a.strip()
    }


async def survey(
    session: AsyncSession, *, start: datetime, end: datetime, list_key: str | None = None
) -> list[CohortRow]:
    """Every membership created in [start, end), oldest first, with its state.

    - ``skipped``: the maintainer's own address.
    - ``lapsed``: the sweep unsubscribed it (an ``unsubscribed`` event from
      ``EXPIRED_SOURCE``) and it is still gone: that was its latest departure.
    - ``left``: not active for any other reason (the email's unsubscribe
      link, a bounce, a reader leaving before or after being asked).
    - ``pending``: asked and not yet answered (``is_pending``).
    - ``reconfirmed``: clicked in time (a ``reconfirmed`` event), or clicked
      after it lapsed, which resubscribes the row (active again, with the
      lapse on record). Without that second case a late clicker read as
      ``to_ask`` and a re-run ``--send`` would have mailed them again. Any
      route back to active counts the same (a fresh signup or a manual
      resubscribe of a lapsed row, not only a late click): the lapse on
      record is what keeps ``--send`` from asking them twice.
    - ``to_ask``: active and never asked.
    """
    # Bounded in SQL with a day's margin either side, so the HTTP route
    # doesn't load the whole table; the exact, timezone-aware test stays here
    # (SQLite hands stored datetimes back naive).
    query = select(Subscriber).where(
        Subscriber.created_at >= start - timedelta(days=1),
        Subscriber.created_at < end + timedelta(days=1),
    )
    if list_key is not None:
        query = query.where(Subscriber.list_key == list_key)
    subs = [
        s for s in (await session.execute(query)).scalars().all()
        if s.created_at is not None and start <= _aware(s.created_at) < end
        and (list_key is None or s.list_key == list_key)
    ]
    subs.sort(key=lambda s: _aware(s.created_at))
    reconfirmed_ids: set = set()
    lapsed_ids: set = set()  # the sweep lapsed it at some point
    last_departure: dict = {}  # subscriber id -> was the latest departure the sweep?
    departures = (
        SubscriberEventType.UNSUBSCRIBED, SubscriberEventType.BOUNCED,
        SubscriberEventType.COMPLAINED,
    )
    ids = [s.id for s in subs]
    if ids:
        for sub_id, event, source in (await session.execute(
            select(SubscriberEvent.subscriber_id, SubscriberEvent.event, SubscriberEvent.source)
            .where(
                SubscriberEvent.subscriber_id.in_(ids),
                SubscriberEvent.event.in_((SubscriberEventType.RECONFIRMED, *departures)),
            )
            .order_by(SubscriberEvent.created_at)
        )).all():
            if event == SubscriberEventType.RECONFIRMED:
                reconfirmed_ids.add(sub_id)
            else:
                swept = event == SubscriberEventType.UNSUBSCRIBED and source == EXPIRED_SOURCE
                last_departure[sub_id] = swept
                if swept:
                    lapsed_ids.add(sub_id)
    skip = maintainer_addresses()
    rows = []
    for s in subs:
        if s.email_normalized.lower() in skip:
            state = SKIPPED
        elif s.status != SubscriberStatus.ACTIVE:
            state = LAPSED if last_departure.get(s.id) else LEFT
        elif is_pending(s):
            state = PENDING
        elif s.id in reconfirmed_ids or s.id in lapsed_ids:
            state = RECONFIRMED
        else:
            state = TO_ASK
        rows.append(CohortRow(s, state))
    return rows
