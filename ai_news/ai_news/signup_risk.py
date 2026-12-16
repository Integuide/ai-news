"""Signup risk signals + the daily signup-anomaly tripwire.

Defense-in-depth behind the form-level anti-spam traps (``antispam.py``). A
list-bombing wave was stopped by those traps, but a smarter bot that
fetches a real challenge token walks straight through them — so ``/subscribe``
also asks: does this *signup* look like a bot? The bot signups came from Tor exits or
from IPs that had just tripped a spam trap, which ordinary residential and
office connections don't — so the signals below cost real subscribers little.

A risky signup is not blocked: it degrades to **confirm-by-email** (the
confirm-to-return machinery), so a mistaken flag costs a real reader one
click, never a silent drop — and a list-bombing victim simply never confirms
and never enters the list.

Three signals, checked at signup time (``assess``):

1. **Tor exit** — the signup IP is a current Tor exit node (the project
   publishes the list; cached ~12h, **fail-open**: an unreachable list is
   treated as "no signal", never as a reason to gate anyone).
2. **Recent spam-trap IP** — the IP's /24 tripped one of our own form traps
   (contact or subscribe) in the last 24h. The observed bot posts contact spam
   and signups from the same Tor exits, so a trap trip marks the whole subnet.
3. **Subnet burst** — several signups from one /24 in 24h. Real signups come
   one address per connection and rarely cluster.

The trap/burst memories are **in-process** (single-worker deployment, like the
admin RunManager): a restart clears them, which is acceptable because the Tor
check — the strongest signal — is stateless. We deliberately do NOT persist
IPs to the database (the signup path has a "we never collect IPs" stance;
these short-lived counters are the narrow exception and never touch disk).

``check_signup_anomaly`` is a day-one tripwire for such a wave: scheduled
pipeline runs compare the last 24h of recorded signups against the trailing
two-week average and email the maintainer when growth is anomalous — pointing
at the ops panel's Recent signups table for triage.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import time
from datetime import datetime, timedelta, timezone

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.models import SubscriberEvent, SubscriberEventType

logger = logging.getLogger(__name__)

TOR_EXIT_LIST_URL = "https://check.torproject.org/torbulkexitlist"
_TOR_TTL_S = 12 * 3600
_TOR_RETRY_S = 15 * 60  # after a failed fetch, don't hammer the list
_TRAP_WINDOW_S = 24 * 3600
_SIGNUP_WINDOW_S = 24 * 3600
_MAX_TRACKED_SUBNETS = 4096  # bounded memory; oldest entries pruned


def _subnet(ip: str) -> str | None:
    """The /24 (v4) or /64 (v6) the address belongs to; None for a non-IP
    (e.g. the TestClient's literal "testclient" host) — no signals apply."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return None
    bits = 24 if addr.version == 4 else 64
    return str(ipaddress.ip_network(f"{ip}/{bits}", strict=False))


# --- Tor exit list (cached, fail-open, refreshed off the request path) -------

_tor_exits: frozenset[str] = frozenset()
_tor_next_fetch: float = 0.0
_tor_lock = asyncio.Lock()
_tor_task: asyncio.Task | None = None


async def _current_tor_exits() -> frozenset[str]:
    """The cached exit set — NEVER blocks the signup request on the fetch.

    Stale-while-revalidate: a due refresh is kicked off as a background task
    and the caller gets whatever the cache currently holds (possibly the empty
    first-boot set — fail-open, the other signals still apply). So the worst
    case for a real reader is a signup judged without the Tor signal, never a
    signup waiting up to the fetch timeout.
    """
    if time.time() >= _tor_next_fetch:
        _spawn_tor_refresh()
    return _tor_exits


def _spawn_tor_refresh() -> None:
    global _tor_task
    if _tor_task is not None and not _tor_task.done():
        return
    _tor_task = asyncio.get_running_loop().create_task(_refresh_tor())


async def _refresh_tor() -> None:
    global _tor_exits, _tor_next_fetch
    async with _tor_lock:
        if time.time() < _tor_next_fetch:  # another task refreshed it
            return
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(TOR_EXIT_LIST_URL)
                resp.raise_for_status()
            exits = frozenset(
                line.strip()
                for line in resp.text.splitlines()
                if line.strip() and not line.startswith("#")
            )
            if exits:
                _tor_exits = exits
                _tor_next_fetch = time.time() + _TOR_TTL_S
                logger.info("Tor exit list refreshed: %d exits", len(exits))
            else:
                # An empty 200 body is a broken fetch, not an empty network —
                # keep any previous list and retry on the short fuse rather
                # than parking a dead signal for a whole TTL.
                _tor_next_fetch = time.time() + _TOR_RETRY_S
                logger.warning("Tor exit list fetch returned empty body (fail-open)")
        except Exception as exc:
            # Fail-open: no list → no signal. Keep any previous list and retry
            # on a short fuse; infrastructure failure must never gate a signup.
            _tor_next_fetch = time.time() + _TOR_RETRY_S
            logger.warning("Tor exit list fetch failed (fail-open): %s", exc)


# --- In-process trap + signup memories ---------------------------------------

_trap_subnets: dict[str, float] = {}  # subnet -> last trap-trip epoch
_signup_times: dict[str, list[float]] = {}  # subnet -> recent signup epochs


def _prune(now: float) -> None:
    for subnet, ts in list(_trap_subnets.items()):
        if now - ts > _TRAP_WINDOW_S:
            del _trap_subnets[subnet]
    for subnet, times in list(_signup_times.items()):
        fresh = [t for t in times if now - t <= _SIGNUP_WINDOW_S]
        if fresh:
            _signup_times[subnet] = fresh
        else:
            del _signup_times[subnet]
    # Hard cap (a rotating-IP flood must not grow memory unboundedly): drop the
    # stalest entries beyond the cap.
    for store in (_trap_subnets, _signup_times):
        if len(store) > _MAX_TRACKED_SUBNETS:
            key_ts = (
                sorted(store, key=store.get)  # type: ignore[arg-type]
                if store is _trap_subnets
                else sorted(store, key=lambda k: max(store[k]))
            )
            for key in key_ts[: len(store) - _MAX_TRACKED_SUBNETS]:
                del store[key]


def note_trap(ip: str) -> None:
    """Record a form-trap trip (contact or subscribe) against the IP's subnet."""
    subnet = _subnet(ip)
    if subnet is None:
        return
    now = time.time()
    _trap_subnets[subnet] = now
    _prune(now)


def note_signup(ip: str) -> None:
    """Record a new-subscriber creation (gated or not) for burst counting."""
    subnet = _subnet(ip)
    if subnet is None:
        return
    now = time.time()
    _signup_times.setdefault(subnet, []).append(now)
    _prune(now)


async def assess(ip: str) -> str | None:
    """The signup's risk verdict: a reason string, or None for a clean signup.

    Every check fails toward None — this function must never make a real
    signup harder by accident (the flag's only consequence is confirm-by-email,
    but even that one click shouldn't be spent on infrastructure noise).
    """
    if not config.SIGNUP_RISK_ENABLED:
        return None
    subnet = _subnet(ip)
    if subnet is None:
        return None
    now = time.time()
    trap_ts = _trap_subnets.get(subnet)
    if trap_ts is not None and now - trap_ts <= _TRAP_WINDOW_S:
        return "recent-spam-ip"
    recent = [t for t in _signup_times.get(subnet, []) if now - t <= _SIGNUP_WINDOW_S]
    if len(recent) >= config.SIGNUP_RISK_BURST_MAX:
        return "subnet-burst"
    if ip in await _current_tor_exits():
        return "tor-exit"
    return None


def reset_state(tor_exits: set[str] | frozenset[str] | None = None) -> None:
    """Test hook: clear the in-process memories and prime the Tor cache.

    Passing a set (even empty) primes the cache far into the future so the
    suite never touches the network; None leaves the cache due for refresh.
    """
    global _tor_exits, _tor_next_fetch, _tor_task
    _trap_subnets.clear()
    _signup_times.clear()
    if _tor_task is not None and not _tor_task.done():
        _tor_task.cancel()
    _tor_task = None
    if tor_exits is None:
        _tor_exits, _tor_next_fetch = frozenset(), 0.0
    else:
        _tor_exits, _tor_next_fetch = frozenset(tor_exits), time.time() + 10 * _TOR_TTL_S


# --- The signup-anomaly tripwire ---------------------------------------------


async def check_signup_anomaly(session: AsyncSession) -> str | None:
    """Alert the maintainer when the last 24h of signups is anomalous.

    Fires when the 24h count reaches ``SIGNUP_ANOMALY_MIN`` AND exceeds
    ``SIGNUP_ANOMALY_FACTOR`` × the trailing 14-day daily average (so a young
    list's first organic burst of 2-3 doesn't alarm, and a mature list's
    normal volume doesn't mask a wave). Counts recorded subscribe events, so
    risk-gated pending signups — bots that never confirm — stay out of it;
    this is the catch-all for a bot that evades the form traps AND the risk
    gate. Returns the alert text (also emailed, best-effort) or None.
    """
    now = datetime.now(timezone.utc)
    base_start = now - timedelta(days=15)
    day_ago = now - timedelta(days=1)
    rows = (
        await session.execute(
            select(SubscriberEvent.created_at).where(
                SubscriberEvent.event.in_(
                    (SubscriberEventType.SUBSCRIBED, SubscriberEventType.RESUBSCRIBED)
                ),
                SubscriberEvent.created_at >= base_start,
            )
        )
    ).scalars().all()

    def _aware(dt: datetime) -> datetime:
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt

    last_24h = sum(1 for dt in rows if _aware(dt) >= day_ago)
    prior_avg = (len(rows) - last_24h) / 14
    if last_24h < config.SIGNUP_ANOMALY_MIN:
        return None
    if last_24h <= config.SIGNUP_ANOMALY_FACTOR * prior_avg:
        return None

    note = (
        f"{last_24h} signups in the last 24h vs a trailing average of "
        f"{prior_avg:.1f}/day — possible list-bombing. Review the Recent "
        f"signups table: {config.APP_BASE_URL}/admin (Audience card)."
    )
    if config.MAINTAINER_EMAIL:
        # send_checked reads MailgunClient's None-on-API-error signal, so a
        # revoked key / Mailgun 5xx logs a WARNING instead of a silent "sent";
        # it never raises (the alert is best-effort; the log line stands).
        from integuide.email import MailgunClient

        from ai_news.monitoring import send_checked

        await send_checked(
            MailgunClient(),
            to=config.MAINTAINER_EMAIL,
            subject=f"[ai_news] Signup anomaly: {last_24h} in 24h",
            text=note,
            what="signup-anomaly alert",
            reply_to=config.MAINTAINER_EMAIL,
        )
    return note
