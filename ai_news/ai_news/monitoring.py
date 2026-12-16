"""Dead-man's-switch heartbeat for the daily run.

A scheduled run pings ``config.HEARTBEAT_URL`` on success and ``<url>/fail`` on
failure (the Healthchecks.io convention — works with any compatible monitor,
self-hosted included). The monitor's value is *absence detection*: it alerts when
the expected success ping doesn't arrive, which is the one failure mode the
systemd ``OnFailure`` email can't catch — a timer that never fires never fails.

Every call is **best-effort**: a ping that errors or times out is logged and
swallowed, never propagated, so monitoring can never break the digest.
"""

from __future__ import annotations

import logging

import httpx

from ai_news import config
from integuide.privacy import mask_email

logger = logging.getLogger(__name__)

# Short timeout — a slow/unreachable monitor must not hold up the run.
_PING_TIMEOUT_S = 10


async def ping_heartbeat(*, success: bool = True) -> bool:
    """Ping the heartbeat monitor. Returns True if a ping was sent (and 2xx'd).

    No-op (returns False) when ``HEARTBEAT_URL`` is unset. Never raises.
    """
    if not config.HEARTBEAT_URL:
        return False
    url = config.HEARTBEAT_URL if success else f"{config.HEARTBEAT_URL}/fail"
    try:
        async with httpx.AsyncClient(timeout=_PING_TIMEOUT_S) as client:
            resp = await client.get(url)
        resp.raise_for_status()
        logger.info("Heartbeat pinged (%s)", "ok" if success else "fail")
        return True
    except Exception as exc:  # never let monitoring break the run
        logger.warning("Heartbeat ping failed (%s): %s", url, exc)
        return False


def delivery_failed(client, result) -> bool:
    """Did a ``MailgunClient.send`` return value signal a failed delivery?

    The client signals an API-level failure (revoked key, rate limit, Mailgun
    5xx) by returning ``None``, not raising. ``None`` from an *unconfigured*
    client is the dev log-only fallback — not a failure. Injected clients
    without ``is_configured`` are presumed real. This is THE single reading of
    that contract — ``digest.send_issue`` and ``send_checked`` both use it, so
    a change to MailgunClient's signalling has one place to land.
    """
    return result is None and getattr(client, "is_configured", True)


async def send_checked(client, *, to: str, subject: str, text: str, what: str,
                       reply_to: str | None = None) -> bool:
    """Send a notification email and tell the truth about delivery.

    ``reply_to``: an alert or notice to the maintainer that is not meant to be
    answered through the review webhook passes its own ``to`` here. Without a
    Reply-To a reply goes to our From, whose inbound route is the review
    webhook, and a tokenless reply from him during a review window is read as
    a reply to the edition in review (an edit, or "thanks" committing the
    send). ``tests/test_maintainer_mail_reply_to.py`` walks every such send.

    A bare ``await client.send(...)`` followed by a success log lies exactly
    when the alert mattered (see :func:`delivery_failed`). Returns True only
    when the send plausibly went out (including the unconfigured dev log-only
    fallback); logs a WARNING and returns False otherwise. Never raises —
    these are best-effort notifications and must not break the run they're
    reporting on.
    """
    try:
        result = await client.send(to=to, subject=subject, text=text, reply_to=reply_to)
    except Exception as exc:
        logger.warning("%s NOT delivered to %s: %s", what, mask_email(to), exc)
        return False
    if delivery_failed(client, result):
        logger.warning("%s NOT delivered to %s: Mailgun API error (see client log)", what, mask_email(to))
        return False
    return True
