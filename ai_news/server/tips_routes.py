"""Inbound-email webhook for maintainer tips, registered as ``tips``.

Mailgun is configured (DEPLOY.md Part 6.6) with an inbound route that forwards
mail for the tips address (e.g. ``tip@news.integuide.com``) here. The
maintainer forwards a link — a tweet, a newsletter item, an article — and the
next daily run turns it into a pre-scored, maintainer-flagged candidate item
(``ai_news.pipeline.tips``).

This channel feeds content toward subscribers with a strong inclusion prior,
so it is gated three ways and FAILS CLOSED on each:

1. **Mailgun signature** (same verification as the review-reply webhook) —
   proves the POST came from Mailgun, not a random client who found the URL.
   With no ``MAILGUN_WEBHOOK_SIGNING_KEY`` the mail is kept as a contact
   message only, never a tip.
2. **Sender allowlist** (``config.tips_allowed_senders()`` — the maintainer's
   addresses) on BOTH normalized identities: the SMTP **envelope** sender
   (``sender`` — what SPF is evaluated against) and the displayed **From**
   header (what a forger would spoof). Either failing → contact message.
3. **SPF** — Mailgun's verdict authenticates the *envelope* domain against its
   SPF policy. Combined with gate 2's envelope allowlist, a pass means the
   maintainer's own domain authorised the sending server; a fail/softfail is
   treated as spoofed → contact message, loudly logged. (Absent header →
   accepted: dev posts and some forwarding paths carry none, and gates 1+2
   still stand. SPF alone says nothing about the From header — that's why
   gate 2 checks both.)

A rejected-at-any-gate mail is never dropped silently: it lands as a
``ContactMessage(kind="tip")`` (forensic: nothing reads that table) with a
WARNING, and when its envelope or From is allowlisted, i.e. it looks like the
maintainer's own forward, ``REVIEW_EMAIL`` is told it was refused and why
(2026-11-07 audit, SUB-10).
"""

from __future__ import annotations

import logging
from email.utils import parseaddr

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.db import get_session
from ai_news.features import register_feature
from ai_news.models import ContactKind, ContactMessage, TipSubmission
from server.review_routes import (
    _notify_refused_reply,
    _spf_result,
    _timestamp_fresh,
    _verify_mailgun_signature,
)
from integuide.privacy import mask_email

logger = logging.getLogger(__name__)

router = APIRouter()

# Clamps: subject matches the column; the body cap comfortably holds a
# forwarded newsletter while bounding a hostile megabyte POST.
_MAX_SUBJECT = 500
_MAX_BODY = 20_000


def _clamp_body(body: str) -> str:
    """Cap the stored body, cutting at a whitespace boundary.

    A hard slice could bisect a URL at the cap; the link extractor would then
    surface a plausible-looking but broken prefix as a candidate item. Backing
    up to the last whitespace drops the torn fragment instead.
    """
    if len(body) <= _MAX_BODY:
        return body
    cut = body[:_MAX_BODY]
    ws = max(cut.rfind(" "), cut.rfind("\n"), cut.rfind("\t"))
    return cut[:ws] if ws > 0 else cut


@router.post("/webhooks/tips")
async def inbound_tip(
    request: Request,
    background: BackgroundTasks,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Receive a parsed inbound tip email (Mailgun route) and store it."""
    form = await request.form()

    timestamp = str(form.get("timestamp", ""))
    if not _verify_mailgun_signature(
        timestamp,
        str(form.get("token", "")),
        str(form.get("signature", "")),
    ):
        logger.warning("Tips webhook: signature verification failed")
        return JSONResponse(status_code=403, content={"ok": False, "error": "bad signature"})
    if not _timestamp_fresh(timestamp):
        logger.warning("Tips webhook: stale timestamp (possible replay), rejecting")
        return JSONResponse(status_code=403, content={"ok": False, "error": "stale timestamp"})

    subject = str(form.get("subject") or form.get("Subject") or "")
    # Two distinct sender identities, deliberately: ``sender`` is the SMTP
    # ENVELOPE address (MAIL FROM — what Mailgun's SPF verdict is evaluated
    # against), ``from`` is the header a mail client displays (what a forger
    # would spoof). Both must pass the allowlist below.
    _, envelope_addr = parseaddr(str(form.get("sender") or ""))
    _, from_addr = parseaddr(str(form.get("from") or form.get("From") or ""))
    addr = envelope_addr or from_addr
    # The full body, NOT Mailgun's quoted-history-stripped variant: a forwarded
    # email's content usually IS the quoted part, which stripped-text removes.
    body = str(form.get("body-plain") or form.get("stripped-text") or form.get("body-html") or "")

    async def _keep_as_contact(why: str) -> dict:
        logger.warning(
            "Tips webhook: %s — storing as a contact message (envelope=%r, from=%r)",
            why, mask_email(envelope_addr), mask_email(from_addr),
        )
        session.add(
            ContactMessage(
                email=(addr[:320] or None),  # column clamp, like the TipSubmission row
                body=f"[tips address] {subject}\n\n{body}"[:5000],
                kind=str(ContactKind.TIP),
            )
        )
        from integuide.email import normalize_email

        allowed = config.tips_allowed_senders()
        if config.MAILGUN_WEBHOOK_SIGNING_KEY and any(
            a and normalize_email(a) in allowed for a in (envelope_addr, from_addr)
        ):
            background.add_task(
                _notify_refused_reply, "tips", why,
                "Forward it again from your usual address.",
            )
        # Always 200 on a valid request so Mailgun doesn't retry.
        return {"ok": True}

    if not config.MAILGUN_WEBHOOK_SIGNING_KEY:
        # Fail closed: an unsigned "tip" would be an unauthenticated channel
        # into the digest's candidate pool (mirrors the review-reply gate).
        return await _keep_as_contact(
            "no MAILGUN_WEBHOOK_SIGNING_KEY — tips need a verified webhook"
        )

    from integuide.email import normalize_email

    # Allowlist BOTH identities. SPF only authenticates the ENVELOPE domain, so
    # an allowlist on the From header alone is forgeable: an attacker mails from
    # their own SPF-passing domain with a spoofed maintainer From — verdict
    # "pass", gate open. Requiring the envelope address to be allowlisted pins
    # the SPF check to the maintainer's own domain; requiring the From address
    # too covers what the maintainer (and any reply flow) actually sees. Real
    # maintainer mail always carries an envelope sender — none (a bounce-style
    # null MAIL FROM) fails closed.
    allowed = config.tips_allowed_senders()
    if not envelope_addr or normalize_email(envelope_addr) not in allowed:
        return await _keep_as_contact("envelope sender not in the tips allowlist")
    if not from_addr or normalize_email(from_addr) not in allowed:
        return await _keep_as_contact("From address not in the tips allowlist")

    spf = _spf_result(form)
    if spf is not None and spf != "pass":
        # The envelope matched the maintainer but its domain's SPF policy does
        # not authorise the server that sent this — treat as spoofed. (SPF says
        # nothing about the From header; the allowlist above covers that.)
        return await _keep_as_contact(f"SPF check was {spf!r}, not 'pass'")

    session.add(
        TipSubmission(
            sender=addr[:320],
            subject=subject[:_MAX_SUBJECT] or None,
            body=_clamp_body(body),
        )
    )
    logger.info("Tips webhook: stored tip from %s (%d chars)", mask_email(addr), len(body))
    return {"ok": True}


register_feature("tips", router)
