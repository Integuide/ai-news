"""Inbound-email webhook for the human-review loop, registered as ``review``.

Mailgun is configured (DEPLOY.md) with an inbound route that forwards replies to
the review preview here. We verify Mailgun's signature, pull the review token out
of the (``Re:``-prefixed) subject, and store the reply against its in-review
issue. The daily finalize step applies it before sending.

With no signing key configured the endpoint still accepts a plain form POST
(dev convenience) but stores the mail as a **contact message only** — it never
becomes a review reply. The reply channel mutates editorial state (unfenced
instructions to the revise LLM), so it fails closed; set
``MAILGUN_WEBHOOK_SIGNING_KEY`` to exercise the full loop, even locally.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from email.utils import parseaddr

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.db import get_session
from ai_news.events import lock_address, record_subscriber_event
from ai_news.features import register_feature
from ai_news.models import (
    ContactKind,
    ContactMessage,
    ReviewComment,
    ReviewCommentKind,
    Subscriber,
    SubscriberEvent,
    SubscriberEventType,
    SubscriberList,
    SubscriberStatus,
)
from ai_news.pipeline.review import _sender_is_reviewer, notify_if_reply_unapplied, record_reply
from integuide.privacy import mask_email
from server.routes import _RateLimiter

logger = logging.getLogger(__name__)

router = APIRouter()

# The opaque marker send_preview() embeds in the subject, e.g. "[ai-news#AbC123]".
_TOKEN_RE = re.compile(r"ai-news#([A-Za-z0-9_-]+)")

# The author-notes approval marker (pipeline/author_notes.py), deliberately a
# distinct prefix so neither regex can match the other channel's token — an
# approval reply must never be read as editorial instructions, nor vice versa.
_NOTES_TOKEN_RE = re.compile(r"ai-notes#([A-Za-z0-9_-]+)")

# The post-send editor's-note channel: a reply carrying this marker is feedback
# about the edition that already SHIPPED, bound for the weekly retro rather than
# for any edition. A distinct prefix from ai-news# on purpose — the two channels
# must never be confusable, since one is applied to a digest and one is not.
_RETRO_TOKEN_RE = re.compile(r"ai-retro#([A-Za-z0-9_-]+)")

# A refusal notice (SUB-10) is sent to REVIEW_EMAIL on the strength of the
# mail's From address, and From is spoofable: Mailgun signs every inbound mail,
# so anyone who knows the reviewer's address could make us send one notice per
# spoofed mail, with nothing folding them (the review of #939, 2026-11-11).
# At most this many notices go out per channel per hour; a refusal past that
# is still kept as a ContactMessage and logged, just not announced. In-memory
# and per-worker, like the route limiters (one web worker). The cost is that
# someone spoofing steadily can use up the hour's notices, so a refusal of the
# reviewer's own mail in that hour is not announced either: the notices
# already sent say that someone is mailing as them.
_REFUSAL_NOTICE_MAX_PER_HOUR = 3
_refusal_notice_limiter = _RateLimiter(max_hits=_REFUSAL_NOTICE_MAX_PER_HOUR, window_s=3600)
# Added to a refusal notice when the refused reply asks for a correction, or
# mentions one (2026-11-22): the refusal's own advice ("reply to the preview")
# is about review edits, and this says where a correction does land.
_CORRECTION_HINT = (
    " To correct an edition that has already gone out, reply to its preview, "
    "its editor's note or a \"NOT applied\" notice with \"Correction:\" as the "
    "first word."
)


def _refusal_notice_allowed(channel: str) -> bool:
    """Whether this channel may send another refusal notice this hour.

    A True answer counts as a notice sent, so ask once per notice.
    """
    if _refusal_notice_limiter.allow(channel):
        return True
    logger.warning(
        "Refused %s mail: notice to the reviewer withheld (%d already sent on "
        "this channel in the last hour); the mail is kept as a contact message",
        channel, _REFUSAL_NOTICE_MAX_PER_HOUR,
    )
    return False


# Quote-attribution tail ("... wrote:" / "... sent:") and opener ("On <date> ...").
# English-only on purpose, both ends: a localised attribution pairs a localised
# tail ("... a écrit :") with a localised opener, so it can never satisfy the
# tail check anyway — and short foreign openers (Il/El/Am/...) are common
# English word-starts, i.e. pure over-strip risk here.
_ATTRIB_TAIL_RE = re.compile(r"(?:wrote|sent):\s*$", re.IGNORECASE)
_ATTRIB_START_RE = re.compile(r"^On\b", re.IGNORECASE)


def _strip_quoted_history(text: str) -> str:
    """Conservatively strip quoted history from a plain-text reply body.

    Drops only (a) ``>``-quoted lines and (b) the "On <date> <someone> wrote:"
    attribution line — including Gmail's wrapped two-line form — when a quoted
    line actually FOLLOWS it. Everything else survives, including inline
    comments between quote blocks.

    Deliberately biased toward under-stripping: this body becomes trusted
    instructions to the revise LLM, where leftover quoted preview text is
    harmless (it's our own email) but a lost line is a silently-dropped
    editorial request. Mailgun's ``stripped-text`` (talon) makes the opposite
    trade — its attribution regex allows leading dashes and spans lines, so a
    reply bullet beginning "- On the check in, ..." fused with the real
    "wrote:" a few lines below and everything from that bullet on was deleted
    (2026-07-22: two of seven review requests never reached the editor).
    """
    lines = text.splitlines()
    quoted = [ln.lstrip().startswith(">") for ln in lines]
    drop = set(i for i, q in enumerate(quoted) if q)
    for i, line in enumerate(lines):
        if quoted[i] or not _ATTRIB_TAIL_RE.search(line):
            continue
        # Attribution only counts when the next non-blank line is quoted.
        j = next((j for j in range(i + 1, len(lines)) if lines[j].strip()), None)
        if j is None or not quoted[j]:
            continue
        # Gmail wraps a long attribution; collect up to 2 preceding lines
        # looking for the "On ..." opener (never across a blank/quoted line).
        block = [i]
        while (
            not _ATTRIB_START_RE.match(lines[block[-1]].strip())
            and block[-1] - 1 >= 0
            and len(block) < 3
            and lines[block[-1] - 1].strip()
            and not quoted[block[-1] - 1]
        ):
            block.append(block[-1] - 1)
        # Commit the drop only when the block plainly IS an attribution — it
        # starts with an "On ..."-style opener, or is a single line carrying
        # an address ("Integuide AI News <news@x.com> wrote:"). A content
        # line that merely ends "wrote:" above a quote — and anything walked
        # back past it — must survive; dropping it is the talon failure mode
        # this helper replaces.
        if _ATTRIB_START_RE.match(lines[block[-1]].strip()) or (
            len(block) == 1 and "@" in line
        ):
            drop.update(block)
    return "\n".join(ln for i, ln in enumerate(lines) if i not in drop).strip()


def _extract_review_token(subject: str | None) -> str | None:
    m = _TOKEN_RE.search(subject or "")
    return m.group(1) if m else None


def _verify_mailgun_signature(timestamp: str, token: str, signature: str) -> bool:
    """Verify Mailgun's webhook signature.

    With no signing key configured we accept (dev fallback — mirrors how
    MailgunClient logs instead of sending when unconfigured).
    """
    key = config.MAILGUN_WEBHOOK_SIGNING_KEY
    if not key:
        return True
    if not (timestamp and token and signature):
        return False
    expected = hmac.new(
        key.encode(), f"{timestamp}{token}".encode(), hashlib.sha256
    ).hexdigest()
    # Compare as bytes: hmac.compare_digest raises TypeError on a str with any
    # non-ASCII char, and `signature` is attacker-controlled (a raw form field) —
    # a non-ASCII value would 500 the public webhook instead of cleanly failing
    # verification. The expected hexdigest is ASCII, so any non-ASCII signature
    # just compares unequal.
    return hmac.compare_digest(expected.encode("utf-8"), signature.encode("utf-8"))


def _timestamp_fresh(timestamp: str) -> bool:
    """Reject a too-old Mailgun timestamp to blunt signature replay.

    Only meaningful alongside signature verification, so it's a no-op when no
    signing key is set or the max-age is 0. A bad/missing timestamp is stale.
    """
    if not config.MAILGUN_WEBHOOK_SIGNING_KEY or config.MAILGUN_WEBHOOK_MAX_AGE_SECONDS <= 0:
        return True
    try:
        age = time.time() - int(timestamp)
    except (TypeError, ValueError):
        return False
    # Allow a little future skew; reject anything older than the configured window.
    return -300 <= age <= config.MAILGUN_WEBHOOK_MAX_AGE_SECONDS


def _mail_header(form, name: str) -> str | None:
    """One header of the inbound mail, from Mailgun's ``message-headers`` field.

    Mailgun's parsed inbound POST carries the raw headers as a JSON
    ``message-headers`` field ([[name, value], ...]). Matched case-insensitively.
    Defensive parse — a malformed field reads as "no header" rather than a 500.
    """
    raw = form.get("message-headers")
    if not raw:
        return None
    try:
        headers = json.loads(raw)
        for pair in headers:
            if (
                isinstance(pair, (list, tuple)) and len(pair) == 2
                and str(pair[0]).lower() == name.lower()
            ):
                return str(pair[1])
    except (ValueError, TypeError):
        logger.warning("Inbound webhook: unparseable message-headers field")
    return None


def _spf_result(form) -> str | None:
    """Mailgun's SPF verdict for the inbound mail, lowercased, or None.

    ``X-Mailgun-Spf`` (Pass / Neutral / Fail / SoftFail) rides the
    ``message-headers`` JSON. Shared with the tips webhook (which imports it
    from here).
    """
    value = _mail_header(form, "X-Mailgun-Spf")
    return value.strip().lower() if value is not None else None


def _message_id(form) -> str | None:
    """The inbound mail's ``Message-Id``: the redelivery key (ISSUE-10).

    Read from ``message-headers`` first (the raw header), then the per-header
    form field Mailgun also posts. Clamped to the column (998, RFC 5322's line
    limit). None when absent, which stores NULL and skips the dedup, as before.
    """
    value = _mail_header(form, "Message-Id")
    if value is None:
        value = form.get("Message-Id") or form.get("message-id")
    value = str(value or "").strip()
    return value[:998] or None


async def _reply_already_recorded(session: AsyncSession, message_id: str | None) -> bool:
    if not message_id:
        return False
    return (
        await session.execute(
            select(ReviewComment.id).where(ReviewComment.message_id == message_id).limit(1)
        )
    ).first() is not None


async def _notify_if_unapplied_after_commit(comment_id) -> None:
    """BackgroundTask: the late-reply check, run after the webhook committed.

    Every route commits before its response (``get_session`` at
    ``scope="function"``), and a BackgroundTask runs after the response, so
    this reads the stored reply and its issue as they now stand. That closes
    the window ``finalize_issue``'s own post-send count can't see: a webhook
    that read the issue IN_REVIEW, then committed after finalize committed
    SENT and counted (2026-11-07 audit, ISSUE-5). It is also the only sender
    of the plain late notice, so a commit that fails (a 500, redelivered)
    never mails a notice for a reply that wasn't stored.
    """
    from ai_news.db import session_scope

    try:
        async with session_scope() as session:
            await notify_if_reply_unapplied(session, comment_id)
    except Exception:
        logger.exception("Post-commit late-reply check failed")


@router.post("/webhooks/inbound")
async def inbound_reply(
    request: Request,
    background: BackgroundTasks,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Receive a parsed inbound email (Mailgun route) and store it as a reply."""
    form = await request.form()

    timestamp = str(form.get("timestamp", ""))
    if not _verify_mailgun_signature(
        timestamp,
        str(form.get("token", "")),
        str(form.get("signature", "")),
    ):
        logger.warning("Inbound webhook: signature verification failed")
        return JSONResponse(status_code=403, content={"ok": False, "error": "bad signature"})
    if not _timestamp_fresh(timestamp):
        logger.warning("Inbound webhook: stale timestamp (possible replay), rejecting")
        return JSONResponse(status_code=403, content={"ok": False, "error": "stale timestamp"})

    subject = str(form.get("subject") or form.get("Subject") or "")
    sender = str(form.get("sender") or form.get("from") or form.get("From") or "") or None
    # Prefer OUR conservative quote-strip of the raw body over Mailgun's
    # ``stripped-text`` (talon), which over-strips — see _strip_quoted_history.
    # stripped-text survives only as the fallback when there's no plain body
    # (or ours strips to nothing, e.g. a forwarded-as-quote reply).
    body = _strip_quoted_history(str(form.get("body-plain") or ""))
    if not body:
        body = str(form.get("stripped-text") or form.get("body-html") or "")

    comment = None
    # (channel, why, how to retry): a reply FROM THE REVIEWER on one of our
    # token channels that was kept rather than acted on gets a notice
    # (SUB-10). Stranger mail gets none: the catch-all route already forwards
    # every inbound mail to the admin inbox (DEPLOY.md 6.5).
    refused: tuple[str, str, str] | None = None
    if config.MAILGUN_WEBHOOK_SIGNING_KEY:
        # A Mailgun redelivery (a timeout, or a 5xx after a commit that did
        # land) carries the same Message-Id: answer 200 and change nothing — no
        # second comment, no second late notice, and no re-anchored review
        # grace (finalize anchors it on the latest comment). Two copies in
        # flight at once both miss this check; the unique index then fails the
        # second's commit (a 500) and its redelivery lands here (ISSUE-10).
        message_id = _message_id(form)
        if await _reply_already_recorded(session, message_id):
            logger.info("Inbound reply already recorded (a Mailgun redelivery) — ignoring")
            return {"ok": True}
        notes_match = _NOTES_TOKEN_RE.search(subject)
        if notes_match:
            # A reply to an author-notes approval email — the one channel that
            # can trigger outbound mail to third parties, so it shares the
            # review reply's fail-closed gate (signing key required) and its
            # token-as-credential stance, with NO tokenless fallback — plus the
            # tips webhook's SPF downgrade: the reviewer-From second factor is
            # spoofable on its own, so a non-pass verdict on the sender domain
            # means the reply is kept as a contact note, never acted on.
            spf = _spf_result(form)
            if spf is not None and spf != "pass":
                logger.warning(
                    "Author-notes approval reply failed SPF (%r) — "
                    "storing as a contact message only", spf,
                )
                from ai_news.pipeline.author_notes import ack_refused_approval

                # Only for the maintainer's own address, as the review and tips
                # channels do: a stranger's mail carrying the marker gets
                # nothing. That address can be spoofed (this branch is what a
                # spoofed approval looks like), so the notices are capped per
                # hour: nobody can make us email the maintainer at will.
                if _sender_is_reviewer(sender) and _refusal_notice_allowed("author-notes"):
                    background.add_task(
                        ack_refused_approval, f"its SPF check was {spf!r}, not 'pass'"
                    )
            else:
                from ai_news.pipeline.author_notes import apply_approval_in_background

                # Answer Mailgun NOW and send in the background: a 200-note
                # batch sends for minutes, past the route timeout, and the
                # redelivered webhook used to race the still-running apply.
                # The runner keeps an unactionable reply as a contact message.
                background.add_task(
                    apply_approval_in_background,
                    token=notes_match.group(1), sender=sender, body=body,
                )
                return {"ok": True}
            # The SPF gate refused — fall through to the contact-note keep.
        elif (retro_match := _RETRO_TOKEN_RE.search(subject)) is not None:
            # The unguessable per-issue token is the credential, exactly as on
            # the token-bearing review path — and deliberately WITHOUT that
            # path's tokenless fallback, so a mangled subject degrades to a
            # contact message instead of filing feedback against whatever issue
            # happens to be in review.
            #
            # No SPF gate. It was here first, on the notes channel's reasoning
            # ("this text is read by an agent that opens PRs"), but the
            # asymmetry ran the wrong way: the review channel accepts a
            # token-bearing reply regardless of SPF and that reply rewrites
            # TODAY'S DIGEST, while this one changes nothing until a human
            # merges a PR. All a stricter gate bought was a maintainer behind a
            # forwarder (softfail) finding that preview replies work and retro
            # replies vanish — silently, since ContactMessage has no surface.
            # A non-pass verdict is logged instead, for /check-logs.
            spf = _spf_result(form)
            if spf is not None and spf != "pass":
                logger.warning(
                    "Retro reply from %r has a non-pass SPF verdict (%r) — "
                    "accepted on the token, as on the review channel", mask_email(sender), spf,
                )
            # (A reply here that begins "Correction:" is stored as a
            # correction request for this sent edition, not as retro feedback:
            # record_reply decides, for this channel and the preview's alike.)
            comment = await record_reply(
                session, token=retro_match.group(1), sender=sender, body=body,
                kind=ReviewCommentKind.RETRO, message_id=message_id,
            )
            if comment is not None:
                # After the commit: a reply here that mentions a correction
                # without being one is told nothing changed.
                background.add_task(_notify_if_unapplied_after_commit, comment.id)
            else:
                # Unmatched token — it will fall through to the ContactMessage
                # keep below, which nothing reads. The ack told the maintainer
                # this reply would reach the retro, so a silent swallow is the
                # same broken promise this branch exists to stop. WARN so
                # /check-logs surfaces it.
                logger.warning(
                    "Retro reply carried an unknown token — kept only as a "
                    "contact message; the maintainer was told it would reach "
                    "the weekly retro",
                )
                if _sender_is_reviewer(sender):
                    refused = (
                        "editor's-note",
                        "its [ai-retro#…] tag matches no edition we sent, so it "
                        "won't reach the weekly retro",
                        "Reply to the editor's note itself, keeping its "
                        "[ai-retro#…] tag in the subject.",
                    )
        else:
            review_token = _extract_review_token(subject)
            spf = _spf_result(form)
            spf_ok = spf is None or spf == "pass"
            # The tokenless fallback authenticates on the From match alone,
            # which is spoofable — the same SPF downgrade as the notes/tips
            # channels. A reply whose token MATCHES stays accepted regardless
            # (the unguessable token is the credential there); one whose token
            # matches nothing is tokenless for this purpose, so the gate rides
            # into record_reply instead of keying on the subject (ISSUE-11:
            # "ai-news#anything" plus a spoofed From used to skip it).
            comment = await record_reply(
                session, token=review_token, sender=sender, body=body,
                allow_fallback=spf_ok, message_id=message_id,
            )
            if comment is not None:
                # After the commit: is this reply one no finalize will apply?
                background.add_task(_notify_if_unapplied_after_commit, comment.id)
            if comment is None and not spf_ok:
                logger.warning(
                    "Review reply with no matching token failed SPF (%r) — "
                    "storing as a contact message only", spf,
                )
            if comment is None and _sender_is_reviewer(sender):
                refused = (
                    "review",
                    f"its subject had no [ai-news#…] tag matching an edition, and "
                    f"its SPF check was {spf!r}, so the From-address fallback was "
                    "refused" if not spf_ok
                    else "it matched no edition in review",
                    "Reply to the review preview itself, keeping the [ai-news#…] "
                    "tag in the subject.",
                )
    else:
        # Fail closed for *editorial* state: with no signing key, anyone who
        # finds the URL can POST a "reply" that becomes trusted, unfenced
        # instructions to the revise LLM. Unverified mail is still kept — as a
        # contact note, never a review comment. (The events webhook takes the
        # same stance for subscriber state.)
        logger.warning(
            "Inbound webhook: no MAILGUN_WEBHOOK_SIGNING_KEY — storing as a "
            "contact message only; set the key to enable review replies"
        )
    if comment is None:
        # No in-review issue matched — don't drop it; keep it as a contact note.
        # The address is clamped to its column (String(320)): an oversized
        # From header would otherwise 500 the webhook and make Mailgun retry.
        _, addr = parseaddr(sender or "")
        session.add(
            ContactMessage(
                email=(addr[:320] or None), body=(body or "")[:5000], kind=str(ContactKind.REPLY)
            )
        )
        logger.info("Inbound reply matched no in-review issue; stored as a contact message")
        if refused is not None:
            from ai_news.pipeline import corrections

            if corrections.is_correction_request(body) or corrections.mentions_correction(body):
                refused = (*refused[:2], refused[2] + _CORRECTION_HINT)
            background.add_task(_notify_refused_reply, *refused)

    # Always 200 on a valid request so Mailgun doesn't retry.
    return {"ok": True}


async def _notify_refused_reply(channel: str, why: str, retry: str) -> None:
    """BackgroundTask: tell the reviewer their reply (or tip) was kept, not acted on.

    The kept mail is a ContactMessage row, which nothing reads (the table is
    forensic); without this the reviewer only learns from a digest that
    ignored them (2026-11-07 audit, SUB-10). To ``REVIEW_EMAIL``, never the
    sender, and only for mail whose From is the reviewer's (or, for tips, an
    allowlisted address), so stranger mail and spam send nothing. That From
    can be spoofed, so each channel sends at most
    ``_REFUSAL_NOTICE_MAX_PER_HOUR`` of these an hour. Best-effort.
    """
    if not config.REVIEW_EMAIL or not _refusal_notice_allowed(channel):
        return
    from integuide.email import MailgunClient

    from ai_news.monitoring import send_checked

    await send_checked(
        MailgunClient(),
        to=config.REVIEW_EMAIL,
        subject=f"[AI News] Your {channel} mail was NOT acted on",
        text=(
            f"Mail from your address on the {channel} channel was kept as a "
            f"contact message, not acted on: {why}.\n\n"
            f"If it was yours: {retry} If it wasn't, someone sent mail as you.\n\n"
            f"At most {_REFUSAL_NOTICE_MAX_PER_HOUR} of these notices are sent per "
            "channel per hour. Refused mail past that is still kept, but not "
            "announced."
        ),
        what=f"refused {channel} mail notice",
        reply_to=config.REVIEW_EMAIL,
    )


# --- Mailgun deliverability events (bounces / complaints) --------------------
#
# Distinct from the inbound-reply route above: these are Mailgun's *outbound*
# event webhooks (Dashboard → Webhooks). We keep the list clean by auto-
# suppressing an address that hard-bounces or files a spam complaint, and record
# it in the SubscriberEvent log. `delivered` is logged but not stored per-
# recipient (that's a row-per-email firehose; the plain-text digest has no open/
# click pixel by design). See OBSERVABILITY.md › Pillar D.


# How far back a bounce or complaint can be about an author note. Bounces land
# within minutes; a complaint can wait until the recipient reads the mail.
_NOTE_EVENT_WINDOW = timedelta(days=7)


def _event_sending_domain(data: dict) -> str | None:
    """The domain that sent the message an event is about, or None.

    The Message-Id's domain first (Mailgun mints the id on the sending
    domain, whatever From says), else the envelope sender's, else the legacy
    form webhook's ``domain`` field. Defensive: these are payload fields,
    absent on some event shapes.
    """
    envelope = data.get("envelope")
    message = data.get("message")
    headers = message.get("headers") if isinstance(message, dict) else None
    for value in (
        headers.get("message-id") if isinstance(headers, dict) else None,
        envelope.get("sender") if isinstance(envelope, dict) else None,
    ):
        if isinstance(value, str) and "@" in value:
            domain = value.rsplit("@", 1)[1].strip(" <>").lower()
            if domain:
                return domain
    domain = data.get("domain")
    if isinstance(domain, str) and domain.strip():
        return domain.strip().lower()
    return None


# From addresses of mail that goes to neither a reader nor an author, added by
# the module that sends it, each with what to do once such a mail is lost for
# good, given its recipient and the SMTP code. A bounce or a complaint about it
# changes nothing else here: it would otherwise be recorded, and counted in the
# churn numbers, as a reader's.
# The From alone doesn't prove that we sent it: a stranger's mail to our
# inbound domain is forwarded on with the From they wrote, and may bounce there.
# So the module checks the recipient too.
OTHER_SENDERS: dict[str, Callable[[str, str], Awaitable[None]]] = {}


def _event_from(data: dict) -> str:
    """The bare From address of the message an event is about, or ""."""
    message = data.get("message")
    headers = message.get("headers") if isinstance(message, dict) else None
    value = headers.get("from") if isinstance(headers, dict) else None
    return parseaddr(value)[1].lower() if isinstance(value, str) else ""


def _event_time(data: dict) -> datetime | None:
    try:
        return datetime.fromtimestamp(float(data.get("timestamp")), timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


# An RFC 3463 enhanced status code (class.subject.detail, e.g. 5.1.1) inside a
# server's reply text. The guards keep an IP address from reading as one.
_ENHANCED_STATUS_RE = re.compile(r"(?<![\d.])[245]\.\d{1,3}\.\d{1,3}(?!\.?\d)")


def _smtp_status(data: dict) -> dict:
    """The codes that say WHY a delivery failed, from the event's
    ``delivery-status``: ``{"code": 550, "enhanced": "5.1.1"}``, either key
    absent when the event doesn't carry it.

    A permanent failure unsubscribes the reader, and until 2026-11-11 nothing
    kept the reason: a dead mailbox (5.1.1), a full one (5.2.2) and a
    spam-policy rejection (5.7.1) were all "permanent: bounce" in the churn
    report. Only the two codes are returned, each validated to its shape (a
    three-digit number; a class.subject.detail triple). The server's sentence
    is read for the triple and then dropped: it usually names the address
    ("550 5.1.1 <jane@contoso.example.net>: user unknown"), the payload is outside-
    world JSON, and the churn report is posted to a GitHub issue.
    """
    status = data.get("delivery-status")
    if not isinstance(status, dict):
        return {}
    out: dict = {}
    code = status.get("code")
    if isinstance(code, str) and re.fullmatch(r"[0-9]{3}", code.strip()):
        code = int(code.strip())
    if isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 999:
        out["code"] = code
    enhanced = status.get("enhanced-code")
    if isinstance(enhanced, str) and _ENHANCED_STATUS_RE.fullmatch(enhanced.strip()):
        out["enhanced"] = enhanced.strip()
    else:
        for key in ("message", "description"):
            text = status.get(key)
            found = _ENHANCED_STATUS_RE.search(text) if isinstance(text, str) else None
            if found:
                out["enhanced"] = found.group(0)
                break
    return out


# What a Mailgun label looks like: "bounce", "generic", "suppress-bounce",
# "espblock", "permanent". No "@", "." or "<", so an address can't ride in one.
_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,59}")


def _label(value: str) -> str:
    """``value`` when it is a short label, else ``""``.

    An event's ``reason`` and ``severity`` are Mailgun's own labels, and they
    go where an address must not: the application log (kept a year), the
    subscriber event (read by the churn report, which is posted to a GitHub
    issue) and an author note's ``delivery_note``. Nothing held them to that
    shape, so a payload carrying a server's sentence there ("550 5.1.1
    <jane@contoso.example.net>: user unknown") would have been logged and stored whole
    (PR #957 review, 2026-11-13). A value that isn't a label is dropped, not
    trimmed: the SMTP codes (``_smtp_status``) still say why.
    """
    value = (value or "").strip()
    return value if _LABEL_RE.fullmatch(value) else ""


# Mailgun's own delivery-status code for a message it stopped retrying.
_MAILGUN_EXPIRED_CODE = 602


def _is_expired_delivery(reason: str, smtp_status: dict | None) -> bool:
    """True for the failure Mailgun reports when its retry window (about 8
    hours) ran out on ONE message: ``reason`` "old", delivery-status code 602
    ("Too old").

    It arrives as ``failed`` + ``severity=permanent`` like a hard bounce, but
    permanent there describes the message, not the address: the receiving
    server kept deferring (throttling, greylisting, an outage) or never
    answered, and none ever refused the mailbox. On 2026-11-13 this failure
    unsubscribed several established readers in one morning (churn report
    #949), in a week when the sending domain had a run of temporary failures
    after none the week before.
    """
    return (
        reason.strip().lower() == "old"
        or (smtp_status or {}).get("code") == _MAILGUN_EXPIRED_CODE
    )


async def _expired_delivery_days(
    session: AsyncSession, subs: list, now: datetime
) -> int:
    """How many distinct UTC days, today included, a delivery to this address
    has expired on inside ``DELIVERY_EXPIRED_WINDOW_DAYS``.

    The window is that many UTC calendar days ending today, so it opens at
    midnight: a rolling ``now - N days`` reaches back into an (N+1)th date,
    and "5 days in 7" would have been 5 in up to 8. Read newest first from the
    address's own event rows, and only as far back as its last event of any
    other kind: a signup, a return or a reconfirming click since then is
    someone standing behind the address, so the count starts again. Days, not events, because an address on both lists gets two
    messages a day.
    """
    days = {now.date()}
    ids = [s.id for s in subs]
    if not ids:
        return len(days)
    cutoff = datetime.combine(
        now.date() - timedelta(days=config.DELIVERY_EXPIRED_WINDOW_DAYS - 1),
        datetime.min.time(), tzinfo=timezone.utc,
    )
    rows = (
        await session.execute(
            select(SubscriberEvent.event, SubscriberEvent.created_at)
            .where(
                SubscriberEvent.subscriber_id.in_(ids),
                SubscriberEvent.created_at >= cutoff,
            )
            .order_by(SubscriberEvent.created_at.desc())
        )
    ).all()
    for event, created in rows:
        if event != SubscriberEventType.DELIVERY_EXPIRED:
            break
        if created is None:
            continue
        if created.tzinfo is None:  # SQLite hands back naive UTC
            created = created.replace(tzinfo=timezone.utc)
        days.add(created.date())
    return len(days)


async def _stamp_author_note_delivery(
    session: AsyncSession, recipient: str, event: str, reason: str,
    *, sending_domain: str | None = None, event_at: datetime | None = None,
) -> None:
    """Record a bounce/complaint against a sent author thank-you note.

    Only the note the event can be about: the latest one sent to the address
    inside ``_NOTE_EVENT_WINDOW`` of the event, and none at all when the event
    names a sending domain that isn't the notes domain (a digest or raw-feed
    bounce for an author who also subscribes). It used to stamp every SENT
    note ever sent to the address, on any event (2026-11-07 audit, SUB-13).
    With the notes on the main domain (no ``AUTHOR_NOTES_MAILGUN_DOMAIN``) the
    domain can't tell them apart, and the window alone applies.

    Author-note recipients aren't subscribers, so without this the only trace
    of a dead discovered address would be an unmatched subscriber event. The
    stamp is the feedback loop on the discovery step ("did it find real, live
    addresses?"); with the notes on their own Mailgun domain, that domain's
    webhooks must point at this same endpoint (DEPLOY.md). Best-effort — a
    stamp failure must never break subscriber suppression, which is why the
    DB work runs in a SAVEPOINT: on Postgres a failed statement (e.g. the
    table not migrated yet) poisons the whole transaction, and a bare
    try/except would leave every later suppression statement raising
    InFailedSqlTransaction — the begin_nested() is what actually contains it.
    The caller also runs this AFTER the suppression work, so even a botched
    savepoint can't sit in front of it.
    """
    notes_domain = (config.AUTHOR_NOTES_MAILGUN_DOMAIN or "").strip().lower()
    if notes_domain and sending_domain and sending_domain != notes_domain:
        return
    at = event_at or datetime.now(timezone.utc)
    notes: list = []
    try:
        from ai_news.models import AuthorNote, AuthorNoteStatus

        async with session.begin_nested():
            notes = (
                await session.execute(
                    select(AuthorNote).where(
                        # Stored lowercased at creation; match plain-lowercase,
                        # not normalize_email — gmail de-aliasing could
                        # cross-match a different literal address.
                        AuthorNote.recipient_email == recipient.strip().lower(),
                        AuthorNote.status == AuthorNoteStatus.SENT,
                        AuthorNote.sent_at >= at - _NOTE_EVENT_WINDOW,
                    )
                    .order_by(AuthorNote.sent_at.desc())
                    .limit(1)
                )
            ).scalars().all()
            for note in notes:
                note.delivery_note = f"{event}: {reason[:250]}" if reason else event
        if notes:
            logger.warning(
                "Author note recipient %s %s — stamped %d note(s)",
                mask_email(recipient), event, len(notes),
            )
    except Exception:
        logger.exception("Could not stamp author-note delivery event")


async def _apply_delivery_event(
    session: AsyncSession,
    *,
    event: str,
    recipient: str,
    severity: str = "",
    reason: str = "",
    sending_domain: str | None = None,
    event_at: datetime | None = None,
    smtp_status: dict | None = None,
) -> None:
    if not recipient:
        return
    from integuide.email import normalize_email

    normalized = normalize_email(recipient)
    # Labels only from here on (see _label): both are logged and stored.
    reason = _label(reason)
    severity = _label(severity)

    if event == "delivered":
        logger.info("Mailgun delivered: %s", mask_email(normalized))  # not stored per-recipient
        return

    # "bounced" is the legacy form-webhook name for a hard bounce; the modern JSON
    # webhook reports it as failed + severity=permanent.
    note_stamp = ""  # bounce/complaint events also stamp any sent author notes
    expired = False
    if (event == "failed" and severity == "permanent") or event == "bounced":
        kind = SubscriberEventType.BOUNCED
        note_stamp = "bounced"
        # Mailgun's permanent severity also covers a message whose retries
        # ran out; that one is not a hard bounce (_is_expired_delivery), and
        # an author note it happened to is stamped "expired", not "bounced":
        # the stamp is how the discovery step learns which addresses are dead.
        expired = _is_expired_delivery(reason, smtp_status)
        if expired:
            note_stamp = "expired"
    elif event == "complained":
        kind = SubscriberEventType.COMPLAINED
        note_stamp = "complained"
    elif event == "unsubscribed":  # Mailgun-side (e.g. List-Unsubscribe header)
        kind = SubscriberEventType.UNSUBSCRIBED
    elif event == "failed":  # temporary / soft bounce — transient, don't suppress
        logger.info(
            "Mailgun soft-bounce for %s (%s) — not suppressing",
            mask_email(normalized), reason or "no label",
        )
        return
    else:
        logger.info("Mailgun event %r for %s — ignored", _label(event) or "?", mask_email(normalized))
        return

    # Address-wide, across every list membership: a hard bounce or a spam
    # complaint is a property of the ADDRESS (deliverability / consent), so an
    # email on both the digest and the raw-feed list is suppressed from both —
    # anything less keeps burning sender reputation on the other list. The
    # rare Mailgun-side "unsubscribed" event gets the same treatment (it
    # carries no list context; Mailgun's own unsubscribe tracking is OFF, so
    # per-list unsubscribes flow through our token'd endpoint instead).
    # Locked like /subscribe and the two token POSTs (2026-11-07 audit, SUB-2):
    # two concurrent events for one address (a bounce and a complaint, or one
    # event delivered twice) each read the rows active and each recorded the
    # departure; a bounce beside a signup on the other list missed the new
    # row. The address lock serialises those; FOR UPDATE waits out a
    # concurrent /confirm or /unsubscribe POST on one of the rows.
    await lock_address(session, normalized)
    subs = (
        await session.execute(
            select(Subscriber)
            .where(Subscriber.email_normalized == normalized)
            .with_for_update()
        )
    ).scalars().all()
    active = [s for s in subs if s.status != SubscriberStatus.UNSUBSCRIBED]

    # All memberships already suppressed → stop, so a redundant signal (e.g. the
    # one-click unsubscribe link AND Mailgun's List-Unsubscribe webhook for the
    # same person) doesn't double-count churn in the event log. Unmatched
    # (no rows at all) still records — a deliverability signal worth keeping.
    if subs and not active:
        logger.info("Mailgun %s for already-suppressed %s — skipping", event, mask_email(normalized))
        if note_stamp:  # the note stamp is address-keyed, not subscriber-keyed
            await _stamp_author_note_delivery(
                session, recipient, note_stamp, reason,
                sending_domain=sending_domain, event_at=event_at,
            )
        return

    now = datetime.now(timezone.utc)
    meta: dict = {"email": normalized}
    if reason:
        meta["reason"] = reason[:300]
    if severity:
        meta["severity"] = severity
    # The SMTP code + enhanced status (_smtp_status): why it failed, for the
    # churn report.
    meta.update(smtp_status or {})
    if active:
        meta["lists"] = sorted(s.list_key for s in active)
    # One event per address (not per membership) keeps churn counts honest;
    # attach it to the digest-list row when there is one (the primary product).
    anchor = next(
        (s for s in active if s.list_key == SubscriberList.DIGEST),
        active[0] if active else None,
    )

    if expired:
        # Retries ran out on one message; nothing refused the address. Keep
        # the reader and record that it happened. Only a run of them, on
        # DELIVERY_EXPIRED_SUPPRESS_DAYS distinct days inside the window,
        # says the address is unreachable; that one falls through to the
        # bounce path below, carrying the day count.
        expired_days = await _expired_delivery_days(session, subs, now)
        if not active or expired_days < config.DELIVERY_EXPIRED_SUPPRESS_DAYS:
            if anchor is not None:
                # The row names the subscriber; the address is kept only for
                # an event with no row (an author note, a test send).
                meta.pop("email", None)
            await record_subscriber_event(
                session, subscriber=anchor,
                event=SubscriberEventType.DELIVERY_EXPIRED,
                source="mailgun", meta=meta,
            )
            logger.info(
                "Mailgun gave up retrying a message to %s (expired on %d day(s) "
                "of the last %d) — not suppressing",
                mask_email(normalized), expired_days,
                config.DELIVERY_EXPIRED_WINDOW_DAYS,
            )
            # The note itself did not arrive: stamped "expired: old".
            await _stamp_author_note_delivery(
                session, recipient, note_stamp, reason,
                sending_domain=sending_domain, event_at=event_at,
            )
            return
        meta["expired_days"] = expired_days

    for s in active:
        s.status = SubscriberStatus.UNSUBSCRIBED
        s.unsubscribed_at = now

    await record_subscriber_event(
        session, subscriber=anchor, event=kind, source="mailgun", meta=meta
    )
    logger.info(
        "Mailgun %s for %s (matched=%d, suppressed=%d)",
        event, mask_email(normalized), len(subs), len(active),
    )
    # AFTER the suppression work on purpose: the subscriber list's hygiene is
    # the critical path; the author-note stamp is telemetry (and SAVEPOINT-
    # isolated besides — see _stamp_author_note_delivery).
    if note_stamp:
        await _stamp_author_note_delivery(
            session, recipient, note_stamp, reason,
            sending_domain=sending_domain, event_at=event_at,
        )


@router.post("/webhooks/mailgun/events")
async def mailgun_events(
    request: Request, background: BackgroundTasks,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Mailgun outbound-event webhook: suppress hard bounces + spam complaints.

    A message Mailgun stopped retrying ("old", code 602) is recorded and the
    reader kept, until it has happened on enough days to mean the address is
    unreachable (``_is_expired_delivery``)."""
    # This route MUTATES subscriber state (auto-suppress), so — like the
    # inbound-reply route's editorial gate — it does NOT fail open: with no
    # signing key we can't trust the sender, so acknowledge (200, no Mailgun
    # retry) but don't act. Production must set MAILGUN_WEBHOOK_SIGNING_KEY —
    # see DEPLOY.md Part 6.5.
    if not config.MAILGUN_WEBHOOK_SIGNING_KEY:
        logger.warning("Mailgun events webhook: no signing key configured — not processing")
        return {"ok": True}
    try:
        payload = await request.json()
    except Exception:
        # Legacy form-encoded webhook fallback.
        form = await request.form()
        payload = {
            "signature": {
                "timestamp": form.get("timestamp"),
                "token": form.get("token"),
                "signature": form.get("signature"),
            },
            "event-data": {
                "event": form.get("event"),
                "recipient": form.get("recipient"),
                "severity": form.get("severity"),
                "reason": form.get("reason"),
                "domain": form.get("domain"),
                "timestamp": form.get("timestamp"),
                "delivery-status": {
                    "code": form.get("code"),
                    "message": form.get("error"),
                },
            },
        }

    # The URL is guessable and the body is client-supplied: a JSON body that
    # isn't an object (``[]``, ``"x"``) — or whose sub-objects aren't — must
    # fail signature verification (403), not raise AttributeError (500).
    if not isinstance(payload, dict):
        payload = {}
    sig = payload.get("signature")
    if not isinstance(sig, dict):
        sig = {}
    timestamp = str(sig.get("timestamp") or "")
    if not _verify_mailgun_signature(
        timestamp, str(sig.get("token") or ""), str(sig.get("signature") or "")
    ):
        logger.warning("Mailgun events webhook: signature verification failed")
        return JSONResponse(status_code=403, content={"ok": False, "error": "bad signature"})
    if not _timestamp_fresh(timestamp):
        logger.warning("Mailgun events webhook: stale timestamp, rejecting")
        return JSONResponse(status_code=403, content={"ok": False, "error": "stale timestamp"})

    data = payload.get("event-data")
    if not isinstance(data, dict):
        data = {}
    event = str(data.get("event") or "").lower()
    if (sender := _event_from(data)) in OTHER_SENDERS:
        severity = _label(str(data.get("severity") or "").lower())
        code = str(_smtp_status(data).get("code", "none"))
        lost = event == "failed" and severity == "permanent"
        logger.log(
            logging.WARNING if lost or event == "complained" else logging.INFO,
            "Mailgun %s %s for mail from %s (code %s): no reader's record changes",
            severity or "event", _label(event) or "?", mask_email(sender), code,
        )
        if lost:
            background.add_task(OTHER_SENDERS[sender], str(data.get("recipient") or "").strip().lower(), code)
        return {"ok": True}
    await _apply_delivery_event(
        session,
        event=event,
        # normalize_email (in _apply_delivery_event) lowercases + de-aliases.
        recipient=str(data.get("recipient") or "").strip(),
        severity=str(data.get("severity") or "").lower(),
        reason=str(data.get("reason") or ""),
        sending_domain=_event_sending_domain(data),
        event_at=_event_time(data),
        smtp_status=_smtp_status(data),
    )
    # Always 200 on a valid request so Mailgun doesn't retry.
    return {"ok": True}


register_feature("review", router)
