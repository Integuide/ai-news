"""Core MVP web routes, registered as the ``core`` feature.

Endpoints: the landing page, /subscribe, /unsubscribe (GET renders a confirm
page; POST mutates — the confirm form and RFC 8058 one-click), /confirm (the
confirm-to-return link for previously-unsubscribed addresses; same GET-page /
POST-mutate split), and /contact (+ /api/contact-challenge, which mints the
contact form's anti-spam token — see ai_news/antispam.py).
The public archive lives in its own feature (``server/archive_routes.py``).
Email validation + normalisation reuse ``integuide.email``; storage uses the
ai_news models.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import secrets
import time
from collections import deque
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlencode, urlparse

from fastapi import APIRouter, Depends, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
)
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import antispam, config, reconfirm, signup_risk
from ai_news.db import get_session, get_session_factory
from ai_news.events import lock_address, record_subscriber_event
from ai_news.features import register_feature
from ai_news.models import (
    ContactKind,
    ContactMessage,
    Issue,
    IssueStatus,
    Subscriber,
    SubscriberEventType,
    SubscriberList,
    SubscriberStatus,
)
from server import STATIC_CACHE_CONTROL, STATIC_DIR
from server.schemas import (
    ContactChallengeResponse,
    ContactRequest,
    ContactResponse,
    SubscribeRequest,
    SubscribeResponse,
)
from server.templates import _esc, page_shell
from integuide.privacy import mask_email, mask_ip

logger = logging.getLogger(__name__)

router = APIRouter()


# --- Tiny in-memory rate limiter (sliding window) ---------------------------


class _RateLimiter:
    def __init__(self, max_hits: int, window_s: int):
        self.max_hits = max_hits
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = {}

    def full(self, key: str) -> bool:
        """Whether ``allow`` would refuse ``key`` now. Counts nothing."""
        dq = self._hits.get(key, ())
        while dq and time.monotonic() - dq[0] > self.window_s:
            dq.popleft()
        return len(dq) >= self.max_hits

    def allow(self, key: str) -> bool:
        if self.full(key):
            return False
        self._hits.setdefault(key, deque()).append(time.monotonic())
        # bound memory
        if len(self._hits) > 5000:
            self._hits.pop(next(iter(self._hits)))
        return True


# NOTE: in-memory + per-worker — the effective limit at N uvicorn workers is
# N x max_hits. Fine for the MVP; swap for a shared store if we scale out.
_subscribe_limiter = _RateLimiter(max_hits=10, window_s=3600)
_contact_limiter = _RateLimiter(max_hits=8, window_s=3600)


def _trusted_proxy(peer: str | None) -> bool:
    """Whether the direct peer is a reverse proxy whose X-Real-IP we honour.

    Loopback (nginx on the same box) or anything in ``config.FORWARDED_ALLOW_IPS``
    (IPs / CIDR networks / a literal ``*`` — uvicorn's own contract, same list).
    """
    if not peer:
        return False
    allow = config.FORWARDED_ALLOW_IPS
    # uvicorn trusts everyone only when the list is EXACTLY "*" — a mixed
    # "127.0.0.1,*" is not trust-all there, so it must not be here either, or
    # the two disagree and X-Real-IP is honoured from peers uvicorn didn't
    # rewrite `request.client` for (2026-09-02 review).
    if list(allow) == ["*"]:
        return True
    try:
        addr = ipaddress.ip_address(peer)
    except ValueError:
        # Not an IP: only an EXACT listed entry matches. That is how the test
        # suite trusts Starlette's socket-less TestClient (peer "testclient",
        # listed by conftest) without a test-transport branch in prod code.
        return peer in allow
    # An IPv4-mapped IPv6 peer (::ffff:127.0.0.1 — what nginx-on-loopback
    # looks like the moment API_HOST is a v6 bind) is NOT is_loopback, and a
    # v4 entry in `allow` can never contain a v6 address either: both tests
    # would quietly say "untrusted", every request would collapse onto the
    # proxy's own rate-limit key, and X-Real-IP would be ignored. Compare on
    # the mapped v4 address instead (2026-09-03 review).
    addr = addr.ipv4_mapped or addr if isinstance(addr, ipaddress.IPv6Address) else addr
    if addr.is_loopback:
        return True
    for entry in allow:
        try:
            if addr in ipaddress.ip_network(entry, strict=False):
                return True
        except ValueError:  # a non-address entry can't match an IP peer
            continue
    return False


def _client_ip(request: Request) -> str:
    """The reader's address for the rate limiters + signup risk gate.

    Honour nginx's X-Real-IP ($remote_addr — the genuine peer, which nginx
    *overwrites* so a client can't spoof it) ONLY when the direct peer is a
    trusted proxy (``_trusted_proxy``). Behind nginx that header is in fact
    redundant: uvicorn's ProxyHeadersMiddleware already rewrites
    ``request.client`` from X-Forwarded-For when the peer is trusted (walking
    from the right, so nginx's appended ``$proxy_add_x_forwarded_for`` hop wins),
    so a proxied request carries the real client in ``request.client.host``
    before we see it. The header only reaches us UNREWRITTEN when someone
    connects to uvicorn directly (API_HOST defaults to 0.0.0.0), and that is
    exactly the spoof path this closes: an untrusted peer's X-Real-IP is
    ignored and the peer itself is the address.

    Never trust X-Forwarded-For's first hop either: nginx APPENDS the real IP
    to whatever the client sent, so the first element is attacker-controlled and
    rotating it would defeat the rate limiter entirely.
    """
    peer = request.client.host if request.client else ""
    if _trusted_proxy(peer):
        real_ip = request.headers.get("x-real-ip")
        if real_ip:
            return real_ip.strip()
    return peer or "unknown"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _attribution(body: "SubscribeRequest", request: Request) -> tuple[str, dict]:
    """Derive (signup_source, event_meta) for a signup.

    Prefers explicit UTM fields on the request body (the landing page can forward
    them), falling back to parsing the ``Referer`` header's query string. The
    ``signup_source`` is the utm_source (or ``"web"``); the full attribution goes
    into the event ``meta``. No IPs — referrer + UTM only (GDPR/PECR posture).
    """
    utm = {
        k: v
        for k in ("utm_source", "utm_medium", "utm_campaign")
        if (v := getattr(body, k, None))
    }
    referrer = body.referrer or request.headers.get("referer")
    if referrer and "utm_source" not in utm:
        params = parse_qs(urlparse(referrer).query)
        for k in ("utm_source", "utm_medium", "utm_campaign"):
            vals = params.get(k)
            if vals and vals[0]:
                utm.setdefault(k, vals[0][:120])

    meta: dict = {}
    if utm:
        meta["utm"] = utm
    if referrer:
        meta["referrer"] = referrer[:500]
    source = (utm.get("utm_source") or "web")[:64]
    return source, meta


# --- Pages ------------------------------------------------------------------


# GET *and* HEAD on the probe targets: a HEAD-probing uptime monitor gets a
# permanent 405 from a healthy service otherwise (the by-your-hand and QA Bot
# access logs showed exactly that, 2026-09-11 log check; this is the public
# production site with the documented /health story in OBSERVABILITY.md).
# FileResponse and JSONResponse already answer HEAD with headers only. The home
# page itself ("/") lives in archive_routes, since it renders the latest edition.
@router.api_route("/robots.txt", methods=["GET", "HEAD"], include_in_schema=False)
async def robots():
    # Crawlers request this unconditionally (top 404 in the prod access log).
    # The archive should be indexed; the token-carrying pages and the ops
    # panel should not.
    return FileResponse(f"{STATIC_DIR}/robots.txt", media_type="text/plain")


@router.api_route("/favicon.ico", methods=["GET", "HEAD"], include_in_schema=False)
async def favicon():
    # Bots ask for /favicon.ico regardless of the <link rel="icon"> tag, and
    # the ones that read only this path can't all decode an SVG: a real ICO.
    return FileResponse(f"{STATIC_DIR}/favicon.ico", media_type="image/x-icon",
                        headers={"Cache-Control": STATIC_CACHE_CONTROL})


@router.api_route("/apple-touch-icon.png", methods=["GET", "HEAD"], include_in_schema=False)
@router.api_route("/apple-touch-icon-precomposed.png", methods=["GET", "HEAD"],
                  include_in_schema=False)
async def apple_touch_icon():
    # iOS and many link unfurlers fetch these root paths without reading the page.
    return FileResponse(f"{STATIC_DIR}/apple-touch-icon.png", media_type="image/png",
                        headers={"Cache-Control": STATIC_CACHE_CONTROL})


def _deployed_version() -> str | None:
    """The commit hash mono-deploy's AI News build published, or None (dev/tests: no file)."""
    try:
        with open(config.VERSION_FILE, encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


# Two decorators, not ``api_route(methods=[GET, HEAD])``: one route with two
# methods gives both the same operation id, and FastAPI warns every time it
# builds /openapi.json. HEAD is the uptime monitor's; the schema lists GET.
@router.head("/health", include_in_schema=False)
@router.get("/health")
async def health():
    """Liveness + DB connectivity + digest staleness.

    A real ``SELECT 1`` so DB trouble shows up (HTTP 503 → external uptime
    monitors go red). ``last_issue`` reports hours since the most recent send;
    ``stale`` is informational only (it never fails the check — staging runs with
    its timer disabled and legitimately never sends). The dead-man's-switch
    heartbeat (see ai_news.monitoring) is the push-alert for a missed run.
    """
    checks = {"database": "ok"}
    last_issue = None
    db_ok = True
    try:
        factory = get_session_factory()
        async with factory() as session:
            await session.execute(text("SELECT 1"))
            issue = (
                await session.execute(
                    select(Issue)
                    # sent_at must be non-NULL: Postgres sorts NULLs FIRST on
                    # DESC, so a stray SENT row without a timestamp would shadow
                    # the genuinely newest send and blank the staleness report.
                    .where(Issue.status == IssueStatus.SENT, Issue.sent_at.isnot(None))
                    .order_by(Issue.sent_at.desc())
                    .limit(1)
                )
            ).scalars().first()
            if issue is not None and issue.sent_at is not None:
                sent = issue.sent_at
                if sent.tzinfo is None:  # SQLite may hand back a naive datetime
                    sent = sent.replace(tzinfo=timezone.utc)
                age_hours = (_utcnow() - sent).total_seconds() / 3600.0
                last_issue = {
                    "run_date": issue.run_date.isoformat(),
                    "sent_at": sent.isoformat(),
                    "age_hours": round(age_hours, 1),
                    "stale": age_hours > config.HEALTH_MAX_ISSUE_AGE_HOURS,
                }
    except Exception as exc:  # DB unreachable — surface it as 503
        db_ok = False
        checks["database"] = "down"
        logger.warning("Health check: database unreachable: %s", exc)

    body: dict = {
        "status": "ok" if db_ok else "error",
        "service": "ai_news",
        "checks": checks,
    }
    version = _deployed_version()
    if version:
        body["version"] = version
    if last_issue is not None:
        body["last_issue"] = last_issue
    if not db_ok:
        return JSONResponse(status_code=503, content=body)
    return body


# --- Subscribe --------------------------------------------------------------


def _suggested_email(suggestion: str | None) -> str | None:
    """Parse the bare address out of integuide's full 'Did you mean x@y?' phrase."""
    if not suggestion:
        return None
    m = re.match(r"Did you mean (\S+@\S+)\?$", suggestion)
    return m.group(1) if m else None


@router.post("/subscribe", response_model=SubscribeResponse)
async def subscribe(
    body: SubscribeRequest,
    request: Request,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    from integuide.email import normalize_email, validate_email_address

    if not _subscribe_limiter.allow(_client_ip(request)):
        return JSONResponse(
            status_code=429,
            content={"ok": False, "message": "Too many attempts — please try again later."},
        )

    # Anti-spam (ai_news/antispam.py): the same honeypot + signed-token traps
    # as the contact form. /subscribe was being list-bombed with *harvested
    # real addresses* (single opt-in → digests to people who never signed up,
    # bounces + spam complaints). The fill-time trap is deliberately skipped —
    # browser autofill lets a real reader submit within seconds, and silently
    # dropping a human is the one unacceptable failure mode. A tripped signup
    # gets the normal success response (no feedback for bots to adapt against)
    # and creates nothing.
    verdict = antispam.evaluate(
        body.contact_ref, body.form_ts, None, check_fill_time=False
    )
    if verdict.drop:
        signup_risk.note_trap(_client_ip(request))
        logger.info(
            "Subscribe spam dropped (%s, list=%s) from %s",
            verdict.trap_label, body.list, mask_ip(_client_ip(request)),
        )
        return SubscribeResponse(
            ok=True,
            message=(
                "You're subscribed to the raw feed! Expect a long, unfiltered "
                "email every morning."
                if body.list == "raw"
                else "You're subscribed! Watch for the next daily digest."
            ),
        )

    email = (body.email or "").strip().lower()
    result = validate_email_address(email)
    if result.error:
        return SubscribeResponse(ok=False, message=result.error, suggestion=result.suggestion)

    if result.suggestion and not body.confirmed:
        # A detected typo (gmial.com → gmail.com) is a signup the server KNOWS
        # is probably wrong. Subscribing it anyway loses the reader silently
        # (they never get a digest; the first send hard-bounces and the events
        # webhook suppresses them — sender reputation pays too). Make it a
        # confirm step: no subscriber yet; the client shows the suggestion and
        # resubmits with confirmed=true (corrected or as-typed).
        return SubscribeResponse(
            ok=False,
            message=result.suggestion,
            suggestion=result.suggestion,
            suggested_email=_suggested_email(result.suggestion),
        )

    normalized = normalize_email(email)
    source, attribution = _attribution(body, request)
    # Membership is per (address, list): a digest subscriber signing up for the
    # raw feed gets a second row (own unsubscribe token), never a collision.
    list_key = SubscriberList(body.list)
    attribution["list"] = str(list_key)
    is_raw = list_key == SubscriberList.RAW
    # Serialise every /subscribe and Mailgun event for this ADDRESS before
    # reading its rows (events.lock_address, 2026-11-07 audit): the decision
    # below rests on rows that may not exist yet, so a row lock can't cover
    # it. Two spellings of one address submitted at once each found no row
    # and each inserted one (SUB-8), and two submits for a departed address
    # each minted and mailed a token (SUB-6). FOR UPDATE on top covers the
    # row-level writers that don't take the address lock (/confirm and
    # /unsubscribe, which lock by token).
    await lock_address(session, normalized)
    existing = (
        await session.execute(
            select(Subscriber)
            .where(
                Subscriber.email_normalized == normalized,
                Subscriber.list_key == list_key,
            )
            # Should twins exist (SUB-8): an ACTIVE row first (the address is
            # already subscribed — a confirm-to-return on its unsubscribed twin
            # would put two active rows, and two digests, in one inbox); then
            # the row with exactly this spelling, since _send_confirm may adopt
            # the typed spelling, which must then belong to no other row here.
            .order_by(Subscriber.status != SubscriberStatus.ACTIVE, Subscriber.email != email)
            .with_for_update()
        )
    ).scalars().first()

    if existing is not None:
        if existing.status == SubscriberStatus.UNSUBSCRIBED:
            # Confirm-to-return: an address that previously left the list
            # (unsubscribed, hard-bounced, or complained — all end up
            # UNSUBSCRIBED) is never reactivated by a bare form submit. Anyone
            # can type anyone's email into the public form, and reactivating
            # on submit would let an abuser re-subscribe a reader who had
            # already escaped — with each complaint→suppress→resubscribe cycle
            # burning sender reputation too. Only a click from the inbox
            # itself proves the owner wants back in.
            # A risk-gated signup still awaiting its FIRST confirmation (see
            # signup_risk.py, _never_active) never subscribed, so "previously
            # unsubscribed / resume" would be nonsense (and the wrong email).
            # Re-send the first-time confirm (the per-address throttle still
            # applies).
            first_time = _never_active(existing)
            outcome = await _send_confirm(existing, first_time=first_time, to=email)
            return _confirm_reply(
                outcome,
                "Almost done — we've emailed you a confirmation link. Click "
                f"it to start receiving the {_list_label(existing)}."
                if first_time
                else "This address was previously unsubscribed. We've emailed a "
                f"confirmation link — click it to resume the {_list_label(existing)}.",
                suggestion=result.suggestion,
            )
        if reconfirm.is_pending(existing):
            # Subscribed, but asked to prove the signup was theirs (reconfirm.py)
            # and not yet answered: the sweep removes this row at the deadline.
            # "You're already subscribed" told a reader who came here instead
            # of clicking that all was well. The submit is NOT the answer —
            # anyone can type an address, and the cohort is the one a bot
            # typed in — so the row stays pending and nothing is sent; the
            # reply says where the answer is.
            message = (
                "You're subscribed, but we recently emailed this address asking "
                "you to confirm. Click the link in that email (check your spam "
                f"folder too) to keep receiving the {_list_label(existing)}."
            )
        else:
            message = (
                "You're already subscribed to the raw feed."
                if is_raw else "You're already subscribed."
            )
        return SubscribeResponse(ok=True, message=message, suggestion=result.suggestion)

    # Risk gate (ai_news/signup_risk.py): a signup carrying bot-wave signals
    # (Tor exit / recently-trapped subnet / subnet burst) degrades to
    # confirm-by-email — the row is created suppressed with a confirm token,
    # exactly like confirm-to-return, and activates only from the inbox. A
    # mistaken flag costs a real reader one click; a list-bombed victim simply
    # never confirms and never enters the list.
    risk = await signup_risk.assess(_client_ip(request))
    signup_risk.note_signup(_client_ip(request))
    if not risk:
        # Consent is per address, not per row (2026-11-07 audit, SUB-1): a
        # bounce or complaint suppresses only the memberships that exist, so
        # an address that left one list — unsubscribed, bounced, complained,
        # or never confirmed a risk-gated signup — could be put on the OTHER
        # list, active at once, by anyone typing it in; and a later digest-
        # form resubmit would clear Mailgun's complaint suppression for it.
        # Same answer as the risk gate: a click from the inbox, never a block.
        left_elsewhere = (
            await session.execute(
                select(Subscriber.id).where(
                    Subscriber.email_normalized == normalized,
                    Subscriber.list_key != list_key,
                    Subscriber.status == SubscriberStatus.UNSUBSCRIBED,
                ).limit(1)
            )
        ).first()
        if left_elsewhere is not None:
            risk = "address left another list"

    sub = Subscriber(
        email=email,
        email_normalized=normalized,
        # Single opt-in (Substack default) — except risk-gated signups, which
        # stay suppressed (confirmed_at=None marks "never was active", so
        # /confirm knows to treat it as a first-time subscribe).
        status=SubscriberStatus.UNSUBSCRIBED if risk else SubscriberStatus.ACTIVE,
        list_key=str(list_key),
        signup_source=source,
        confirmed_at=None if risk else _utcnow(),
    )
    try:
        # Savepoint so a concurrent insert racing on uq_subscribers_email rolls
        # back cleanly and we return idempotent success instead of a 500. The
        # flush on savepoint-release also populates sub.id for the event FK.
        async with session.begin_nested():
            session.add(sub)
    except IntegrityError:
        return SubscribeResponse(
            ok=True,
            message=("You're already subscribed to the raw feed."
                     if is_raw else "You're already subscribed."),
            suggestion=result.suggestion,
        )

    if risk:
        # No SUBSCRIBED event yet — it's recorded when the link is clicked, so
        # analytics never count signups that were never confirmed.
        outcome = await _send_confirm(sub, first_time=True)
        logger.info(
            "Signup risk-gated (%s): %s (source=%s, list=%s, confirm=%s)",
            risk, mask_email(normalized), source, list_key, outcome,
        )
        return _confirm_reply(
            outcome,
            "Almost done — we've emailed you a confirmation link. Click "
            f"it to start receiving the {_list_label(sub)}.",
            suggestion=result.suggestion,
        )

    await record_subscriber_event(
        session,
        subscriber=sub,
        event=SubscriberEventType.SUBSCRIBED,
        source=source,
        meta=attribution,
    )
    logger.info("New subscriber: %s (source=%s, list=%s)", mask_email(normalized), source, list_key)
    if not is_raw:
        await _send_welcome(sub)
    return SubscribeResponse(
        ok=True,
        message=(
            "You're subscribed to the raw feed! Expect a long, unfiltered "
            "email every morning."
            if is_raw else "You're subscribed! Watch for the next daily digest."
        ),
        suggestion=result.suggestion,
    )


# --- Welcome email -----------------------------------------------------------


async def _send_welcome(sub: Subscriber) -> None:
    """Email a short welcome to a brand-new digest subscriber (best-effort).

    Deliverability is the point, not just courtesy: the sending domain is
    young, so the first bulk digest often lands in spam/promotions. A 1:1
    welcome at signup gives the mailbox provider an immediate first touch and
    tells the reader where to look — and asking them to hit "Not spam" is a
    strong inbox-placement signal a small list can generate. A mail failure
    never fails the signup.
    """
    from integuide.email import MailgunClient

    from ai_news.digest import REPLY_WELCOME, unsubscribe_url

    try:
        client = MailgunClient()
        unsub = unsubscribe_url(sub.unsubscribe_token)
        text = (
            "Welcome — you're subscribed to the Integuide AI News daily digest.\n\n"
            "Every morning we send one email: the day's most relevant AI "
            "developments, each linked to its source, framed against the "
            "longer-term trends.\n\n"
            "One quick favour: we're a young sender, so some inboxes file the "
            "first few digests under spam or promotions. If tomorrow's edition "
            "isn't in your inbox, check there and mark it \"Not spam\".\n\n"
            f"Browse past editions: {config.APP_BASE_URL}/archive\n"
            f"The sources we watch: {config.APP_BASE_URL}/sources\n\n"
            f"{REPLY_WELCOME}\n\n"
            "Didn't sign up? Someone may have entered your address into our "
            "form — click below and you'll never hear from us again, no "
            "questions asked. (Changed your mind? Same link, anytime.)\n"
            f"{unsub}\n"
        )
        await client.send(
            to=sub.email,
            subject="Welcome to Integuide AI News",
            text=text,
            reply_to=config.DIGEST_REPLY_TO or None,
            headers={
                "List-Unsubscribe": f"<{unsub}>",
                "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
            },
        )
    except Exception as exc:  # never fail the signup request on a mail error
        logger.warning("Welcome email to %s failed: %s", mask_email(sub.email_normalized), exc)


# --- Resubscribe confirmation (confirm-to-return) ---------------------------

# One confirm email per address per window, no matter how many /subscribe hits
# (from however many IPs) name it — the throttle is per-address, so the public
# form can't be used to mail-bomb a victim with confirmation email. The
# throttled reply (_confirm_reply) names this window in words: change both.
_CONFIRM_RESEND_WINDOW_S = 24 * 3600

# What _send_confirm did, for the caller's reply.
CONFIRM_SENT = "sent"
CONFIRM_THROTTLED = "throttled"
CONFIRM_FAILED = "failed"


def _never_active(sub: Subscriber) -> bool:
    """A gated signup (risk verdict, or an address that left another list)
    still awaiting its first click: never confirmed AND never left.

    ``confirmed_at`` alone isn't the marker: ``provision_db.py
    --seed-subscriber`` wrote ACTIVE rows without it until 2026-11-07, and
    such a row that later left (``unsubscribed_at`` set) came back through
    the first-time confirm, with a SUBSCRIBED event for a returning reader
    (SUB-12). Nothing sets ``unsubscribed_at`` on a never-active row: every
    departure path flips only rows that were active.
    """
    return sub.confirmed_at is None and sub.unsubscribed_at is None


def _list_label(sub: Subscriber) -> str:
    """Name the membership in reader-facing copy (matches the unsubscribe pages)."""
    return "raw feed" if sub.list_key == SubscriberList.RAW else "daily digest"


def _confirm_reply(
    outcome: str, sent_message: str, *, suggestion: str | None
) -> SubscribeResponse:
    """The /subscribe reply for what ``_send_confirm`` actually did.

    Until 2026-11-11 the reply was written before the send and said "we've
    emailed a confirmation link" whatever happened: a reader inside the
    resend window, or behind a Mailgun error, waited for mail that was never
    coming. One wording per outcome, shared by the returning and first-time
    branches, so it says nothing about the address the old reply didn't
    (beyond "a confirmation went out in the last day").
    """
    if outcome == CONFIRM_SENT:
        return SubscribeResponse(ok=True, message=sent_message, suggestion=suggestion)
    if outcome == CONFIRM_THROTTLED:
        return SubscribeResponse(
            ok=True,
            message=(
                "We emailed a confirmation link to this address in the last 24 "
                "hours. Check your inbox and your spam folder; if it isn't "
                "there, you can ask for another tomorrow."
            ),
            suggestion=suggestion,
        )
    # No `suggestion` on the refusal: the page reads ok=false + suggestion as
    # "probable typo, press Subscribe again to confirm".
    return SubscribeResponse(
        ok=False,
        message=(
            "We couldn't send the confirmation email just now. Please try "
            "again in a few minutes."
        ),
    )


async def _send_confirm(
    sub: Subscriber, *, first_time: bool = False, to: str | None = None
) -> str:
    """Email a confirm link (best-effort, per-address throttled) and say what
    happened: ``CONFIRM_SENT``, ``CONFIRM_THROTTLED`` (one went out inside the
    window, nothing sent now) or ``CONFIRM_FAILED`` (Mailgun refused it or the
    call raised). The caller picks its reply from that (``_confirm_reply``).

    Two flavours of the same machinery: confirm-to-return for a previously-
    unsubscribed address (``first_time=False``), and first-time confirmation
    for a risk-gated signup (``first_time=True`` — see signup_risk.py), whose
    copy must acknowledge the reader may never have visited us at all.

    ``to`` is the spelling the person typed. The email goes there, and the
    row adopts it: the stored spelling can be the very one that died (a
    ``+tag`` address that hard-bounced), and mailing it again locked that
    reader out for good (2026-11-07 audit, SUB-9). Changing the spelling
    mints a new token, so the row's ``email`` is always the address its live
    link was mailed to, and the click proves that inbox. Only on a real send:
    a throttled submit changes nothing, so the one email per window still
    goes to one spelling. (Anyone can still spend that window, now on any
    spelling that normalizes the same, as they could before on the stored
    one; by design, like the suppression clearing below.)

    The token stays stable while a confirmation is pending, so a re-submit of
    the same spelling re-sends the same link. ``confirm_sent_at`` advances
    only when the send succeeded (or Mailgun is unconfigured — the dev
    log-instead-of-send fallback), so a transient mail error retries on the
    next submit. A mail error never raises: the row and its token are kept,
    and the reply asks the reader to try again.
    """
    now = _utcnow()
    sent_at = sub.confirm_sent_at
    if sent_at is not None:
        if sent_at.tzinfo is None:  # SQLite hands persisted datetimes back naive
            sent_at = sent_at.replace(tzinfo=timezone.utc)
        if (now - sent_at).total_seconds() < _CONFIRM_RESEND_WINDOW_S:
            return CONFIRM_THROTTLED
    if to and to != sub.email:
        sub.email = to
        sub.confirm_token = None  # a link mailed to the old spelling dies
    if not sub.confirm_token:
        sub.confirm_token = secrets.token_urlsafe(32)

    from integuide.email import MailgunClient

    from ai_news.digest import _signup_host, confirm_url

    label = _list_label(sub)
    try:
        client = MailgunClient()
        # A hard-bounced/complained address is also on Mailgun's OWN
        # suppression list, which silently drops mail at delivery — including
        # this confirm email, which would make the flow unable to rescue
        # exactly those addresses. The resubscribe attempt claims the address
        # is deliverable again, so best-effort clear the suppressions first.
        # Safe: the row stays UNSUBSCRIBED until the link is clicked (digests
        # don't resume), and a still-dead address just re-suppresses on the
        # confirm email's own bounce.
        await client.delete_suppressions(sub.email)
        if first_time:
            subject = "Confirm your subscription — Integuide AI News"
            text = (
                "Someone (hopefully you) entered this address on "
                f"{_signup_host()} to receive the Integuide AI News {label}.\n\n"
                f"To confirm and start receiving the {label}, open this link:\n\n"
                f"{confirm_url(sub.confirm_token)}\n\n"
                "If this wasn't you, simply ignore this email — nothing is "
                "subscribed and we won't email you again.\n"
            )
        else:
            subject = "Confirm your resubscription — Integuide AI News"
            text = (
                "Someone (hopefully you) asked to resubscribe this address to "
                f"the Integuide AI News {label}.\n\n"
                f"To confirm and resume the {label}, open this link:\n\n"
                f"{confirm_url(sub.confirm_token)}\n\n"
                "If this wasn't you, ignore this email — you'll stay "
                "unsubscribed and we won't email you.\n"
            )
        result = await client.send(to=sub.email, subject=subject, text=text)
        # send() returns None instead of raising on a Mailgun API error; only
        # stamp the throttle when the mail actually went out (or when Mailgun
        # is unconfigured — dev logs instead of sending), so a transient API
        # blip doesn't silence the confirm email for a whole window.
        if result is not None or not client.is_configured:
            sub.confirm_sent_at = now
            return CONFIRM_SENT
        logger.warning(
            "Confirm email to %s was refused by Mailgun (its error is logged above)",
            mask_email(sub.email_normalized),
        )
    except Exception as exc:  # never fail the signup request on a mail error
        logger.warning(
            "Resubscribe-confirm email to %s failed: %s", mask_email(sub.email_normalized), exc
        )
    return CONFIRM_FAILED


# --- Unsubscribe ------------------------------------------------------------


async def _do_unsubscribe(
    token: str, session: AsyncSession, *, source: str = "web"
) -> Subscriber | None:
    """Unsubscribe the (address, list) membership this token identifies.

    Returns the Subscriber row (so the caller can name the list in its copy),
    or None for an unknown/empty token. Only this one membership flips — an
    address on both lists keeps the other.
    """
    if not token:
        return None
    # FOR UPDATE (2026-11-07 audit, SUB-2): two overlapping POSTs — a
    # double-click, two tabs, the RFC 8058 one-click POST plus the page's
    # button — each read ACTIVE and each logged UNSUBSCRIBED, so the event
    # log's churn drifted from the status count. The second now waits for the
    # first's commit and sees the new status. (A no-op on SQLite.)
    sub = (
        await session.execute(
            select(Subscriber)
            .where(Subscriber.unsubscribe_token == token)
            .with_for_update()
        )
    ).scalars().first()
    if sub is None:
        return None
    if sub.status != SubscriberStatus.UNSUBSCRIBED:
        sub.status = SubscriberStatus.UNSUBSCRIBED
        sub.unsubscribed_at = _utcnow()
        await record_subscriber_event(
            session,
            subscriber=sub,
            event=SubscriberEventType.UNSUBSCRIBED,
            source=source,
        )
        logger.info(
            "Unsubscribed: %s (list=%s, source=%s)",
            mask_email(sub.email_normalized), sub.list_key, source,
        )
    return sub


def _card_page(title: str, body_html: str) -> str:
    # The branded site shell (masthead + footer), not a generic white card —
    # the unsubscribe/confirm pages are part of the product too.
    return page_shell(f"{title} · Integuide AI News", f'<div class="card">{body_html}</div>')


def _broken_link_page() -> str:
    return _card_page(
        "Unsubscribe",
        "<h2>This unsubscribe link looks broken</h2>"
        "<p>The link may have been cut short by your email client. Use the "
        "unsubscribe link at the bottom of your latest digest — or just reply "
        "to any digest email and we'll remove you.</p>",
    )


@router.get("/unsubscribe", response_class=HTMLResponse)
async def unsubscribe_get(token: str = "", session: AsyncSession = Depends(get_session, scope="function")):
    """Confirmation page only — the mutation happens on POST below.

    The per-subscriber link sits in every digest body, and corporate mail
    gateways (Outlook SafeLinks, Proofpoint, Mimecast) prefetch every body
    link with a GET — a mutating GET silently unsubscribed readers at the
    very organisations whose mail gateways do this, with no user action.
    """
    sub = None
    if token:
        sub = (
            await session.execute(
                select(Subscriber).where(Subscriber.unsubscribe_token == token)
            )
        ).scalars().first()
    if sub is None:
        # Token-holders are the only audience here (the 43-char token is
        # unguessable), so honest "broken link" copy beats a fake confirmation
        # — a line-wrapped URL otherwise tells the user they're out while the
        # digests keep coming (a classic path to a spam complaint).
        return HTMLResponse(_broken_link_page())
    # The token identifies one (address, list) membership — name the list so a
    # reader on both knows exactly which emails stop.
    is_raw = sub.list_key == SubscriberList.RAW
    list_label = "raw feed" if is_raw else "daily digest"
    resub_hint = (
        'You can resubscribe anytime from the <a href="/sources">sources page</a>.'
        if is_raw
        else 'You can resubscribe anytime from the <a href="/">home page</a>.'
    )
    if sub.status == SubscriberStatus.UNSUBSCRIBED:
        return HTMLResponse(_card_page(
            "Unsubscribed",
            "<h2>You're already unsubscribed</h2>"
            f"<p>No more {list_label} emails will be sent to <b>{_esc(sub.email)}</b>. "
            f"{resub_hint}</p>",
        ))
    return HTMLResponse(_card_page(
        "Unsubscribe",
        f"<h2>Stop the {list_label}?</h2>"
        f"<p>This will unsubscribe <b>{_esc(sub.email)}</b> from the AI News "
        f"{list_label}"
        + (" (the curated daily digest is unaffected)." if is_raw else ".")
        + "</p>"
        f'<form method="post" action="/unsubscribe?{urlencode({"token": token})}">'
        '<button type="submit" class="btn">Unsubscribe</button></form>',
    ))


@router.post("/unsubscribe", response_class=HTMLResponse)
async def unsubscribe_post(
    request: Request, token: str = "", session: AsyncSession = Depends(get_session, scope="function")
):
    """The actual unsubscribe: RFC 8058 one-click target + the confirm form."""
    # Attribution: a genuine one-click POST carries List-Unsubscribe=One-Click
    # in the form body (mailbox providers send it); the confirm button doesn't.
    try:
        form = await request.form()
    except Exception:
        form = {}
    source = "one-click" if form.get("List-Unsubscribe") == "One-Click" else "web"
    sub = await _do_unsubscribe(token, session, source=source)
    if sub is None:
        return HTMLResponse(_broken_link_page())
    if sub.list_key == SubscriberList.RAW:
        body = (
            "<h2>You've been unsubscribed</h2>"
            "<p>You won't receive any more raw-feed emails. Any daily-digest "
            "subscription is unaffected. You can resubscribe anytime from the "
            '<a href="/sources">sources page</a>.</p>'
        )
    else:
        body = (
            "<h2>You've been unsubscribed</h2>"
            "<p>You won't receive any more daily digests. You can resubscribe "
            'anytime from the <a href="/">home page</a>.</p>'
        )
    return HTMLResponse(_card_page("Unsubscribed", body))


# --- Confirm resubscription (confirm-to-return) ------------------------------


def _broken_confirm_page() -> str:
    return _card_page(
        "Confirm subscription",
        "<h2>This confirmation link looks broken</h2>"
        "<p>The link may have been cut short by your email client, or already "
        "used. You can request a fresh one by signing up again on the "
        '<a href="/">home page</a>.</p>',
    )


async def _subscriber_by_confirm_token(
    token: str, session: AsyncSession, *, lock: bool = False
) -> Subscriber | None:
    if not token:
        return None
    query = select(Subscriber).where(Subscriber.confirm_token == token)
    if lock:
        # The POST locks (SUB-2, as in _do_unsubscribe): a concurrent second
        # click waits, then finds the single-use token gone and gets the
        # "broken or already used" page — one event, one welcome email.
        query = query.with_for_update()
    return (await session.execute(query)).scalars().first()


@router.get("/confirm", response_class=HTMLResponse)
async def confirm_get(token: str = "", session: AsyncSession = Depends(get_session, scope="function")):
    """Confirmation page only — the mutation happens on POST below.

    The same GET-page / POST-mutate split as /unsubscribe, and here it is
    load-bearing for the whole feature: corporate mail gateways prefetch body
    links with GET, so a mutating GET would reactivate a suppressed address
    with no human click — exactly the consent this flow exists to prove.
    """
    sub = await _subscriber_by_confirm_token(token, session)
    if sub is None:
        return HTMLResponse(_broken_confirm_page())
    label = _list_label(sub)
    action = f'<form method="post" action="/confirm?{urlencode({"token": token})}">'
    if reconfirm.is_pending(sub):
        # Still subscribed, asked to prove the signup was theirs (reconfirm.py).
        return HTMLResponse(_card_page(
            "Confirm subscription",
            f"<h2>Keep the {label}?</h2>"
            f"<p>This confirms that you want <b>{_esc(sub.email)}</b> to keep "
            f"receiving the AI News {label}.</p>"
            f'{action}<button type="submit" class="btn">Yes, keep me subscribed</button></form>',
        ))
    # A risk-gated first-time signup (_never_active) never was active, so the
    # copy says "start", not "resume".
    if _never_active(sub):
        heading, verb, button = f"Start the {label}?", "subscribe", "Yes, subscribe me"
    else:
        heading, verb, button = f"Resume the {label}?", "resubscribe", "Yes, resubscribe me"
    return HTMLResponse(_card_page(
        "Confirm subscription",
        f"<h2>{heading}</h2>"
        f"<p>This will {verb} <b>{_esc(sub.email)}</b> to the AI News "
        f"{label}.</p>"
        f'{action}<button type="submit" class="btn">{button}</button></form>',
    ))


@router.post("/confirm", response_class=HTMLResponse)
async def confirm_post(token: str = "", session: AsyncSession = Depends(get_session, scope="function")):
    """The actual reactivation — only reachable with the emailed token."""
    sub = await _subscriber_by_confirm_token(token, session, lock=True)
    if sub is None:
        return HTMLResponse(_broken_confirm_page())
    if reconfirm.is_pending(sub):
        await reconfirm.confirm(session, sub)
        return HTMLResponse(_card_page(
            "Subscribed",
            "<h2>Thanks — you're staying on the list</h2>"
            f"<p>The {_list_label(sub)} will keep arriving as usual. You can "
            "unsubscribe anytime using the link at the bottom of any email.</p>",
        ))
    # A risk-gated first-time signup (_never_active): the click IS the
    # (delayed) subscribe, so record SUBSCRIBED — not RESUBSCRIBED — send the
    # welcome the immediate path would have, and word the page as a start
    # rather than a resumption.
    first_time = _never_active(sub)
    if sub.status != SubscriberStatus.ACTIVE:
        sub.status = SubscriberStatus.ACTIVE
        sub.unsubscribed_at = None
        sub.confirmed_at = _utcnow()
        await record_subscriber_event(
            session,
            subscriber=sub,
            event=(
                SubscriberEventType.SUBSCRIBED
                if first_time
                else SubscriberEventType.RESUBSCRIBED
            ),
            source="email-confirm",
        )
        if first_time:
            logger.info("New subscriber via confirm link: %s", mask_email(sub.email_normalized))
            if sub.list_key != SubscriberList.RAW:
                await _send_welcome(sub)
        else:
            logger.info("Resubscribed via confirm link: %s", mask_email(sub.email_normalized))
    # Single-use: a lingering token would let a years-old email reactivate a
    # future unsubscribe. A later resubscribe attempt mints a fresh one. (The
    # one deliberate exception: reconfirm.py's sweep keeps a lapsed row's
    # token, so that email's link can still bring them back.)
    sub.confirm_token = None
    sub.confirm_sent_at = None
    return HTMLResponse(_card_page(
        "Subscribed",
        ("<h2>You're on the list</h2>" if first_time else "<h2>You're back on the list</h2>")
        + f"<p>The {_list_label(sub)} will "
        + ("start" if first_time else "resume")
        + " with the next edition. You can unsubscribe anytime using the link "
        "at the bottom of any email.</p>",
    ))


# --- Contact ----------------------------------------------------------------

_CONTACT_SUCCESS = "Thanks — your message has been received."
_PUBLIC_CONTACT_KINDS = frozenset({ContactKind.CONTACT, ContactKind.SOURCE_SUGGESTION})


@router.get("/api/contact-challenge", response_model=ContactChallengeResponse)
async def contact_challenge():
    """Mint the contact form's anti-spam token (see ai_news/antispam.py).

    The landing page's JS fetches this at load and echoes the token back in the
    POST. The question is also how an AI agent proves it is reasoning rather
    than template-blasting — the answer never appears here, only the operands.
    """
    question, token = antispam.new_challenge()
    return ContactChallengeResponse(
        token=token,
        question=question,
        note=(
            "Autonomous AI agents acting in good faith are welcome here. To "
            "verify you are reasoning rather than blindly submitting, include "
            f"the line 'AGENT: <answer>' in your message, where <answer> is "
            f"the result of {question}. Verified agent messages are read and "
            "answered."
        ),
    )


@router.post("/contact", response_model=ContactResponse)
async def contact(
    body: ContactRequest,
    request: Request,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    from integuide.email import validate_email_address

    if not _contact_limiter.allow(_client_ip(request)):
        return JSONResponse(
            status_code=429,
            content={"ok": False, "message": "Too many messages — please try again later."},
        )

    text = (body.body or "").strip()
    if not text:
        return ContactResponse(ok=False, message="Please include a message.")

    # Anti-spam evaluation (ai_news/antispam.py). A tripped submission is
    # silently dropped: the response is byte-for-byte the success path, so bots
    # get no feedback to adapt against. It runs before email validation so a
    # bot can't even learn its throwaway address was malformed. A capable AI
    # agent overrides the traps by answering the reasoning challenge; that
    # path is welcomed but tagged in the maintainer email.
    verdict = antispam.evaluate(body.contact_ref, body.form_ts, text)
    if verdict.drop:
        # Feed the signup risk gate too: the observed bot posts contact spam
        # and signups from the same Tor exits, so a contact trap-trip marks
        # the subnet as hostile for /subscribe as well.
        signup_risk.note_trap(_client_ip(request))
        logger.info(
            "Contact form spam dropped (%s) from %s",
            verdict.trap_label, mask_ip(_client_ip(request)),
        )
        return ContactResponse(ok=True, message=_CONTACT_SUCCESS)

    email = (body.email or "").strip().lower() or None
    if email:
        result = validate_email_address(email)
        if result.error:
            return ContactResponse(ok=False, message=f"Email problem: {result.error}")

    # The public form stores only its own kinds: "reply" and "tip" mean an
    # inbound webhook kept the mail, and a form post must not pass as one
    # (2026-11-07 audit, SUB-10). Anything else is a plain contact, as before.
    kind = body.kind if body.kind in _PUBLIC_CONTACT_KINDS else ContactKind.CONTACT
    session.add(ContactMessage(email=email, body=text[:5000], kind=str(kind)))
    logger.info(
        "Contact message stored (kind=%s, email=%s, agent=%s)",
        kind, mask_email(email), verdict.agent_verified,
    )

    # Best-effort: the message to CONTACT_EMAIL (dev fallback logs instead).
    if config.CONTACT_EMAIL:
        try:
            from integuide.email import MailgunClient

            agent_tag = " [AI-AGENT]" if verdict.agent_verified else ""
            channel = ""
            if verdict.agent_verified:
                tripped = (
                    f" (trap tripped: {verdict.trap_label})" if verdict.trap_label else ""
                )
                channel = f"Channel: Verified AI agent{tripped}\n"
            client = MailgunClient()
            await client.send(
                to=config.CONTACT_EMAIL,
                subject=f"[ai_news] {kind} message{agent_tag}",
                text=f"From: {email or 'anonymous'}\n{channel}\n{text}",
                # The inbox it went to, never the typed address: a header
                # carries nothing a stranger wrote (the sender is in the body;
                # the form doesn't check that the address is theirs). Without
                # a Reply-To, a reply would reach our From's inbound route,
                # the review webhook (tests/test_maintainer_mail_reply_to.py).
                reply_to=config.CONTACT_EMAIL,
            )
        except Exception as exc:  # never fail the request on notify error
            logger.warning("Maintainer notify failed: %s", exc)

    return ContactResponse(ok=True, message=_CONTACT_SUCCESS)


# Register this module as the MVP 'core' feature.
register_feature("core", router)
