"""MCP Events — "tell me when a new edition is published" for ChatGPT.

The event half of the public MCP server (``server/mcp_routes.py`` speaks the
protocol; this module is the domain logic, protocol-free and testable). Built
to OpenAI's MCP Events guide (developers.openai.com/plugins, "MCP Events"),
which implements the draft MCP Events extension
(github.com/modelcontextprotocol/experimental-ext-triggers-events) with
webhook delivery only:

1. ``events/list`` describes ONE event, ``edition.published``, with an
   optional ``topic`` filter (an archive-search query: the edition is only
   delivered when it matches, so "tell me when the digest covers export
   controls" wakes the user's task on those days alone).
2. ``events/subscribe`` hands us a callback URL + a ``whsec_`` signing
   secret. We verify the callback (a signed one-time challenge it must echo),
   then store the subscription (``McpEventSubscription``) under a
   deterministic key, with a finite expiry the client refreshes.
3. The dispatcher (``run_dispatcher``, started by the web process) polls for
   newly visible editions and POSTs one signed event per subscription
   (``ai_news/webhooks.py``), with bounded retries and backoff.
4. ``events/unsubscribe`` deletes the row.

The endpoint is unauthenticated (the archive is public), so there is no
principal: identity is (event, arguments, callback URL), and the callback
verification is what stops anyone using us to POST at a URL that never asked.
Nothing about the person behind a subscription reaches us.

The edition is detected from the database rather than signalled by the
pipeline: the send (``digest.send_issue``) runs in the timer process, the
dispatcher in the long-running web process, and "a visible edition newer than
this subscription's watermark" is a fact either can read — no coupling, and a
restart or a deploy mid-morning loses nothing (the watermark is persisted).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.orm.attributes import set_committed_value

from ai_news import archive_search, config, webhooks
from ai_news.models import Issue, Item, McpEventSubscription
from ai_news.sources.base import to_utc
from ai_news.visibility import visible_conditions

logger = logging.getLogger(__name__)

EDITION_PUBLISHED = "edition.published"

# JSON-RPC error codes. -32602 is the spec's invalid-params; -32015 is the
# MCP Events draft's CallbackEndpointError (OpenAI: "return JSON-RPC error
# -32015 (CallbackEndpointError) with a categorized data.reason").
INVALID_PARAMS = -32602
CALLBACK_ENDPOINT_ERROR = -32015
# Our own server-error code (the -32000..-32099 range is implementation-defined).
CAPACITY_ERROR = -32001

TOPIC_MAX_CHARS = archive_search.QUERY_MAX_CHARS
# A refresh that rotates the secret keeps signing with both keys this long
# (OpenAI: "during a short rotation window, sign with both the old and new keys").
SECRET_ROTATION_S = 15 * 60
# Retry delays after each failed delivery attempt of one edition; one more
# failure past the last gives that edition up.
RETRY_DELAYS_S = (60, 5 * 60, 15 * 60, 60 * 60, 3 * 60 * 60)
# An edition older than this is never delivered (a long outage must not
# replay a week of mornings into someone's chat).
EVENT_MAX_AGE = timedelta(hours=48)
STORIES_IN_PAYLOAD = 10
MATCHES_IN_PAYLOAD = 4

EVENT_DEFINITION = {
    "name": EDITION_PUBLISHED,
    "description": (
        "A new edition of the Integuide AI News daily digest was published: the "
        "day's most important AI developments (frontier model releases, notable "
        "research, AI policy and safety), once a day, usually between 09:00 and "
        "10:00 Sydney time. With a topic, the event fires only on days the "
        "edition covers that topic. The payload carries the edition's date, "
        "title, link and headlines; call get_edition with the date for the full "
        "text."
    ),
    "delivery": ["webhook"],
    "inputSchema": {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "maxLength": TOPIC_MAX_CHARS,
                "description": (
                    "Optional. Only deliver editions that mention this topic — "
                    "words are ANDed, \"quoted phrases\" match exactly, and common "
                    "synonyms are included (e.g. export controls, robotics, "
                    "\"EU AI Act\"). Omit to receive every edition."
                ),
            },
        },
        "additionalProperties": False,
    },
    "payloadSchema": {
        "type": "object",
        "properties": {
            "edition_date": {"type": "string", "description": "The edition's date (YYYY-MM-DD, Sydney)."},
            "title": {"type": "string", "description": "The edition's headline."},
            "url": {"type": "string", "description": "The edition on the web."},
            "stories": {
                "type": "array",
                "description": "The edition's stories, top story first.",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "source_url": {"type": "string"},
                    },
                    "required": ["title", "source_url"],
                    "additionalProperties": False,
                },
            },
            "topic": {"type": "string", "description": "The subscription's topic, when it has one."},
            "matches": {
                "type": "array",
                "description": "Where the edition mentions the topic (only with a topic).",
                "items": {
                    "type": "object",
                    "properties": {
                        "section": {"type": "string"},
                        "heading": {"type": "string"},
                        "snippet": {"type": "string"},
                    },
                    "required": ["section", "snippet"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["edition_date", "title", "url", "stories"],
        "additionalProperties": False,
    },
}


class EventError(Exception):
    """A JSON-RPC error for the protocol layer to return as-is."""

    def __init__(self, code: int, message: str, data: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return to_utc(dt).isoformat(timespec="seconds").replace("+00:00", "Z")


def list_events() -> dict:
    return {"events": [EVENT_DEFINITION]}


# --- subscribe / unsubscribe ----------------------------------------------------


def canonical_arguments(name: str, arguments) -> dict:
    """Validate a subscription's arguments against the event's inputSchema and
    return them canonical (blank optional fields dropped), so ``{}`` and
    ``{"topic": ""}`` are the same subscription."""
    if name != EDITION_PUBLISHED:
        raise EventError(INVALID_PARAMS, f"Unknown event: {name!r}",
                         {"reason": "unknown_event"})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise EventError(INVALID_PARAMS, "arguments must be an object")
    unknown = set(arguments) - {"topic"}
    if unknown:
        raise EventError(INVALID_PARAMS, f"Unknown argument(s): {', '.join(sorted(unknown))}")
    out: dict = {}
    topic = arguments.get("topic")
    if topic is not None:
        if not isinstance(topic, str):
            raise EventError(INVALID_PARAMS, "topic must be a string")
        topic = " ".join(topic.split())
        if len(topic) > TOPIC_MAX_CHARS:
            raise EventError(INVALID_PARAMS, f"topic is longer than {TOPIC_MAX_CHARS} characters")
        if topic:
            if not archive_search.parse_query(archive_search.parse_date_filters(topic)[0]):
                raise EventError(INVALID_PARAMS, "topic has no searchable words")
            out["topic"] = topic
    return out


def subscription_key(name: str, arguments: dict, callback_url: str) -> str:
    """Deterministic id from the subscription's identity; canonical JSON so key
    order never makes a duplicate."""
    ident = json.dumps([name, arguments, callback_url], sort_keys=True, separators=(",", ":"))
    return "sub_" + hashlib.sha256(ident.encode("utf-8")).hexdigest()[:40]


def _delivery(params: dict, *, need_secret: bool) -> tuple[str, str | None]:
    delivery = params.get("delivery")
    if not isinstance(delivery, dict):
        raise EventError(INVALID_PARAMS, "delivery is required")
    if delivery.get("mode") != "webhook":
        raise EventError(INVALID_PARAMS, "only webhook delivery is supported",
                         {"reason": "unsupported_delivery"})
    url = delivery.get("url")
    if not isinstance(url, str) or not url:
        raise EventError(INVALID_PARAMS, "delivery.url is required")
    secret = delivery.get("secret")
    if need_secret:
        try:
            webhooks.decode_secret(secret)
        except ValueError as exc:
            raise EventError(INVALID_PARAMS, f"delivery.secret: {exc}",
                             {"reason": "invalid_secret"}) from exc
    return url, secret


def _granted_ttl(params: dict) -> timedelta:
    """The lifetime we grant. Absent ``ttlMs`` → our default; a number →
    clamped to [min, max]; ``null`` (no expiry) is NOT granted — an
    unauthenticated server has no other way to retire an abandoned
    subscription, and the spec lets us return a finite ``refreshBefore``."""
    lo = config.MCP_EVENTS_MIN_TTL_S
    hi = config.MCP_EVENTS_MAX_TTL_S
    if "ttlMs" not in params or params["ttlMs"] is None:
        seconds = config.MCP_EVENTS_DEFAULT_TTL_S
    else:
        try:
            seconds = float(params["ttlMs"]) / 1000.0
        except (TypeError, ValueError) as exc:
            raise EventError(INVALID_PARAMS, "ttlMs must be a number of milliseconds") from exc
    return timedelta(seconds=max(lo, min(hi, seconds)))


# Callback verifications per callback SITE per minute — bounds how hard a
# caller can make us POST at a receiver that never echoes (the challenge
# itself is the consent check; this caps the cost of failing it). Keyed on
# the site, not the host, so a wildcard domain's subdomains share one bucket.
_verify_limiter_hits: dict[str, list[float]] = {}


def _verify_allowed(site: str) -> bool:
    now = asyncio.get_running_loop().time()
    hits = [t for t in _verify_limiter_hits.get(site, []) if now - t < 60]
    if len(hits) >= config.MCP_EVENTS_VERIFY_PER_SITE_PER_MIN:
        _verify_limiter_hits[site] = hits
        return False
    hits.append(now)
    _verify_limiter_hits[site] = hits
    if len(_verify_limiter_hits) > 5000:
        _verify_limiter_hits.pop(next(iter(_verify_limiter_hits)))
    return True


# Challenge POSTs in flight across every site. The per-site bucket alone
# leaves the total open: rotating sites from a few IPs (the /mcp limiter
# allows 600 calls a minute each) could hold hundreds of sockets for
# webhooks.TOTAL_TIMEOUT_S apiece. Over the ceiling a subscribe is refused,
# not queued — the client retries, as it does on any rate limit.
_verify_in_flight = 0


def reset_state() -> None:
    """Tests: forget the in-process verification rate-limit memory."""
    global _verify_in_flight
    _verify_limiter_hits.clear()
    _verify_in_flight = 0


async def verify_callback(url: str, secret: str, key: str) -> None:
    """Send the signed one-time challenge; the callback must answer 2xx with
    the same challenge (compared in constant time). Raises ``EventError``
    (-32015, ``data.reason``) on any failure."""
    global _verify_in_flight
    try:
        host, _ = webhooks.check_callback_url(url)
    except webhooks.CallbackRefused as exc:
        raise EventError(CALLBACK_ENDPOINT_ERROR, str(exc), {"reason": exc.reason}) from exc
    if _verify_in_flight >= config.MCP_EVENTS_VERIFY_MAX_IN_FLIGHT:
        raise EventError(CALLBACK_ENDPOINT_ERROR, "too many verifications in progress; try again later",
                         {"reason": "rate_limited"})
    if not _verify_allowed(webhooks.callback_site(host)):
        raise EventError(CALLBACK_ENDPOINT_ERROR, "too many verifications for this host",
                         {"reason": "rate_limited"})
    challenge = secrets.token_urlsafe(24)
    _verify_in_flight += 1
    try:
        result = await webhooks.post_signed(
            url, {"type": "verification", "challenge": challenge},
            secret=secret, msg_id=f"msg_verification_{secrets.token_hex(12)}",
            extra_headers={"X-MCP-Subscription-Id": key},
        )
    except webhooks.CallbackRefused as exc:
        raise EventError(CALLBACK_ENDPOINT_ERROR, str(exc), {"reason": exc.reason}) from exc
    finally:
        _verify_in_flight -= 1
    if result.status is None:
        raise EventError(CALLBACK_ENDPOINT_ERROR, "callback did not respond",
                         {"reason": result.error or "timeout"})
    if not result.ok:
        raise EventError(CALLBACK_ENDPOINT_ERROR, f"callback answered HTTP {result.status}",
                         {"reason": "http_error", "status": result.status})
    try:
        echoed = json.loads(result.body.decode("utf-8")).get("challenge")
    except (ValueError, AttributeError, UnicodeDecodeError):
        echoed = None
    if not isinstance(echoed, str) or not hmac.compare_digest(
        echoed.encode("utf-8"), challenge.encode("utf-8")
    ):
        raise EventError(CALLBACK_ENDPOINT_ERROR, "callback did not echo the challenge",
                         {"reason": "challenge_failed"})


async def _find(session: AsyncSession, key: str) -> McpEventSubscription | None:
    return (
        await session.execute(
            select(McpEventSubscription).where(McpEventSubscription.subscription_key == key)
        )
    ).scalars().first()


async def _check_capacity(session: AsyncSession, site: str, now: datetime) -> None:
    """Two ceilings on live subscriptions: per callback site (one party —
    whoever controls a domain that echoes our challenge — can't crowd out
    everyone else's receiver, e.g. ChatGPT's) and overall (storage + the size
    of a delivery pass)."""
    live = McpEventSubscription.expires_at > now
    site_count, total = (
        await session.execute(
            select(
                func.count(McpEventSubscription.id).filter(McpEventSubscription.callback_site == site),
                func.count(McpEventSubscription.id),
            ).where(live)
        )
    ).one()
    if site_count >= config.MCP_EVENTS_MAX_SUBSCRIPTIONS_PER_SITE or (
        total >= config.MCP_EVENTS_MAX_SUBSCRIPTIONS
    ):
        raise EventError(CAPACITY_ERROR, "subscription capacity reached; try again later",
                         {"reason": "capacity"})


class _RowGone(Exception):
    """The row a refresh read was deleted before the refresh wrote it."""


async def subscribe(session: AsyncSession, params: dict) -> dict:
    """Create or refresh a subscription → ``{id, refreshBefore, cursor, truncated}``."""
    try:
        return await _subscribe(session, params)
    except _RowGone:
        # The expiry sweep or a concurrent unsubscribe deleted the row between
        # our read and our refresh (2026-11-07 audit, OPS-8: the ORM refresh
        # then raised StaleDataError, an internal error). Answer as if this
        # request had come a moment later: a new subscription, challenged and
        # capacity-checked like any other. A second loss is left to raise.
        return await _subscribe(session, params)


async def _subscribe(session: AsyncSession, params: dict) -> dict:
    if not isinstance(params, dict):
        raise EventError(INVALID_PARAMS, "params must be an object")
    name = params.get("name")
    arguments = canonical_arguments(name, params.get("arguments"))
    url, secret = _delivery(params, need_secret=True)
    try:
        host, _ = webhooks.check_callback_url(url)
    except webhooks.CallbackRefused as exc:
        raise EventError(CALLBACK_ENDPOINT_ERROR, str(exc), {"reason": exc.reason}) from exc
    site = webhooks.callback_site(host)
    if config.MCP_EVENTS_CALLBACK_SITES and site not in config.MCP_EVENTS_CALLBACK_SITES:
        raise EventError(CALLBACK_ENDPOINT_ERROR, "callback host is not accepted",
                         {"reason": "site_not_allowed"})
    key = subscription_key(name, arguments, url)
    ttl = _granted_ttl(params)
    now = _now()
    row = await _find(session, key)
    if row is not None and to_utc(row.expires_at) <= now:
        # Expired but not yet swept: a re-subscribe is a new subscription.
        await session.delete(row)
        await session.flush()
        row = None
    if row is None:
        # Checked before the challenge so a full server POSTs at nobody.
        await _check_capacity(session, site, now)
    # A refresh with the SAME secret within the cache window skips the
    # challenge. A new secret is always re-verified: with no authenticated
    # principal, the challenge (signed with the new key, echoed only by a
    # receiver that holds it) is what proves the rotation comes from the
    # subscriber — otherwise anyone who learned a callback URL could swap in
    # their own key and break that subscription's signatures.
    verified_recently = row is not None and secret == row.secret and (
        now - to_utc(row.verified_at) < timedelta(seconds=config.MCP_EVENTS_VERIFY_CACHE_S)
    )
    if not verified_recently:
        # Release the pooled DB connection before the network: a challenge
        # can take up to webhooks.TOTAL_TIMEOUT_S, and every pending
        # subscribe holding a connection that long would starve the rest of
        # the site (the archive, signups, /health). Re-read afterwards — a
        # concurrent request may have created or refreshed the row meanwhile.
        await session.commit()
        await verify_callback(url, secret, key)
        row = await _find(session, key)
        if row is None:
            # Again after the challenge: concurrent first-time subscribes all
            # passed the first check while their challenges were in flight.
            await _check_capacity(session, site, now)
    expires = now + ttl
    if row is None:
        fresh = McpEventSubscription(
            subscription_key=key, event_name=name, arguments=arguments,
            callback_url=url, callback_site=site, secret=secret, created_at=now, refreshed_at=now,
            expires_at=expires, verified_at=now, delivered_through=now,
            attempts=0, failed_editions=0,
        )
        try:
            async with session.begin_nested():
                session.add(fresh)
            logger.info("MCP events: new %s subscription %s", name, key)
            return {"id": key, "refreshBefore": _iso(expires), "cursor": None, "truncated": False}
        except IntegrityError:
            # A concurrent subscribe for the same key (a client retry
            # overlapping ours) inserted between our re-read and our insert:
            # refresh that row.
            row = await _find(session, key)
            if row is None:
                raise _RowGone() from None
    # A Core UPDATE by id, not ORM attribute writes: the row can be deleted
    # under us (the sweep, an unsubscribe), and the ORM flush would raise
    # StaleDataError where this sees a rowcount of 0.
    values: dict = {"refreshed_at": now, "expires_at": expires}
    if secret != row.secret:
        values.update(previous_secret=row.secret, secret_rotated_at=now, secret=secret)
    if not verified_recently:
        values["verified_at"] = now
    refreshed = await session.execute(
        update(McpEventSubscription).where(McpEventSubscription.id == row.id).values(**values)
        .execution_options(synchronize_session=False)
    )
    if not refreshed.rowcount:
        raise _RowGone()
    for k, v in values.items():
        set_committed_value(row, k, v)
    return {"id": key, "refreshBefore": _iso(expires), "cursor": None, "truncated": False}


async def unsubscribe(session: AsyncSession, params: dict) -> dict:
    """Stop a subscription (idempotent: an unknown one is already stopped)."""
    if not isinstance(params, dict):
        raise EventError(INVALID_PARAMS, "params must be an object")
    name = params.get("name")
    arguments = canonical_arguments(name, params.get("arguments"))
    url, _ = _delivery(params, need_secret=False)
    key = subscription_key(name, arguments, url)
    result = await session.execute(
        delete(McpEventSubscription).where(McpEventSubscription.subscription_key == key)
        .execution_options(synchronize_session=False)
    )
    if result.rowcount:
        logger.info("MCP events: unsubscribed %s", key)
    return {}


# --- delivery -------------------------------------------------------------------


def _visible_conditions() -> list:
    # The archive's rule (ai_news.visibility): an edition hidden from the
    # public archive is never announced either. Plus a send stamp, which the
    # watermark compares against.
    return [*visible_conditions(), Issue.sent_at.is_not(None)]


def edition_url(issue: Issue) -> str:
    return f"{config.APP_BASE_URL}/archive/{issue.id}"


def edition_title(issue: Issue) -> str:
    subject = (issue.subject or "").strip()
    head, sep, rest = subject.partition(":")
    if sep and head.strip().lower() == "digest":
        subject = rest.strip()
    return subject or f"AI news for {issue.run_date.isoformat()}"


@dataclass
class _Edition:
    issue: Issue
    items: list[Item]
    sent_at: datetime
    doc: archive_search.EditionDoc | None = None

    def search_doc(self) -> archive_search.EditionDoc:
        if self.doc is None:
            self.doc = archive_search.build_edition_doc(self.issue, self.items)
        return self.doc


def topic_matches(edition: _Edition, topic: str) -> list[dict] | None:
    """The topic's matching passages in this edition, or None when it doesn't
    match (the archive search's own semantics: every term must hit)."""
    result = archive_search.search(
        [edition.search_doc()], topic, sort="relevance", suggest=False,
    )
    if not result.editions:
        return None
    labels = {k: v[0] for k, v in archive_search.SECTIONS.items()}
    out = []
    for ph in result.editions[0].hits[:MATCHES_IN_PAYLOAD]:
        section = next(
            (labels[k] for k, v in archive_search.SECTIONS.items() if ph.passage.kind in v[2]),
            "Headline" if ph.passage.kind == "subject" else ph.passage.kind,
        )
        match = {"section": section, "snippet": ph.plain}
        if ph.passage.heading:
            match["heading"] = ph.passage.heading
        out.append(match)
    return out


def event_payload(sub: McpEventSubscription, edition: _Edition, matches: list[dict] | None) -> dict:
    issue = edition.issue
    data: dict = {
        "edition_date": issue.run_date.isoformat(),
        "title": edition_title(issue),
        "url": edition_url(issue),
        "stories": [
            {"title": it.title, "source_url": it.url}
            for it in edition.items[:STORIES_IN_PAYLOAD]
        ],
    }
    topic = (sub.arguments or {}).get("topic")
    if topic:
        data["topic"] = topic
        data["matches"] = matches or []
    event_id = "evt_" + hashlib.sha256(
        f"{issue.id}|{sub.subscription_key}".encode("utf-8")
    ).hexdigest()[:32]
    return {
        "eventId": event_id,
        "name": EDITION_PUBLISHED,
        "timestamp": _iso(edition.sent_at),
        "data": data,
        "cursor": None,
    }


def _signing_secrets(sub: McpEventSubscription, now: datetime) -> list[str]:
    out = [sub.secret]
    if (sub.previous_secret and sub.secret_rotated_at
            and now - to_utc(sub.secret_rotated_at) < timedelta(seconds=SECRET_ROTATION_S)):
        out.append(sub.previous_secret)
    return out


async def _deliver(sub: McpEventSubscription, payload: dict, now: datetime) -> webhooks.DeliveryResult:
    try:
        return await webhooks.post_signed(
            sub.callback_url, payload, secret=_signing_secrets(sub, now),
            msg_id=payload["eventId"],
            extra_headers={"X-MCP-Subscription-Id": sub.subscription_key},
        )
    except webhooks.CallbackRefused as exc:
        # The host passed at subscribe time and doesn't now (e.g. re-pointed
        # at a private address): a failed attempt like any other.
        return webhooks.DeliveryResult(None, b"", exc.reason)


async def _recent_editions(session: AsyncSession, since: datetime) -> list[_Edition]:
    issues = (
        await session.execute(
            select(Issue).where(*_visible_conditions(), Issue.sent_at > since)
            .order_by(Issue.sent_at)
        )
    ).scalars().all()
    if not issues:
        return []
    rows = (
        await session.execute(
            select(Item).where(Item.issue_id.in_([i.id for i in issues]))
            .options(selectinload(Item.source)).order_by(Item.position)
        )
    ).scalars().all()
    by_issue: dict = {i.id: [] for i in issues}
    for it in rows:
        by_issue[it.issue_id].append(it)
    return [_Edition(i, by_issue[i.id], to_utc(i.sent_at)) for i in issues]


@dataclass
class DispatchStats:
    delivered: int = 0
    skipped: int = 0      # topic didn't match
    failed: int = 0       # attempt failed, will retry or gave the edition up
    removed: int = 0      # 410, expiry, or too many failed editions


async def dispatch_once(session: AsyncSession, now: datetime | None = None) -> DispatchStats:
    """One pass, in three steps so no transaction is open across the network:

    1. sweep expired (and, with an allowlist, disallowed) subscriptions, pick
       each due subscription's next edition — a topic miss just advances its
       watermark — and COMMIT;
    2. POST concurrently in per-site lanes (``MCP_EVENTS_SITE_CONCURRENCY``
       each), so one slow or hostile receiver can't hold up another's, under
       a pass deadline (``MCP_EVENTS_PASS_DEADLINE_S``);
    3. record each outcome as it lands — a plain UPDATE/DELETE by id, then a
       commit. A row a concurrent unsubscribe deleted meanwhile matches
       nothing, harmlessly; with ORM objects the flush would raise
       StaleDataError and roll back every delivery in the pass, re-sending
       them all a minute later.
    """
    now = now or _now()
    stats = DispatchStats()
    # synchronize_session=False on every bulk statement here: nothing reads
    # the touched objects afterwards (they're expired at the end), and
    # the default in-Python evaluation of the criterion can't compare
    # SQLite's naive datetimes with an aware ``now``.
    swept = await session.execute(
        delete(McpEventSubscription).where(McpEventSubscription.expires_at <= now)
        .execution_options(synchronize_session=False)
    )
    stats.removed += swept.rowcount or 0
    allowed = config.MCP_EVENTS_CALLBACK_SITES
    if allowed:
        barred = await session.execute(
            delete(McpEventSubscription).where(McpEventSubscription.callback_site.not_in(allowed))
            .execution_options(synchronize_session=False)
        )
        stats.removed += barred.rowcount or 0
    # The usual tick: no edition newer than anyone's watermark — one cheap
    # aggregate and done, however many subscriptions exist.
    floor = now - EVENT_MAX_AGE
    newest = (
        await session.execute(
            select(func.max(Issue.sent_at)).where(*_visible_conditions(), Issue.sent_at > floor)
        )
    ).scalar()
    subs = []
    if newest is not None:
        subs = (
            await session.execute(
                select(McpEventSubscription).where(
                    McpEventSubscription.delivered_through < newest,
                    or_(McpEventSubscription.next_attempt_at.is_(None),
                        McpEventSubscription.next_attempt_at <= now),
                )
            )
        ).scalars().all()
    work: list[tuple[McpEventSubscription, _Edition, dict]] = []
    if subs:
        oldest_mark = min(to_utc(s.delivered_through) for s in subs)
        editions = await _recent_editions(session, max(oldest_mark, floor))
        # A back-off belongs to the oldest edition past the watermark, and an
        # edition past the floor is never sent. So an aged edition a quiet
        # subscription never tried is passed over silently (the watermark moves
        # past it, keeping that invariant true), while one that aged out
        # MID-RETRY (the dispatcher was down for most of EVENT_MAX_AGE) is
        # given up like a sixth failure before anything else happens — else
        # the next edition inherited its attempts and the lost one never
        # counted (2026-11-07 audit, OPS-3).
        stale = [s for s in subs if to_utc(s.delivered_through) < floor]
        aged_editions: list[tuple[datetime, date]] = []
        if stale:
            aged_editions = [
                (to_utc(sent_at), run_date)
                for sent_at, run_date in (await session.execute(
                    select(Issue.sent_at, Issue.run_date).where(
                        *_visible_conditions(),
                        Issue.sent_at > min(to_utc(s.delivered_through) for s in stale),
                        Issue.sent_at <= floor,
                    ).order_by(Issue.sent_at)
                )).all()
            ]
        for sub in subs:
            mark = to_utc(sub.delivered_through)
            aged = [e for e in aged_editions if e[0] > mark]
            if aged and sub.attempts:
                if not await _give_up(session, sub, through=aged[-1][0],
                                      run_date=aged[0][1], status=None,
                                      why="it aged out mid-retry", stats=stats):
                    continue
                mark = to_utc(sub.delivered_through)
            elif aged:
                await _update(session, sub, delivered_through=aged[-1][0])
                mark = aged[-1][0]
            edition = next((e for e in editions if e.sent_at > mark and e.sent_at > floor), None)
            if edition is None:
                continue
            topic = (sub.arguments or {}).get("topic")
            matches = None
            if topic:
                matches = topic_matches(edition, topic)
                if matches is None:
                    await _update(session, sub, delivered_through=edition.sent_at)
                    stats.skipped += 1
                    continue
            work.append((sub, edition, event_payload(sub, edition, matches)))
    await session.commit()

    lanes: dict[str, asyncio.Semaphore] = {}
    started: set = set()

    async def one(sub, payload):
        lane = lanes.setdefault(sub.callback_site,
                                asyncio.Semaphore(config.MCP_EVENTS_SITE_CONCURRENCY))
        async with lane:
            started.add(sub.id)
            return await _deliver(sub, payload, now)

    tasks = {asyncio.ensure_future(one(sub, payload)): (sub, edition)
             for sub, edition, payload in work}
    pending = set(tasks)
    # The pass has a deadline too: lanes keep one site from slowing another
    # WITHIN a pass, but the next pass waits for this one, so a site with
    # thousands of slow receivers would otherwise hold up tomorrow's
    # deliveries for everyone.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + config.MCP_EVENTS_PASS_DEADLINE_S
    try:
        while pending:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            done, pending = await asyncio.wait(
                pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                sub, edition = tasks[task]
                try:
                    result = task.result()
                except Exception:
                    # One delivery's bug must not cost the others their outcome.
                    logger.exception("MCP events: delivery to %s raised", sub.subscription_key)
                    result = webhooks.DeliveryResult(None, b"", "error")
                await _apply_result(session, sub, edition, result, now, stats)
                await session.commit()
        # Past the deadline: a POST still in flight had its chance and counts
        # as a timeout (retried with backoff); one still queued in its lane
        # never started and simply goes out next pass. Snapshot and cancel
        # everything BEFORE recording: each record awaits the DB, and a
        # cancelled task would hand its lane to a queued one meanwhile.
        in_flight = {t for t in pending if tasks[t][0].id in started}
        for task in pending:
            task.cancel()
        for task in in_flight:
            sub, edition = tasks[task]
            await _apply_result(session, sub, edition,
                                webhooks.DeliveryResult(None, b"", "timeout"), now, stats)
        await session.commit()
    finally:
        for task in pending:
            task.cancel()
    # The rows were written behind the ORM's back: drop their stale copies.
    for sub in subs:
        session.expire(sub)
    return stats


async def _update(session: AsyncSession, sub: McpEventSubscription, **values) -> None:
    await session.execute(
        update(McpEventSubscription).where(McpEventSubscription.id == sub.id).values(**values)
        .execution_options(synchronize_session=False)
    )
    # Keep the in-memory copy equal to what was written, without marking it
    # dirty (a flush of it would be the ORM UPDATE this module avoids): a
    # later step of the same pass reads it (OPS-3's give-up, then delivery).
    for key, value in values.items():
        set_committed_value(sub, key, value)


async def _delete(session: AsyncSession, sub: McpEventSubscription) -> None:
    await session.execute(
        delete(McpEventSubscription).where(McpEventSubscription.id == sub.id)
        .execution_options(synchronize_session=False)
    )


async def _apply_result(session, sub, edition, result, now, stats) -> None:
    """Record one delivery's outcome from the values read in step 1 (only the
    dispatcher writes the delivery columns — one web worker, one loop)."""
    status = str(result.status) if result.status is not None else result.error[:32]
    if result.ok:
        await _update(session, sub, last_status=status, delivered_through=edition.sent_at,
                      attempts=0, next_attempt_at=None, failed_editions=0, last_delivered_at=now)
        stats.delivered += 1
        return
    if result.status == 410:
        # The receiver says the subscription is gone for good.
        logger.info("MCP events: %s answered 410 — removing it", sub.subscription_key)
        await _delete(session, sub)
        stats.removed += 1
        return
    stats.failed += 1
    attempts = sub.attempts
    if result.status == 413:
        give_up = True  # never retry a too-large body
    else:
        attempts += 1
        give_up = attempts > len(RETRY_DELAYS_S)
    if not give_up:
        await _update(session, sub, last_status=status, attempts=attempts,
                      next_attempt_at=now + timedelta(seconds=RETRY_DELAYS_S[attempts - 1]))
        return
    await _give_up(session, sub, through=edition.sent_at, run_date=edition.issue.run_date,
                   status=status, why=f"last: {status}", stats=stats)


async def _give_up(session, sub, *, through: datetime, run_date: date, status: str | None,
                   why: str, stats: DispatchStats) -> bool:
    """Count one undelivered edition against ``sub``: move its watermark to
    ``through`` and reset the back-off, or delete it at
    ``MCP_EVENTS_MAX_FAILED_EDITIONS``. False when it was deleted."""
    logger.warning("MCP events: gave up delivering the %s edition to %s (%s)",
                   run_date, sub.subscription_key, why)
    failed = sub.failed_editions + 1
    if failed >= config.MCP_EVENTS_MAX_FAILED_EDITIONS:
        logger.warning("MCP events: removing %s after %d undelivered editions",
                       sub.subscription_key, failed)
        await _delete(session, sub)
        stats.removed += 1
        return False
    values = {"delivered_through": through, "attempts": 0, "next_attempt_at": None,
              "failed_editions": failed}
    if status is not None:
        values["last_status"] = status
    await _update(session, sub, **values)
    return True


async def run_dispatcher(stop: asyncio.Event) -> None:
    """The web process's delivery loop: one ``dispatch_once`` every
    ``MCP_EVENTS_POLL_S`` until ``stop`` is set. Never raises — a failed pass
    is logged and the next one tries again (the watermarks are persisted)."""
    from ai_news.db import session_scope

    logger.info("MCP events dispatcher running (every %ss)", config.MCP_EVENTS_POLL_S)
    last_error = None
    while not stop.is_set():
        try:
            async with session_scope() as session:
                stats = await dispatch_once(session)
            last_error = None
            if stats.delivered or stats.failed or stats.removed:
                logger.info(
                    "MCP events: delivered %d, skipped %d, failed %d, removed %d",
                    stats.delivered, stats.skipped, stats.failed, stats.removed,
                )
        except Exception as exc:
            # The traceback once; an identical failure every pass after that
            # (a missing migration, a DB outage) is one line a minute, not
            # ~1440 tracebacks a day.
            error = f"{type(exc).__name__}: {exc}"[:300]
            if error == last_error:
                logger.error("MCP events dispatch pass failed again: %s", error)
            else:
                logger.exception("MCP events dispatch pass failed")
            last_error = error
        try:
            await asyncio.wait_for(stop.wait(), timeout=config.MCP_EVENTS_POLL_S)
        except asyncio.TimeoutError:
            pass
