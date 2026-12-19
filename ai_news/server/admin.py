"""Ops / admin panel — manual pipeline runs + visibility, registered as the
``admin`` feature.

Why this exists: the daily digest normally only runs on the systemd timer. To
verify a deploy end-to-end (especially on staging) we need to (a) trigger a real
run on demand, (b) send it to *only* the maintainer's address using the real
Mailgun credentials, and (c) see what the pipeline actually produced — the
assembled issue, per-item relevance, and the run's logs.

Auth is a shared-secret token (``AINEWS_ADMIN_TOKEN``). When that env var is
unset the whole admin API returns 503, so a deploy that forgets to set it never
exposes a "send real email" button. A second, read-only token
(``AINEWS_ADMIN_READ_TOKEN``) opens only the look-only routes, with addresses
masked: see "Auth" below.

Single-worker assumption: the run state lives in this process. We run one uvicorn
worker (``python -m server.main``), so that's fine; scaling out would need a
shared store. Concurrent runs are refused (409) — one pipeline run at a time.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import statistics
import uuid
from collections import deque
from datetime import date, datetime, time, timedelta, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.routing import APIRoute
from integuide.privacy import mask_addresses
from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import config
from ai_news.db import get_session, session_scope
from ai_news.anomalies import drain_anomalies, merge_notes
from ai_news.digest import (
    _ordered_items,
    live_edition,
    refresh_issue_columns,
    render_issue_html,
    send_issue,
    try_lock_issue_for_send,
    unsubscribe_url,
)
from ai_news.features import register_feature
# The tips step's own link regex — the retro's raw body scan must find exactly
# the links that step will, or its preview of an unconsumed tip misleads.
from ai_news.llm.provider import _TIP_URL_RE
from ai_news.manifold.detect import format_estimate
from ai_news.models import (
    AuthorNote,
    FundingLead,
    FundingOpportunity,
    Issue,
    IssueStatus,
    Item,
    LlmUsage,
    ManifoldMarket,
    ManifoldSnapshot,
    ManifoldSwing,
    ReviewComment,
    ReviewCommentKind,
    Source,
    Subscriber,
    SubscriberEvent,
    SubscriberList,
    SubscriberStatus,
    TipSubmission,
)
from ai_news import funding, reconfirm, run_state
from ai_news import selection_audit as selection_audit_mod
from ai_news.pipeline import corrections as corrections_mod
from ai_news.pipeline import finalize_due_reviews, run_daily
# The deadline the finalize timers enforce, read back for the Today card:
# re-deriving it here would be a second copy to keep in step.
from ai_news.pipeline.review import _as_aware, _review_deadline
from ai_news.pipeline.run import discard_stale_anomalies, try_lock_pipeline
from server import STATIC_DIR
from server.routes import _deployed_version

logger = logging.getLogger("ai_news.admin")

# Subject marker so a maintainer test send is unmistakable in the inbox and can
# never be confused with the real broadcast.
TEST_SUBJECT_PREFIX = "[staging test] "

# The six run modes — the single source of truth (the request body validates
# against this Literal, so an unknown mode is a clean 422, and the frontend
# agrees by construction).
RunMode = Literal[
    "preview", "run_send_test", "send_test", "send_all", "finalize", "corrections",
]


class RunRequest(BaseModel):
    mode: RunMode
    # Optional test-send target (the two *_test modes only). Defaults to
    # MAINTAINER_EMAIL; an explicit address lets the maintainer send a real
    # digest to a deliverability checker (e.g. a mail-tester.com address)
    # without touching the subscriber list — recipient_override sends to that
    # one address and never marks the issue SENT.
    recipient: str | None = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _utcnow_iso() -> str:
    return _utcnow().isoformat()


def _window_days(start: date, days: int) -> list[str]:
    """The ISO dates of a ``days``-long window opening at ``start``, oldest
    first — the zero-filled x-axis every dense daily series below is built
    over (``/api/analytics`` on UTC days, ``/api/costs`` on editorial days)."""
    return [(start + timedelta(days=i)).isoformat() for i in range(days)]


def _editorial_local(dt: datetime | None) -> datetime | None:
    """A stored instant as an *editorial* (Sydney) wall-clock datetime.

    The review loop is anchored to wall clock end to end — the 06:30 preview
    timer, the ``REVIEW_DEADLINE_LOCAL_TIME`` / ``REVIEW_NO_REPLY_DEADLINE_
    LOCAL_TIME`` floors, the reviewer's own morning — so "what time did this
    happen?" is only answerable in ``EDITORIAL_TZ``; the UTC instants we store
    say nothing to a human reading the panel. A naive value is assumed UTC (a
    SQLite round-trip hands naive datetimes back — see ``sources.base.to_utc``
    for the same normalise-then-convert).
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(config.EDITORIAL_TZ)


def _utc_iso(dt: datetime | None) -> str | None:
    """An (already-localised) instant back as a UTC ISO string, or None."""
    return dt.astimezone(timezone.utc).isoformat() if dt else None


def _hhmm(dt: datetime | None) -> str | None:
    """Local wall-clock ``HH:MM`` (the panel's unit), or None.

    Deliberately not ``review._local_clock``: that one renders the reviewer's
    *email* banner ("8:50am AEST") and takes an aware datetime it built
    itself. This is a dense table column over stored instants.
    """
    return dt.strftime("%H:%M") if dt else None


def _clock(dt: datetime | None, day: date) -> str | None:
    """A stored instant on the editorial wall clock, for one edition's story:
    ``HH:MM`` on the edition's own day, ``YYYY-MM-DD HH:MM`` on any other (a
    held edition's reply or send can land a day late, and a bare clock time
    would then read as this morning's)."""
    local = _editorial_local(dt)
    if local is None:
        return None
    return local.strftime("%H:%M" if local.date() == day else "%Y-%m-%d %H:%M")


def _ops_notes_local(notes, day: date) -> list[dict]:
    """``Issue.ops_notes`` for the panel: the ledger's entries with their
    ``at`` stamp (``anomalies.note_anomaly`` writes "YYYY-MM-DD HH:MM UTC")
    moved onto the editorial clock like every other time the panel shows."""
    out = []
    for n in notes or []:
        if not isinstance(n, dict):
            continue  # a stored legacy value merge_notes passed through
        at = None
        try:
            at = datetime.strptime(str(n.get("at")), "%Y-%m-%d %H:%M UTC").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            pass
        out.append({
            "stage": n.get("stage") or "?",
            "message": n.get("message") or "",
            "count": n.get("count", 1),
            "at_local": _clock(at, day),
        })
    return out


def _minutes_between(start: datetime | None, end: datetime | None) -> int | None:
    """Whole minutes from ``start`` to ``end``; None if either is missing.

    Signed on purpose: a negative gap is real evidence (a reply that landed
    after the send), not something to clamp away.
    """
    if start is None or end is None:
        return None
    return round((end - start).total_seconds() / 60)


def _median_int(values: list[int | None]) -> int | None:
    """Median of the values that exist; None when none do."""
    vals = [v for v in values if v is not None]
    return round(statistics.median(vals)) if vals else None


def _median_clock(times: list[datetime | None]) -> str | None:
    """Median wall-clock time of a set of local datetimes, as ``HH:MM``.

    Median of minutes-past-midnight. Safe because every event this card tracks
    clusters in the local morning — a set straddling midnight would need
    circular statistics, which nothing here does.
    """
    minutes = [t.hour * 60 + t.minute for t in times if t]
    if not minutes:
        return None
    m = round(statistics.median(minutes))
    return f"{m // 60:02d}:{m % 60:02d}"


# --- Auth -------------------------------------------------------------------

# What a presented token opens. FULL (``AINEWS_ADMIN_TOKEN``) opens every
# route. READ (``AINEWS_ADMIN_READ_TOKEN``, 2026-11-20) opens only the routes
# gated by ``require_admin_read``: the look-only ones, so a Claude session or a
# CI job can read costs, counts and the retro/audit exports without holding a
# token that can broadcast to every subscriber. Every other route answers it
# 403, so a new route is closed to it until someone gates it on purpose
# (tests/test_admin_read_token.py walks every admin route for that).
FULL, READ = "full", "read"


def _presented_token(x_admin_token: str | None, authorization: str | None) -> str | None:
    token = x_admin_token
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:]
    # Trim surrounding whitespace from either source (the Bearer path used to do
    # this, the header path didn't). A pasted token routinely picks up leading/
    # trailing whitespace, including a non-breaking space (\xa0); str.strip()
    # drops Unicode whitespace, so a correct token with a stray \xa0 around it
    # still authenticates rather than failing.
    return token.strip() if token else None


def _token_matches(token: str, secret: str | None) -> bool:
    # Compare as bytes, not str: secrets.compare_digest raises TypeError on a
    # str with any non-ASCII char (e.g. an interior \xa0 that strip() can't
    # remove, which survives the browser's latin-1 header encoding). Comparing
    # the UTF-8 bytes is still constant-time but never raises, so a malformed
    # token is a clean 401 rather than a 500.
    return bool(secret) and secrets.compare_digest(
        token.encode("utf-8"), secret.encode("utf-8")
    )


def _admin_access(x_admin_token: str | None, authorization: str | None) -> str:
    """FULL or READ for the presented token (header or Bearer); 503 while the
    admin API is off, 401 for a missing or unknown token."""
    if not config.admin_enabled():
        raise HTTPException(
            status_code=503,
            detail="Admin panel disabled — set AINEWS_ADMIN_TOKEN on the server.",
        )
    if config.admin_tokens_clash():
        # Fail closed: a value handed out as the read token would be the full
        # token, so neither works until they differ.
        raise HTTPException(
            status_code=503,
            detail="Admin API disabled — AINEWS_ADMIN_READ_TOKEN must differ "
            "from AINEWS_ADMIN_TOKEN.",
        )
    token = _presented_token(x_admin_token, authorization)
    if token and _token_matches(token, config.ADMIN_TOKEN):
        return FULL
    if token and _token_matches(token, config.ADMIN_READ_TOKEN):
        return READ
    raise HTTPException(status_code=401, detail="Invalid or missing admin token.")


async def require_admin(
    x_admin_token: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Gate a route on the full token. The read token gets 403: every route
    that sends, changes, or returns subscriber addresses stays here."""
    if _admin_access(x_admin_token, authorization) != FULL:
        raise HTTPException(
            status_code=403,
            detail="The read-only admin token can't use this route; it needs "
            "AINEWS_ADMIN_TOKEN.",
        )


async def require_admin_read(
    request: Request,
    x_admin_token: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    """Gate a look-only route on either token, and return which one it was.

    Only for a GET that changes nothing and whose job is not to list people:
    a response the read token opens has every email address in it masked
    (``_AdminRoute``), but masking is the backstop, not the gate. On a route
    that doesn't mask (another router), it refuses to run at all.
    """
    if not getattr(request.state, "admin_masks_reads", False):
        raise RuntimeError("require_admin_read is only for routes on the admin router")
    access = _admin_access(x_admin_token, authorization)
    request.state.admin_access = access
    return access


def _mask_json(value):
    """``value`` with every address-shaped substring of every string masked."""
    if isinstance(value, str):
        return mask_addresses(value)
    if isinstance(value, list):
        return [_mask_json(v) for v in value]
    if isinstance(value, dict):
        return {mask_addresses(k): _mask_json(v) for k, v in value.items()}
    return value


def _mask_response(response: Response) -> None:
    """Mask the addresses in a finished response's body, in place."""
    body = getattr(response, "body", None)
    if body is None:
        # A streamed or file response has no body to rewrite, so a read-token
        # route must never return one.
        raise RuntimeError("a read-token admin response must carry a body")
    if response.media_type == "application/json":
        masked = json.dumps(
            _mask_json(json.loads(body)),
            ensure_ascii=False, allow_nan=False, separators=(",", ":"),
        ).encode("utf-8")
    else:
        charset = response.charset or "utf-8"
        masked = mask_addresses(body.decode(charset)).encode(charset)
    response.body = masked
    response.headers["content-length"] = str(len(masked))


class _AdminRoute(APIRoute):
    """An admin route whose response, when the read token opened it, has every
    email address masked as the logs mask them (``j***@example.com``).

    The read routes don't list subscribers, but some carry an address in
    passing: the maintainer's own (overview), a review reply's From (Today, an
    issue's detail), a forwarded tip's quoted headers (the retro export). The
    read token is the one more likely to leak, so it never sees one in full.
    """

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            request.state.admin_masks_reads = True
            response = await handler(request)
            if getattr(request.state, "admin_access", None) == READ:
                _mask_response(response)
            return response

        return handle


router = APIRouter(prefix="/admin", route_class=_AdminRoute)


# --- Log capture + run manager ----------------------------------------------


class _LogBuffer(logging.Handler):
    """A bounded in-memory log sink attached only for the duration of a run."""

    def __init__(self, maxlen: int = 600) -> None:
        super().__init__(level=logging.INFO)
        self.lines: deque[str] = deque(maxlen=maxlen)
        self.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"
            )
        )

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - trivial
        try:
            self.lines.append(self.format(record))
        except Exception:
            pass


class RunManager:
    """Serializes manual pipeline runs and captures their logs + summary."""

    # Handlers attached here see every descendant logger's records via
    # propagation: 'ai_news' covers pipeline/digest/sources/db; the email
    # client logs under 'integuide.email'.
    _CAPTURE_LOGGERS = ("ai_news", "integuide.email")

    def __init__(self) -> None:
        self.state = "idle"  # idle | running | done | error
        self.mode: str | None = None
        self.run_id = 0
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.summary: dict | None = None
        self.error: str | None = None
        self._buffer = _LogBuffer()
        self._task: asyncio.Task | None = None

    @property
    def busy(self) -> bool:
        return self.state == "running"

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "mode": self.mode,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "summary": self.summary,
            "error": self.error,
            "logs": list(self._buffer.lines),
        }

    def start(self, action, mode: str) -> int | None:
        """Launch ``action`` (a zero-arg coroutine factory) in the background.

        Returns the new run id, or None if a run is already in progress.

        Serialisation is enforced purely by this method being synchronous:
        there is **no await** between the ``self.busy`` check and setting
        ``self.state = "running"``, so on the single uvicorn event loop two
        requests can't interleave here. This is not thread-safe — the
        single-worker assumption (see the module docstring) is load-bearing.
        """
        if self.busy:
            return None
        self.run_id += 1
        self.state = "running"
        self.mode = mode
        self.started_at = _utcnow_iso()
        self.finished_at = None
        self.summary = None
        self.error = None
        # Fresh buffer per run: even if a future change allowed an overlapping
        # run (e.g. a panel run + the daily timer in one process), they wouldn't
        # clear each other's captured logs.
        self._buffer = _LogBuffer()
        self._task = asyncio.create_task(self._run(action, self.run_id))
        return self.run_id

    async def _run(self, action, rid: int) -> None:
        self._attach()
        try:
            logger.info("Run #%d (%s) started", rid, self.mode)
            result = await action()
            self.summary = result.as_dict() if hasattr(result, "as_dict") else result
            self.state = "done"
            logger.info("Run #%d (%s) finished: %s", rid, self.mode, self.summary)
        except Exception as exc:  # surface, don't crash the worker
            self.error = f"{type(exc).__name__}: {exc}"
            self.state = "error"
            logger.exception("Run #%d (%s) failed", rid, self.mode)
        finally:
            self.finished_at = _utcnow_iso()
            self._detach()

    def _attach(self) -> None:
        for name in self._CAPTURE_LOGGERS:
            logging.getLogger(name).addHandler(self._buffer)

    def _detach(self) -> None:
        for name in self._CAPTURE_LOGGERS:
            logging.getLogger(name).removeHandler(self._buffer)


_manager = RunManager()


# --- Run actions ------------------------------------------------------------


async def _latest_issue(session: AsyncSession) -> Issue | None:
    return (
        await session.execute(
            select(Issue).order_by(
                Issue.run_date.desc(), Issue.created_at.desc()
            )
        )
    ).scalars().first()


async def _broadcast_candidate(session: AsyncSession) -> Issue:
    """The issue send_all would pick, or a RuntimeError saying why not.

    The newest edition day's live review (IN_REVIEW) — or, when that day has
    no live row, its newest assembled issue: the crashed-preview rescue. It
    used to be "the latest issue" in any state (2026-11-07 audit, ISSUE-6):
    a test run's husk created after the day's review, a 0-item issue, or the
    preview's own ASSEMBLED issue mid check-ins. Takes no lock, so the Today
    card can ask it what a send would ship; ``_broadcast_target`` adds the
    pipeline-lock check the real send needs.
    """
    latest = await _latest_issue(session)
    if latest is None:
        raise RuntimeError("No issue assembled yet — run a preview first.")
    live = await live_edition(session, latest.run_date)
    if live is not None and live.status == IssueStatus.SENT:
        # The real broadcast (send_all) must never re-send an already-SENT
        # issue — that would double-email every subscriber and clobber its
        # sent_at/recipient_count. Test sends (recipient_override +
        # mark_sent=False) stay allowed on SENT issues.
        raise RuntimeError(
            f"Latest issue ({latest.run_date.isoformat()}) is already SENT — "
            "refusing to re-broadcast it to all subscribers."
        )
    issue = live or latest
    if issue.status not in (IssueStatus.IN_REVIEW, IssueStatus.ASSEMBLED):
        raise RuntimeError(
            f"The latest issue ({issue.run_date.isoformat()}) is {issue.status}: "
            "nothing assembled to broadcast."
        )
    if not issue.item_count:
        raise RuntimeError(
            f"The {issue.run_date.isoformat()} issue has no items — refusing to "
            "broadcast an empty digest."
        )
    return issue


async def _broadcast_target(session: AsyncSession) -> Issue:
    """``_broadcast_candidate`` for the real send: an ASSEMBLED target also
    needs the pipeline lock free (no run is still writing to it); the lock is
    held to the commit after the broadcast."""
    issue = await _broadcast_candidate(session)
    if issue.status == IssueStatus.ASSEMBLED and not await try_lock_pipeline(session):
        raise RuntimeError(
            "A pipeline run is in progress, and the assembled issue may be its "
            "own, mid check-ins — wait for it to finish, then send."
        )
    return issue


async def _send_latest(
    *, recipient_override: str | None, mark_sent: bool, subject_prefix: str
) -> dict:
    """Send the most recent issue without re-running the pipeline."""
    broadcast = mark_sent and not recipient_override
    # The web process's anomaly ledger is shared with webhooks: start clean,
    # so the drain below carries this send's notes only (2026-11-07 audit,
    # OPS-4 — they used to ride the next panel run's edition, or die).
    discard_stale_anomalies("from before this send")
    async with session_scope() as session:
        if broadcast:
            issue = await _broadcast_target(session)
        else:
            issue = await _latest_issue(session)
            if issue is None:
                raise RuntimeError("No issue assembled yet — run a preview first.")
        if mark_sent and not await try_lock_issue_for_send(session, issue):
            # A finalize is mid-revise on this issue: broadcasting now would
            # ship the pre-revise edition and the revise would then land on
            # the SENT row (2026-11-07 audit, ISSUE-1 review).
            raise RuntimeError(
                f"A finalize is working on issue {issue.run_date.isoformat()} "
                "right now — wait for it, then check whether it went out."
            )
        if mark_sent:
            # Re-read under the lock, as finalize does: a finalize may have
            # committed a revise (or the send) since _latest_issue loaded it.
            await refresh_issue_columns(session, issue)
            if issue.status == IssueStatus.SENT:
                raise RuntimeError(
                    f"Issue {issue.run_date.isoformat()} was sent while this "
                    "request waited — refusing to re-broadcast it."
                )
        was_in_review = issue.status == IssueStatus.IN_REVIEW
        sent = await send_issue(
            session,
            issue,
            recipient_override=recipient_override,
            mark_sent=mark_sent,
            subject_prefix=subject_prefix,
        )
        if issue.status == IssueStatus.SENT:
            # Durable before the author-notes extra below, as in
            # finalize_issue: a failure after delivery must not roll SENT
            # back into a re-broadcast (2026-11-07 audit, ISSUE-5).
            await session.commit()
        if sent > 0 and broadcast and was_in_review:
            # A finalize's revise that this broadcast shipped (it won the send
            # lock between that pass's commit and its re-take) is owed its ack.
            from ai_news.pipeline.review import notify_unapplied_replies, send_owed_ack

            await send_owed_ack(session, issue)
            # A reply pending when this rescue sent, or recorded during its
            # broadcast, shipped unapplied: say so, as finalize does.
            await notify_unapplied_replies(session, issue, when="send_all")
        # Author thank-you notes ride every REAL broadcast (send_all is the
        # manual rescue when finalize couldn't send) — never a test send.
        # SAVEPOINT-guarded, best-effort, like the finalize hook.
        if sent > 0 and broadcast and config.author_notes_enabled():
            try:
                from ai_news.llm import get_provider

                provider = get_provider()
                async with session.begin_nested():
                    from ai_news.pipeline.author_notes import propose_author_notes

                    await propose_author_notes(session, issue, provider)
                # Flush the discovery call's spend now (the finalize hook's
                # rationale): the ops-panel process may not run a pipeline —
                # and drain the ledger — for days.
                from ai_news.llm.usage import flush_llm_usage

                await flush_llm_usage(session, provider)
            except Exception:
                logger.exception("Author-notes step failed after send_all")
        # This send's own notes (a failed card-row sweep, a notes failure)
        # belong to the edition it broadcast; a test send's go to the log.
        if issue.status == IssueStatus.SENT and broadcast:
            notes = drain_anomalies()
            if notes:
                issue.ops_notes = merge_notes(issue.ops_notes, notes)
        else:
            discard_stale_anomalies("from a test send")
        await session.commit()
        return {
            "issue_id": str(issue.id),
            "run_date": issue.run_date.isoformat(),
            "subject": issue.subject,
            "item_count": issue.item_count,
            "sent_to": sent,
        }


def _finalize_blocker(result: dict, *, queued_reply: bool = True) -> str | None:
    """Why one finalize result is not "the edition went out", or None if it
    did. The timers' own reading (``scripts/run_daily._unsent_count``): a
    held edition (-2), an open window or a busy pipeline (-1), a duplicate
    hold; plus an issue another finalize has in hand (0, still in review).

    -2 is two holds, told apart by ``queued_reply`` (does the issue still
    have an unapplied reply?): a failed revise always leaves its reply
    queued; a stub-assembled edition nobody replied to has none
    (``review._hold_unreviewed_stub``)."""
    day = result.get("run_date")
    sent = result.get("sent_to", 0)
    if "skipped" in result:
        return (f"{day}: a second in-review issue for that day was left alone "
                "(a duplicate) — resolve it by hand.")
    if sent == -2 and not queued_reply:
        return (f"{day}: held, NOT sent — the automatic fallback assembled it, "
                "not the editor, and nobody has replied to its preview. Reply "
                "\"send it\" to the preview to send it as it stands (or reply "
                "with changes), or use the send-to-all button, which sends the "
                "newest edition: check the date its confirm names.")
    if sent == -2:
        return (f"{day}: the reply still could not be applied, so the edition was "
                "NOT sent and stays held (the log below has the error). Reply to "
                "the preview again with the request reworded, or send it as it "
                "stands with the send-to-all button, which sends the newest "
                "edition: check the date its confirm names.")
    if sent == -1:
        return (f"{day}: NOT sent — its review window is still open, or a "
                "pipeline run is in progress and the revise is waiting for it "
                "(the log below says which). Try again shortly.")
    if sent == 0 and result.get("status") == str(IssueStatus.IN_REVIEW):
        return (f"{day}: another finalize or send has this edition in hand right "
                "now — wait for it, then check the Today card.")
    return None


async def _finalize_now() -> dict:
    """The panel's "Retry my reply and send": one finalize pass, the call the
    finalize timers make (``scripts/run_daily.py --finalize``).

    Same function, same arguments as the 10:00 primary: no ``force`` (the
    review deadline stands; a queued reply has already pulled it to reply +
    grace) and not a catch-up tick (so a HELD edition is retried, which the
    ticks skip). Every guard is inside ``finalize_issue`` and so applies to
    this caller as to a timer: the per-issue send lock and the re-read under
    it, the pipeline lock before a revise, the commit after the revise, the
    send claim, the commit after the broadcast. The one thing a timer has
    that this does not is the unit's ``flock``, which only serialises timer
    against timer; a manual or panel finalize is kept from double-revising
    or double-sending beside them by the send lock and the claim
    (docs/state-machines.md, "Timer + lock layer", invariant 2). No
    heartbeat ping and no run-state record: those are the timers' own.

    How the run ends (he reads it on a phone, and the wrong reading is a
    second press, or send-to-all over an unreviewed edition):

    - Nothing went out: an error carrying every reason, so there is never a
      green "done" over a held edition.
    - Something went out and the rest is only waiting (an edition whose
      window is still open with no reply queued, the documented
      two-in-review morning): done, with a ``message`` that says which
      edition was sent and which still waits. An open window on an edition
      nobody replied to is not what this button was pressed for.
    - Something went out and an edition with a queued reply is still unsent
      (or a duplicate needs resolving by hand): an error, which LEADS with
      what was sent. Until 2026-11-11 any unsent edition made the whole run
      an error naming only that edition, so a real broadcast read as a
      failure.

    Every commit is already made by then (``finalize_due_reviews`` owns its
    session), so raising undoes nothing.
    """
    # The web process's anomaly ledger is shared with webhooks: start clean,
    # so finalize's drains put this pass's notes on the edition and nothing
    # older (as _send_latest does; 2026-11-07 audit, OPS-4).
    discard_stale_anomalies("from before this finalize")
    # Never the send hold (audio/hold.py): this is the maintainer asking for
    # the send now, and a held pass would keep the panel busy (its one run at
    # a time) for up to the limit, send_all included.
    results = await finalize_due_reviews(may_hold=False)
    if not results:
        raise RuntimeError("Nothing is in review — there is no edition to finalize.")
    queued = await _issues_with_a_queued_reply([r["issue_id"] for r in results])
    judged = [
        (r, _finalize_blocker(r, queued_reply=r["issue_id"] in queued)) for r in results
    ]
    unsent = [(r, why) for r, why in judged if why]
    delivered = [r for r in results if r.get("sent_to", 0) > 0]
    if unsent and not delivered:
        raise RuntimeError(" ".join(why for _, why in unsent))
    lines = [_finalize_sent_line(r) for r, why in judged if not why]
    failures, waiting = [], []
    for r, why in unsent:
        # A held edition with nothing queued (a stub-assembled one nobody
        # replied to) is waiting on him, like an open window: not this
        # button's failure. A held reply is always still queued.
        if "skipped" in r or r["issue_id"] in queued:
            failures.append(why)
        elif r.get("sent_to") == -1:
            # -1 with no reply queued can only be the window: the other -1,
            # a revise waiting out a pipeline run, needs a pending reply.
            waiting.append(
                f"{r.get('run_date')}: still in review, not sent — its review "
                "window is open and no reply is queued for it; the send timers "
                "send it when the window closes."
            )
        else:
            waiting.append(why)
    if failures:
        raise RuntimeError(" ".join([*lines, *failures, *waiting]))
    return {
        "finalized": results,
        # The edition this run sent (the latest, if it sent two), not the
        # latest one it looked at.
        "run_date": (delivered or results)[-1]["run_date"],
        "sent_to": sum(r["sent_to"] for r in delivered),
        "message": " ".join([*lines, *waiting]),
    }


_CORRECTION_OUTCOMES = {
    "applied": "corrected; the archive copy now carries a correction note.",
    "no_change": "read, and nothing was changed (the email to you says why).",
    "retry": "the attempt FAILED; it is retried once, on the first finalize "
             "pass at least 15 minutes from now, or on the next press of this "
             "button.",
    "gave_up": "NOT applied: both attempts failed, and an email to you says so. "
               "Send the correction again to retry.",
    "account": "NOT attempted: the model account rejected the call (its key or "
               "its billing). The request stays queued and no attempt was spent.",
}


async def _apply_corrections_now() -> dict:
    """The panel's "Apply corrections now": one corrections pass, the call
    an idle finalize pass ends with (``corrections.apply_corrections``).

    Its own run mode rather than the finalize button, on purpose: outside
    the timers' hours a finalize also retries a HELD edition and, if that
    works, broadcasts it, which is not what someone fixing yesterday's
    archive copy pressed a button for. This mode cannot send a digest: it
    reads only "Correction:" replies on SENT editions, and changes only
    their archive copies. No heartbeat ping and no run-state record.

    Ends as an error only when nothing was applied (nothing queued, or every
    attempt failed), so a green "done" always means a request was settled.

    The press is the maintainer asking, so this pass differs from a tick's in
    two ways: a request whose first attempt failed is retried now, not
    ``RETRY_INTERVAL_S`` later, and the pass has no ``PASS_BUDGET_S`` (it
    holds no flock, so a slow editor call delays no send).
    """
    results = await corrections_mod.apply_corrections(wait_between_attempts=False)
    if not results:
        raise RuntimeError(
            "No correction request was acted on: none is queued, or another "
            "run has the edition in hand (try again shortly)."
        )
    lines = [f"{r['run_date']}: {_CORRECTION_OUTCOMES[r['outcome']]}" for r in results]
    if all(r["outcome"] in ("retry", "gave_up", "account") for r in results):
        raise RuntimeError(" ".join(lines))
    return {
        "corrections": results,
        "run_date": results[-1]["run_date"],
        "message": " ".join(lines),
    }


def _finalize_sent_line(result: dict) -> str:
    """One finalize result that is not a blocker, in words."""
    day, sent = result.get("run_date"), result.get("sent_to", 0)
    if sent > 0:
        return f"{day}: sent to {sent} subscriber{'' if sent == 1 else 's'}."
    if "expired" in result:
        # review.expire_superseded_hold: a hold nobody released, ended because
        # a newer edition has gone out.
        return (f"{day}: expired unsent ({result['expired']}). It was held and "
                "never released; its stories went back to the candidate pool "
                "and an email to you says so.")
    # finalize_issue's 0 on an edition no longer in review: another finalize
    # or send got there first, or the list has nobody on it.
    return (f"{day}: nothing delivered by this run (already sent by another "
            "finalize or send, or there are no active subscribers).")


async def _issues_with_a_queued_reply(issue_ids: list[str]) -> set[str]:
    """Which of these issues (ids as the finalize results carry them) still
    have an unprocessed reply on the preview channel. Read after the pass, on
    its own session: the pass has committed and closed its own."""
    if not issue_ids:
        return set()
    async with session_scope() as session:
        rows = await session.execute(
            select(ReviewComment.issue_id).where(
                ReviewComment.issue_id.in_([uuid.UUID(i) for i in issue_ids]),
                ReviewComment.processed.is_(False),
                ReviewComment.kind == str(ReviewCommentKind.REVIEW),
            ).distinct()
        )
        return {str(i) for (i,) in rows}


def _build_action(mode: RunMode, recipient: str | None = None):
    """Map a run mode to a zero-arg coroutine factory.

    ``recipient`` (test modes only) targets the test send at an explicit
    address instead of MAINTAINER_EMAIL — validated by the endpoint before it
    gets here.
    """
    if mode == "preview":
        # Full ingest+score+assemble, no send. Produces today's issue to review.
        return lambda: run_daily(send=False, dry_run=False)
    if mode == "run_send_test":
        # One-shot: run the pipeline AND send the result to one address only.
        return lambda: run_daily(
            send=True,
            recipient_override=recipient or config.MAINTAINER_EMAIL,
            mark_sent=False,
            subject_prefix=TEST_SUBJECT_PREFIX,
        )
    if mode == "send_test":
        # Send the already-assembled latest issue to one address only.
        return lambda: _send_latest(
            recipient_override=recipient or config.MAINTAINER_EMAIL,
            mark_sent=False,
            subject_prefix=TEST_SUBJECT_PREFIX,
        )
    if mode == "send_all":
        # Broadcast the latest issue to all active subscribers (marks it SENT).
        return lambda: _send_latest(
            recipient_override=None, mark_sent=True, subject_prefix=""
        )
    if mode == "finalize":
        # Apply the queued replies and send, as the finalize timers would.
        return _finalize_now
    if mode == "corrections":
        # Apply the queued corrections to sent editions. Sends nothing.
        return _apply_corrections_now
    # Unreachable: the RunMode Literal validates the body before we get here.
    raise HTTPException(status_code=400, detail=f"Unknown run mode: {mode!r}")


# --- Endpoints --------------------------------------------------------------


@router.get("/", response_class=HTMLResponse)
@router.get("", response_class=HTMLResponse)
async def admin_page():
    # The page shell is public; every data/action call below requires the token.
    return FileResponse(f"{STATIC_DIR}/admin.html")


async def _scalar(session: AsyncSession, stmt) -> int:
    return int((await session.execute(stmt)).scalar() or 0)


def _swing_label(s: ManifoldSwing) -> str:
    """Human-readable move for a swing row — numeric swings carry an expected
    VALUE in prob_before/after (so ``delta`` is a value diff, not points); a
    milestone row marks a first crossing into a confidence band."""
    direction = "rose" if s.delta > 0 else "fell"
    if s.kind == "numeric":
        return (f"expected value {direction} "
                f"{format_estimate(s.prob_before)}→{format_estimate(s.prob_after)}")
    if s.kind == "milestone":
        # Band side from the move's sign: a high crossing requires before < high
        # (so delta > 0), a low crossing before > low (delta < 0) — see detect_milestones.
        band = (
            f"above {round(config.MANIFOLD_MILESTONE_HIGH * 100)}%" if s.delta > 0
            else f"below {round(config.MANIFOLD_MILESTONE_LOW * 100)}%"
        )
        return f"reached {round(s.prob_after * 100)}% (first time {band})"
    if s.kind == "entrant":
        # A brand-new MC answer has no prior odds to move from (prob_before is
        # 0.0 by construction) — "rose N pts" would misread its arrival.
        return f"new contender at {round(s.prob_after * 100)}%"
    return f"{direction} {round(abs(s.delta) * 100)} pts"


async def _manifold_overview(session: AsyncSession) -> dict:
    """Counts + the latest swings for the Manifold monitor (admin visibility)."""
    tracked = await _scalar(
        session,
        select(func.count()).select_from(ManifoldMarket).where(
            ManifoldMarket.tracked.is_(True)
        ),
    )
    featured = await _scalar(
        session,
        select(func.count()).select_from(ManifoldMarket).where(
            ManifoldMarket.featured.is_(True)
        ),
    )
    snapshots = await _scalar(session, select(func.count()).select_from(ManifoldSnapshot))
    # Swing run_dates are editorial-calendar days; compare on the same calendar.
    cutoff = config.editorial_today() - timedelta(days=7)
    recent_swings = await _scalar(
        session,
        select(func.count()).select_from(ManifoldSwing).where(
            ManifoldSwing.run_date >= cutoff
        ),
    )
    last_poll = (
        await session.execute(select(func.max(ManifoldMarket.last_polled_at)))
    ).scalar()
    latest_swings = (
        await session.execute(
            select(ManifoldSwing)
            .order_by(ManifoldSwing.run_date.desc(), ManifoldSwing.created_at.desc())
            .limit(8)
        )
    ).scalars().all()
    return {
        "enabled": config.manifold_enabled(),
        "tracked_markets": tracked,
        "featured_markets": featured,
        "snapshots": snapshots,
        "recent_swings": recent_swings,
        "last_poll": last_poll.isoformat() if last_poll else None,
        "latest_swings": [
            {
                "run_date": s.run_date.isoformat(),
                "answer_text": s.answer_text,
                "label": _swing_label(s),
                "reason": s.reason,
            }
            for s in latest_swings
        ],
    }


@router.get("/api/access")
async def access(level: str = Depends(require_admin_read)):
    """Which token was presented: ``{"access": "full"}`` or ``{"access":
    "read"}``. A session handed a token as the read-only one asks this before
    keeping it, and refuses a "full" answer. It reads nothing else."""
    return {"access": level}


@router.get("/api/overview")
async def overview(
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    active_subs = await _scalar(
        session,
        select(func.count()).select_from(Subscriber).where(
            Subscriber.status == SubscriberStatus.ACTIVE,
            Subscriber.list_key == SubscriberList.DIGEST,
        ),
    )
    raw_subs = await _scalar(
        session,
        select(func.count()).select_from(Subscriber).where(
            Subscriber.status == SubscriberStatus.ACTIVE,
            Subscriber.list_key == SubscriberList.RAW,
        ),
    )
    total_subs = await _scalar(session, select(func.count()).select_from(Subscriber))
    enabled_sources = await _scalar(
        session,
        select(func.count()).select_from(Source).where(Source.enabled.is_(True)),
    )
    total_sources = await _scalar(session, select(func.count()).select_from(Source))
    total_issues = await _scalar(session, select(func.count()).select_from(Issue))
    sent_issues = await _scalar(
        session,
        select(func.count()).select_from(Issue).where(Issue.status == IssueStatus.SENT),
    )

    latest = await _latest_issue(session)
    latest_d = (
        {
            "id": str(latest.id),
            "run_date": latest.run_date.isoformat(),
            "status": latest.status,
            "subject": latest.subject,
            "item_count": latest.item_count,
            "recipient_count": latest.recipient_count,
            "sent_at": latest.sent_at.isoformat() if latest.sent_at else None,
        }
        if latest
        else None
    )

    mg_domain = os.getenv("MAILGUN_DOMAIN")
    from_address = os.getenv("MAILGUN_FROM_ADDRESS") or (
        f"noreply@{mg_domain}" if mg_domain else None
    )

    manifold = await _manifold_overview(session)

    return {
        "env": {
            "environment": config.ENVIRONMENT,
            "db": "sqlite" if config.is_sqlite() else "postgres",
            "llm": "claude" if config.has_llm() else "stub",
            "mailgun": "configured" if config.has_mailgun() else "log-only",
            "mailgun_domain": mg_domain,
            "from_address": from_address,
            "maintainer_email": config.MAINTAINER_EMAIL or None,
            # Where contact-form messages go, and where a reader's reply to an
            # edition goes (the digest's Reply-To): masked for the read token.
            "contact_email": config.CONTACT_EMAIL or None,
            "digest_reply_to": config.DIGEST_REPLY_TO or None,
            "app_base_url": config.APP_BASE_URL,
            # The model that actually runs: GPT-6 Luna when its key and id are
            # set (the Claude model is then its per-call fallback).
            "scoring_model": (config.openrouter_live(config.SCORING_OPENROUTER_MODEL)
                              or config.SCORING_MODEL),
            "scout_model": (config.openrouter_live(config.SCOUT_OPENROUTER_MODEL)
                            or config.SEARCH_MODEL),
            "assembly_model": config.ASSEMBLY_MODEL,
            "relevance_threshold": config.RELEVANCE_THRESHOLD,
            "issue_target_items": config.ISSUE_TARGET_ITEMS,
            "issue_min_items": config.ISSUE_MIN_ITEMS,
            "issue_max_items": config.ISSUE_MAX_ITEMS,
            "manifold": "on" if config.manifold_enabled() else "off",
        },
        "manifold": manifold,
        "counts": {
            "active_subscribers": active_subs,
            "raw_feed_subscribers": raw_subs,
            "total_subscribers": total_subs,
            "enabled_sources": enabled_sources,
            "total_sources": total_sources,
            "total_issues": total_issues,
            "sent_issues": sent_issues,
        },
        "latest_issue": latest_d,
        "run": _manager.snapshot(),
    }


# Why a held edition is held. The failed pass files a ``revise`` anomaly
# naming the kind of failure and whether it was tried twice
# (``review._revise_with_one_retry``), which the card shows
# with the rest of the operational notes; the full error text is only in the
# alert email (``review._alert_revise_failure``), since a note must be our own
# words and the error can quote the model.
# How either hold ends when nobody answers (review.expire_superseded_hold).
_HELD_EXPIRES = (
    "If nothing releases it, it expires unsent once a later edition has gone "
    "out: its stories go back to the candidate pool and you are emailed."
)
_HELD_WHY = (
    "The editor pass could not apply the queued reply, so the edition was not "
    "sent. The operational notes below name the kind of failure; the full "
    "error is in the \"Couldn't apply your reply\" email sent at that time. "
    "Catch-up ticks skip a held edition; the daily primary "
    "finalize retries it, and a new reply re-arms the retry straight away. "
    + _HELD_EXPIRES
)
# The other hold on the same latch (``review._hold_unreviewed_stub``): held
# with NO reply queued. A failed revise always has its reply queued, and a
# reply to a stub hold clears the latch as it lands, so the queue tells the
# two apart.
_HELD_WHY_STUB = (
    "The automatic fallback assembled this edition (the editor's assembly "
    "call failed) and nobody replied to its preview, so it was held instead "
    "of sent. Reply \"send it\" to the preview or to the HELD email to send "
    "it as it stands, or reply with changes for the editor; the send-to-all "
    "button also sends it as it stands while it is the newest edition (its "
    "confirm names the date). Nothing sends it while it waits: "
    "catch-up ticks skip a held edition and the daily primary finalize only "
    "reports it unsent. " + _HELD_EXPIRES
)
# How long an edition that expired unsent stays on the Today card.
_EXPIRED_SHOWN_DAYS = 7


async def _review_state(session: AsyncSession, issue: Issue, *, now: datetime) -> dict:
    """Where one edition stands in the review loop, on the editorial clock.

    The Today card's payload (and the issue detail pane's): status, when the
    preview went out, the send deadline as a catch-up tick's ``finalize_issue``
    computes it,
    every reply on the preview channel with its text and whether it was
    applied, the held latch, the run's anomaly ledger and the editor's note.
    Read-only: it takes no lock and changes nothing. Also the corrections
    made since the send, and each correction request's fate.
    """
    day = issue.run_date
    comments = (
        await session.execute(
            select(ReviewComment)
            .where(ReviewComment.issue_id == issue.id)
            .order_by(ReviewComment.created_at)
        )
    ).scalars().all()
    in_review = issue.status == IssueStatus.IN_REVIEW
    # The reply state finalize_issue reads: the latest comment of ANY kind
    # (it has no kind filter there either), None on a silent morning.
    last_reply_at = max(
        (t for t in (_as_aware(c.created_at) for c in comments) if t), default=None
    )
    anchor = _as_aware(issue.review_sent_at)
    deadline = None
    if in_review and anchor is not None:
        # The catch-up ticks' rule (grace_may_extend, the default): they are
        # what sends a replied edition. The 10:00 primary keeps the min rule,
        # so for a reply in the two minutes before 10:00 the card shows a
        # minute or two past the 10:00 send.
        deadline = _review_deadline(
            anchor, has_reply=last_reply_at is not None, last_reply_at=last_reply_at
        )
    replies = []
    for c in comments:
        # The preview channel only: a retro reply (to the post-send editor's
        # note) is feedback for the weekly retro, never an edit to an edition.
        if c.kind != str(ReviewCommentKind.REVIEW):
            continue
        replies.append({
            "at": _utc_iso(_as_aware(c.created_at)),
            "at_local": _clock(c.created_at, day),
            "sender": c.sender,
            # queued: the next due finalize applies it. not_applied: the
            # edition left review without it (a late reply, or a send-all
            # that shipped over it).
            "state": (
                "applied" if c.processed
                else "queued" if in_review else "not_applied"
            ),
            "body": c.body or "",
        })
    held = in_review and issue.revise_alert_sent_at is not None
    queued = sum(1 for r in replies if r["state"] == "queued")
    sent_at = _as_aware(issue.sent_at)
    # Corrections made after the send (pipeline/corrections.py): what readers
    # are shown, and every "Correction:" request with what became of it.
    applied = [c for c in issue.corrections or [] if isinstance(c, dict)]
    applied_requests = {c.get("request_id") for c in applied}
    correction_requests = [
        {
            "at": _utc_iso(_as_aware(c.created_at)),
            "at_local": _clock(c.created_at, day),
            "sender": c.sender,
            # queued: the next corrections pass reads it. not_applied: read
            # and declined, or given up on after its attempts.
            "state": (
                "queued" if not c.processed
                else "applied" if str(c.id) in applied_requests else "not_applied"
            ),
            "attempts": c.attempts,
            "body": c.body or "",
        }
        for c in comments if c.kind == str(ReviewCommentKind.CORRECTION)
    ]
    return {
        "id": str(issue.id),
        "run_date": day.isoformat(),
        "status": issue.status,
        "subject": issue.subject,
        "item_count": issue.item_count,
        "preview_sent_at": _utc_iso(anchor),
        "preview_local": _clock(anchor, day),
        # None unless the edition is in review: nothing is waiting to send.
        "deadline_at": _utc_iso(deadline),
        "deadline_local": _clock(deadline, day),
        "deadline_passed": bool(deadline and now >= deadline),
        "has_reply": last_reply_at is not None,
        "held": held,
        "held_since": _utc_iso(_as_aware(issue.revise_alert_sent_at)) if held else None,
        "held_since_local": _clock(issue.revise_alert_sent_at, day) if held else None,
        "held_why": (_HELD_WHY if queued else _HELD_WHY_STUB) if held else None,
        "replies": replies,
        "replies_queued": queued,
        "replies_applied": sum(1 for r in replies if r["state"] == "applied"),
        "replies_not_applied": sum(1 for r in replies if r["state"] == "not_applied"),
        "revise_note": issue.revise_note,
        "corrections": [
            {"date": c.get("date"), "at": c.get("at"), "note": c.get("note") or "",
             "changes": len(c.get("changes") or [])}
            for c in applied
        ],
        "correction_requests": correction_requests,
        "corrections_queued": sum(1 for r in correction_requests if r["state"] == "queued"),
        "ops_notes": _ops_notes_local(issue.ops_notes, day),
        "sent_at": _utc_iso(sent_at),
        "sent_local": _clock(sent_at, day),
        "recipient_count": issue.recipient_count if sent_at else None,
    }


async def _send_all_preview(session: AsyncSession) -> dict:
    """What "send to all" would ship if pressed now: the issue, and how many
    queued replies it would send over — the count ``notify_unapplied_replies``
    reports to the reviewer AFTER the broadcast, here in time for the confirm
    to say so before it. ``refused`` carries the reason a send would be
    turned away (the pipeline-lock check is the send's own, not made here)."""
    try:
        issue = await _broadcast_candidate(session)
    except RuntimeError as exc:
        return {"refused": str(exc)}
    queued = await _scalar(
        session,
        select(func.count()).select_from(ReviewComment).where(
            ReviewComment.issue_id == issue.id,
            ReviewComment.processed.is_(False),
            ReviewComment.kind == str(ReviewCommentKind.REVIEW),
        ),
    )
    return {
        "issue_id": str(issue.id),
        "run_date": issue.run_date.isoformat(),
        "status": issue.status,
        "subject": issue.subject,
        "queued_replies": queued,
    }


@router.get("/api/today")
async def today(
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Today's edition (``config.editorial_today()``) and where it stands.

    The panel's first card: on the morning something has gone wrong this is
    the question, and it used to take the journal, the DB and the inbox to
    answer. ``edition`` is the day's live row (IN_REVIEW or SENT) or None;
    ``unreviewed`` names an assembled issue that never reached review, so
    "no edition" can be told apart from "a run is mid-flight or crashed";
    ``other_in_review`` lists another day's edition still waiting (a held
    one left over from yesterday), which the finalize timers also act on;
    ``expired`` lists the editions of the last ``_EXPIRED_SHOWN_DAYS`` days
    that were held, never released, and ended unsent when a newer edition
    went out (``review.expire_superseded_hold``), newest first;
    ``send_all`` says what the broadcast button would ship right now;
    ``corrections_pending`` lists the sent editions with a "Correction:"
    request still queued (what "Apply corrections now" would act on).
    """
    now = _utcnow()
    day = config.editorial_today(now)
    edition = await live_edition(session, day)
    unreviewed = None
    if edition is None:
        husk = (
            await session.execute(
                select(Issue)
                .where(
                    Issue.run_date == day,
                    Issue.status.in_([IssueStatus.DRAFT, IssueStatus.ASSEMBLED]),
                )
                .order_by(Issue.created_at.desc())
            )
        ).scalars().first()
        if husk is not None:
            unreviewed = {
                "id": str(husk.id),
                "status": husk.status,
                "subject": husk.subject,
                "item_count": husk.item_count,
                "created_local": _clock(husk.created_at, day),
            }
    others = (
        await session.execute(
            select(Issue)
            .where(Issue.status == IssueStatus.IN_REVIEW, Issue.run_date != day)
            .order_by(Issue.run_date, Issue.created_at)
        )
    ).scalars().all()
    expired = (
        await session.execute(
            select(Issue)
            .where(
                Issue.status == IssueStatus.EXPIRED,
                Issue.run_date >= day - timedelta(days=_EXPIRED_SHOWN_DAYS),
            )
            .order_by(Issue.run_date.desc(), Issue.created_at.desc())
        )
    ).scalars().all()
    # Correction requests still queued, on ANY sent edition: the card is about
    # today's, and a correction is usually to an older one.
    queued: dict = {}
    for _comment_id, issue_id in await corrections_mod.pending_corrections(session):
        queued[issue_id] = queued.get(issue_id, 0) + 1
    queued_runs = dict((
        await session.execute(select(Issue.id, Issue.run_date).where(Issue.id.in_(list(queued))))
    ).all()) if queued else {}
    return {
        "run_date": day.isoformat(),
        "timezone": config.EDITORIAL_TIMEZONE,
        "now_local": _hhmm(_editorial_local(now)),
        "corrections_pending": [
            {"issue_id": str(issue_id), "run_date": queued_runs[issue_id].isoformat(), "count": n}
            for issue_id, n in queued.items() if issue_id in queued_runs
        ],
        "edition": await _review_state(session, edition, now=now) if edition else None,
        "unreviewed": unreviewed,
        "other_in_review": [await _review_state(session, i, now=now) for i in others],
        "expired": [await _review_state(session, i, now=now) for i in expired],
        "send_all": await _send_all_preview(session),
    }


_ANALYTICS_EVENTS = (
    "subscribed",
    "resubscribed",
    "unsubscribed",
    "bounced",
    "complained",
)


@router.get("/api/analytics")
async def analytics(
    days: int = 30,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Subscriber growth / churn / deliverability from the SubscriberEvent log.

    Aggregated in Python (portable across SQLite + Postgres, and the event log is
    small at our scale); move to SQL grouping if it ever grows large.
    """
    days = max(1, min(days, 365))
    now = datetime.now(timezone.utc)
    # Window = `days` calendar days ending today (UTC). Anchor the query cutoff to
    # the START of that window (midnight of its first day) so the headline totals
    # and the daily series cover exactly the same span and reconcile (sum of the
    # series' net == totals.net).
    start_date = (now - timedelta(days=days - 1)).date()
    cutoff = datetime.combine(start_date, time.min, tzinfo=timezone.utc)

    active_subs = await _scalar(
        session,
        select(func.count()).select_from(Subscriber).where(
            Subscriber.status == SubscriberStatus.ACTIVE,
            Subscriber.list_key == SubscriberList.DIGEST,
        ),
    )
    raw_subs = await _scalar(
        session,
        select(func.count()).select_from(Subscriber).where(
            Subscriber.status == SubscriberStatus.ACTIVE,
            Subscriber.list_key == SubscriberList.RAW,
        ),
    )
    total_subs = await _scalar(session, select(func.count()).select_from(Subscriber))

    rows = (
        await session.execute(
            select(
                SubscriberEvent.event,
                SubscriberEvent.source,
                SubscriberEvent.created_at,
            ).where(SubscriberEvent.created_at >= cutoff)
        )
    ).all()

    zero = {e: 0 for e in _ANALYTICS_EVENTS}
    totals = dict(zero)
    by_day: dict[str, dict] = {}
    signups_by_source: dict[str, int] = {}
    for event, source, created in rows:
        if event not in totals:
            continue
        totals[event] += 1
        if created is None:
            continue
        if created.tzinfo is None:  # SQLite hands back naive UTC
            created = created.replace(tzinfo=timezone.utc)
        day = created.date().isoformat()
        bucket = by_day.setdefault(day, dict(zero))
        bucket[event] += 1
        if event in ("subscribed", "resubscribed"):
            key = source or "web"
            signups_by_source[key] = signups_by_source.get(key, 0) + 1

    # Dense daily series across the window (zero-filled), oldest → newest. `zero`
    # is reused read-only here — `**b` copies it, the loop never mutates b.
    series = []
    for day in _window_days(start_date, days):
        b = by_day.get(day, zero)
        gained = b["subscribed"] + b["resubscribed"]
        lost = b["unsubscribed"] + b["bounced"] + b["complained"]
        series.append({"date": day, **b, "net": gained - lost})

    gained = totals["subscribed"] + totals["resubscribed"]
    lost = totals["unsubscribed"] + totals["bounced"] + totals["complained"]
    return {
        "window_days": days,
        "active_subscribers": active_subs,
        "raw_feed_subscribers": raw_subs,
        "total_subscribers": total_subs,
        "totals": {**totals, "gained": gained, "lost": lost, "net": gained - lost},
        "deliverability": {
            "bounced": totals["bounced"],
            "complained": totals["complained"],
        },
        "signups_by_source": [
            {"source": s, "count": c}
            for s, c in sorted(signups_by_source.items(), key=lambda kv: -kv[1])
        ],
        "series": series,
    }


_DEPARTURE_EVENTS = ("unsubscribed", "bounced", "complained")

# Mailbox providers whose domain says nothing about WHO the person is. Any other
# domain (an employer, a department, a personal vanity domain) is reported as
# "other" — the churn report is posted to a GitHub issue.
_PUBLIC_EMAIL_DOMAINS = frozenset({
    "gmail.com", "outlook.com", "hotmail.com", "yahoo.com", "icloud.com",
    "proton.me", "protonmail.com",
})

# (label, exclusive upper bound in days); the last bucket is open-ended.
_TENURE_BUCKETS = (("<1d", 1), ("1-7d", 8), ("8-30d", 31), ("31-90d", 91), (">90d", None))


def _tenure_bucket(days: int) -> str:
    for label, upper in _TENURE_BUCKETS:
        if upper is None or days < upper:
            return label
    return _TENURE_BUCKETS[-1][0]


# Pseudonym key: derived from SECRET_KEY (domain-separated, as antispam's), so
# the report's ids are stable week over week yet an unkeyed sha256 of a
# guessed address can't confirm "did bob@acme.com churn this week" from an
# issue's text. Unset SECRET_KEY (dev) → a per-process key; ids still hold
# within one report.
_PSEUDONYM_KEY: bytes = hmac.new(
    (config.SECRET_KEY or secrets.token_urlsafe(32)).encode("utf-8"),
    b"ai-news-churn-pseudonym-v1",
    hashlib.sha256,
).digest()


def _email_pseudonym(email_normalized: str | None) -> str:
    """First 8 hex chars of HMAC(normalized email): stable week over week, so
    a repeat departure of the same address is recognisable without naming it,
    and keyed, so the id is not a confirmation oracle for a guessed address."""
    if not email_normalized:
        return "unknown"
    return hmac.new(
        _PSEUDONYM_KEY, email_normalized.encode("utf-8"), hashlib.sha256
    ).hexdigest()[:8]


def _email_domain_bucket(email_normalized: str | None) -> str:
    domain = (email_normalized or "").rpartition("@")[2].lower()
    return domain if domain in _PUBLIC_EMAIL_DOMAINS else "other"


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is not None and dt.tzinfo is None:  # SQLite hands back naive UTC
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _signup_utm(meta: dict | None) -> dict:
    """The compact attribution of a signup event: its ``utm_*`` keys + referrer."""
    meta = meta or {}
    out = {k: v for k, v in (meta.get("utm") or {}).items() if k.startswith("utm_")}
    if meta.get("referrer"):
        out["referrer"] = meta["referrer"]
    return out


@router.get("/api/churn")
async def churn(
    days: int = 7,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """One row per departure (unsubscribe / bounce / complaint) in the window,
    with tenure and signup attribution — the weekly "who is leaving, and why?"
    audit behind ``scripts/churn_report.py``. ``delivery_expired`` lists the
    messages Mailgun stopped retrying, whose readers were kept.

    Emails are NEVER in the response: the report lands in a GitHub issue, so a
    row carries an 8-hex keyed-HMAC pseudonym and a bucketed domain instead.
    Window + aggregation conventions match ``/api/analytics``.
    """
    days = max(1, min(days, 365))
    start_date = (datetime.now(timezone.utc) - timedelta(days=days - 1)).date()
    cutoff = datetime.combine(start_date, time.min, tzinfo=timezone.utc)

    active_subs = await _scalar(
        session,
        select(func.count()).select_from(Subscriber).where(
            Subscriber.status == SubscriberStatus.ACTIVE,
            Subscriber.list_key == SubscriberList.DIGEST,
        ),
    )
    events = (
        await session.execute(
            select(SubscriberEvent)
            .where(SubscriberEvent.created_at >= cutoff)
            .order_by(SubscriberEvent.created_at.desc())
        )
    ).scalars().all()
    departures = [e for e in events if e.event in _DEPARTURE_EVENTS]
    resubscribed = sum(1 for e in events if e.event == "resubscribed")
    # Messages Mailgun stopped retrying ("old", code 602). The reader stayed,
    # so these are not departures; they are listed beside them because a run
    # of them is how a receiver throttling us shows up.
    expired = [e for e in events if e.event == "delivery_expired"]

    sub_ids = {
        e.subscriber_id for e in (*departures, *expired) if e.subscriber_id is not None
    }
    subs: dict = {}
    signups: dict = {}  # subscriber_id -> most recent subscribed/resubscribed event
    if sub_ids:
        subs = {
            s.id: s
            for s in (
                await session.execute(select(Subscriber).where(Subscriber.id.in_(sub_ids)))
            ).scalars().all()
        }
        signup_rows = (
            await session.execute(
                select(SubscriberEvent)
                .where(
                    SubscriberEvent.subscriber_id.in_(sub_ids),
                    SubscriberEvent.event.in_(("subscribed", "resubscribed")),
                )
                .order_by(SubscriberEvent.created_at.desc())
            )
        ).scalars().all()
        for ev in signup_rows:
            signups.setdefault(ev.subscriber_id, ev)

    departed = []
    for ev in departures:
        sub = subs.get(ev.subscriber_id)
        meta = ev.meta or {}
        # An unmatched deliverability event (no subscriber row) keeps its address
        # only in meta — pseudonymise that the same way, and never echo it.
        email = sub.email_normalized if sub else meta.get("email")
        left_at = _as_utc(ev.created_at)
        signed_up = _as_utc(sub.confirmed_at or sub.created_at) if sub else None
        tenure = (
            max(0, (left_at - signed_up).days)
            if left_at is not None and signed_up is not None
            else None
        )
        reason = None
        if ev.event in ("bounced", "complained"):
            parts = [str(meta[k]) for k in ("severity", "reason") if meta.get(k)]
            # The SMTP code + enhanced status the webhook kept ("550 5.1.1"):
            # a dead mailbox, a full one and a policy rejection read apart.
            smtp = " ".join(str(meta[k]) for k in ("code", "enhanced") if meta.get(k))
            if smtp:
                parts.append(f"SMTP {smtp}")
            # A run of expired deliveries is what suppressed this address
            # (review_routes._is_expired_delivery), not one refusal.
            if meta.get("expired_days"):
                parts.append(f"expired on {meta['expired_days']} days")
            reason = ": ".join(parts) or None
        departed.append({
            "id": _email_pseudonym(email),
            "event": ev.event,
            "source": ev.source,
            "list": sub.list_key if sub else None,
            "signed_up_at": signed_up.isoformat() if signed_up else None,
            "left_at": left_at.isoformat() if left_at else None,
            "tenure_days": tenure,
            "signup_source": sub.signup_source if sub else None,
            "signup_utm": _signup_utm(signups[sub.id].meta) if sub and sub.id in signups else {},
            "reason": reason,
            "email_domain": _email_domain_bucket(email),
        })

    delivery_expired = []
    for ev in expired:
        sub = subs.get(ev.subscriber_id)
        email = sub.email_normalized if sub else (ev.meta or {}).get("email")
        at = _as_utc(ev.created_at)
        delivery_expired.append({
            "id": _email_pseudonym(email),
            "at": at.isoformat() if at else None,
            "list": sub.list_key if sub else None,
            "still_active": bool(sub and sub.status == SubscriberStatus.ACTIVE),
            "email_domain": _email_domain_bucket(email),
        })

    def _count(key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in departed:
            k = row[key] or "unknown"
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    tenures = [r["tenure_days"] for r in departed if r["tenure_days"] is not None]
    tenure_buckets = {label: 0 for label, _ in _TENURE_BUCKETS}
    for t in tenures:
        tenure_buckets[_tenure_bucket(t)] += 1

    return {
        "window_days": days,
        "active_subscribers": active_subs,
        "departed": departed,
        "delivery_expired": delivery_expired,
        "summary": {
            "departed": len(departed),
            "by_event": {e: sum(1 for r in departed if r["event"] == e) for e in _DEPARTURE_EVENTS},
            "by_list": _count("list"),
            "by_source": _count("source"),
            "tenure_buckets": tenure_buckets,
            "median_tenure_days": statistics.median(tenures) if tenures else None,
            "resubscribed_in_window": resubscribed,
            "active_subscribers": active_subs,
        },
    }


@router.get("/api/reconfirmation")
async def reconfirmation(
    start: date | None = Query(None, alias="from"),
    end: date | None = Query(None, alias="to"),
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Where the reconfirmation stands (``ai_news/reconfirm.py``), as counts
    and dates only: the active lists now, the reconfirmations still pending
    and the day each can last be clicked, and the digest list's size once
    they lapse. With ``from`` and ``to`` (UTC dates, ``to`` exclusive, as
    ``scripts/reconfirm_subscribers.py`` takes them; the July 2026 wave is
    ``from=2026-07-15&to=2026-07-25``), also how that cohort's memberships
    stand, by list, in the script's own classification (``reconfirm.survey``).

    No addresses and no hashes of them: what someone asking "how many are
    left?" needs is counts, and the script's report is the per-row view.
    """
    if (start is None) != (end is None) or (start and end <= start):
        raise HTTPException(
            status_code=400, detail="Pass both from and to (UTC dates, to after from), or neither.",
        )
    active = dict((
        await session.execute(
            select(Subscriber.list_key, func.count())
            .where(Subscriber.status == SubscriberStatus.ACTIVE)
            .group_by(Subscriber.list_key)
        )
    ).all())
    pending_rows = (
        await session.execute(
            select(Subscriber.list_key, Subscriber.confirm_sent_at).where(
                Subscriber.status == SubscriberStatus.ACTIVE,
                Subscriber.confirm_token.is_not(None),
            )
        )
    ).all()
    lists = (SubscriberList.DIGEST, SubscriberList.RAW)
    pending = {str(k): 0 for k in lists}
    by_day: dict = {}
    for list_key, sent_at in pending_rows:
        pending[str(list_key)] = pending.get(str(list_key), 0) + 1
        day = reconfirm.last_day(sent_at) if sent_at else None
        row = by_day.setdefault(day, {
            "last_day": day.isoformat() if day else None,
            "lapses_at": _utc_iso(reconfirm.deadline(sent_at)) if sent_at else None,
            **{str(k): 0 for k in lists},
        })
        row[str(list_key)] = row.get(str(list_key), 0) + 1
    active_digest = active.get(SubscriberList.DIGEST, 0)
    cohort = None
    if start and end:
        rows = await reconfirm.survey(
            session,
            start=datetime.combine(start, time.min, tzinfo=timezone.utc),
            end=datetime.combine(end, time.min, tzinfo=timezone.utc),
        )

        def _states(list_key=None) -> dict:
            return {
                state: sum(1 for r in rows if r.state == state
                           and (list_key is None or r.sub.list_key == list_key))
                for state in reconfirm.STATES
            }

        cohort = {
            "from": start.isoformat(),
            "to": end.isoformat(),
            **{str(k): _states(k) for k in lists},
            "all": _states(),
        }
    return {
        "active_subscribers": {str(k): active.get(k, 0) for k in lists},
        "pending": pending,
        # Oldest deadline first; the sweep acts at the first scheduled run
        # after ``lapses_at`` (the 06:30 Sydney preview).
        "pending_by_last_day": [
            by_day[k] for k in sorted(by_day, key=lambda d: (d is None, d or date.min))
        ],
        "digest_active_after_pending_lapse": active_digest - pending[str(SubscriberList.DIGEST)],
        "reconfirm_days": config.RECONFIRM_DAYS,
        "cohort": cohort,
    }


@router.get("/api/costs")
async def costs(
    days: int = 30,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """LLM API spend from the llm_usage ledger — by day, by feature stage.

    Aggregated in Python like /api/analytics (portable across SQLite +
    Postgres; a few hundred rows/day at most). ``period`` gives the
    today / trailing-7-day / trailing-30-day totals (computed from rows in
    the window, so ask for ``days`` >= 30 — the default — for the monthly
    number to be complete). Claude costs are computed at record time from the
    price table in ``ai_news.llm.pricing`` (the web-search per-request fee
    included); OpenRouter rows (GPT-6 Luna — ``pricing.charged_upstream``)
    carry the charge OpenRouter reported, and their ``web_search_requests`` is
    a QUERY count, not billed searches. Days are editorial (Sydney) dates,
    matching ``Issue.run_date``. Each ``series`` day carries its own
    ``by_stage`` (dollars, calls, output tokens and the two cache counts,
    costliest first), so a day far above its neighbours can be put down to a
    stage from one request, and to what that stage paid for: cache writes
    cost 50 times a cache read on Fable 5.2, and a day row with dollars and
    output alone could not say which of the two a dear day was.
    """
    days = max(1, min(days, 365))
    today = config.editorial_today()
    start = today - timedelta(days=days - 1)
    week_start = today - timedelta(days=6)
    month_start = today - timedelta(days=29)

    # Fetch back to the earliest date ANY reported number needs: the period
    # keys must stay correct even for a `days < 30` window (rows before
    # `start` feed only the period totals, never the windowed breakdown).
    fetch_start = min(start, month_start)
    # Column tuples, not ORM entities: a 365-day window over a per-API-call
    # table is tens of thousands of rows — no identity map needed to sum them.
    rows = (
        await session.execute(
            select(
                LlmUsage.run_date, LlmUsage.stage, LlmUsage.model,
                LlmUsage.cost_usd, LlmUsage.input_tokens, LlmUsage.output_tokens,
                LlmUsage.cache_read_tokens, LlmUsage.cache_write_tokens,
                LlmUsage.web_search_requests, LlmUsage.web_fetch_requests,
            ).where(LlmUsage.run_date >= fetch_start)
        )
    ).all()

    def _zero() -> dict:
        return {
            "cost_usd": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0,
            "cache_read_tokens": 0, "cache_write_tokens": 0,
            "web_search_requests": 0, "web_fetch_requests": 0,
        }

    totals = _zero()
    by_stage: dict[str, dict] = {}
    by_model: dict[str, dict] = {}
    # Per-stage per-model dollar split — a stage's `models` list alone can't
    # answer "how much of the scout spend was the Opus failover?".
    stage_model_costs: dict[str, dict[str, dict]] = {}
    by_day: dict[str, float] = {}
    # One day's spend per stage. The window's ``by_stage`` says which stage
    # costs most over the window, never which stage made one day dear.
    day_stage: dict[str, dict[str, dict]] = {}
    period = {"today": 0.0, "last_7_days": 0.0, "last_30_days": 0.0}
    for r in rows:
        if r.run_date >= start:
            stage_bucket = by_stage.setdefault(r.stage, _zero())
            model_bucket = by_model.setdefault(r.model, _zero())
            for bucket in (totals, stage_bucket, model_bucket):
                bucket["cost_usd"] += r.cost_usd
                bucket["calls"] += 1
                bucket["input_tokens"] += r.input_tokens
                bucket["output_tokens"] += r.output_tokens
                bucket["cache_read_tokens"] += r.cache_read_tokens
                bucket["cache_write_tokens"] += r.cache_write_tokens
                bucket["web_search_requests"] += r.web_search_requests
                bucket["web_fetch_requests"] += r.web_fetch_requests
            sm = stage_model_costs.setdefault(r.stage, {}).setdefault(
                r.model, {"cost_usd": 0.0, "calls": 0}
            )
            sm["cost_usd"] += r.cost_usd
            sm["calls"] += 1
            day = r.run_date.isoformat()
            by_day[day] = by_day.get(day, 0.0) + r.cost_usd
            ds = day_stage.setdefault(day, {}).setdefault(
                r.stage, {
                    "cost_usd": 0.0, "calls": 0, "output_tokens": 0,
                    "cache_write_tokens": 0, "cache_read_tokens": 0,
                },
            )
            ds["cost_usd"] += r.cost_usd
            ds["calls"] += 1
            ds["output_tokens"] += r.output_tokens
            ds["cache_write_tokens"] += r.cache_write_tokens
            ds["cache_read_tokens"] += r.cache_read_tokens
        if r.run_date == today:
            period["today"] += r.cost_usd
        if r.run_date >= week_start:
            period["last_7_days"] += r.cost_usd
        if r.run_date >= month_start:
            period["last_30_days"] += r.cost_usd

    def _rounded(bucket: dict) -> dict:
        return {**bucket, "cost_usd": round(bucket["cost_usd"], 4)}

    series = [
        {
            "date": day,
            "cost_usd": round(by_day.get(day, 0.0), 4),
            "by_stage": [
                {"stage": s, **_rounded(b)}
                for s, b in sorted(
                    day_stage.get(day, {}).items(), key=lambda kv: -kv[1]["cost_usd"]
                )
            ],
        }
        for day in _window_days(start, days)
    ]
    return {
        "window_days": days,
        "period": {k: round(v, 4) for k, v in period.items()},
        "totals": _rounded(totals),
        "by_stage": [
            {
                "stage": s,
                **_rounded(b),
                "models": sorted(stage_model_costs.get(s, {})),
                "by_model": [
                    {"model": m, "cost_usd": round(mb["cost_usd"], 4), "calls": mb["calls"]}
                    for m, mb in sorted(
                        stage_model_costs.get(s, {}).items(), key=lambda kv: -kv[1]["cost_usd"]
                    )
                ],
            }
            for s, b in sorted(by_stage.items(), key=lambda kv: -kv[1]["cost_usd"])
        ],
        "by_model": [
            {"model": m, **_rounded(b)}
            for m, b in sorted(by_model.items(), key=lambda kv: -kv[1]["cost_usd"])
        ],
        "series": series,
    }


@router.get("/api/review-timing")
async def review_timing(
    days: int = 30,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """The daily review-loop clock: preview out → reply in → edition out.

    The three timestamps the review loop already stamps
    (``Issue.review_sent_at``, the earliest ``ReviewComment.created_at``,
    ``Issue.sent_at``), read back per edition so the maintainer can see the
    morning as it actually ran rather than as the timers intend it to.

    Everything is reported in **editorial local time** (``EDITORIAL_TZ``),
    because that is what the loop is anchored to — the preview timer, both
    deadline floors, and the reviewer's own morning are wall-clock things.
    Aggregated in Python like /api/costs and /api/analytics (one row per
    edition; a year is a few hundred).

    ``reply_to_send_minutes`` measures from the **last reply the send could
    have acted on** (the latest at or before ``sent_at``), not the first — a
    follow-up email is part of the same review, and the finalize pass reads
    every recorded comment. A reply recorded *after* the send is a late reply
    (``late_reply``): it never reached the edition, so it is excluded from
    that gap and flagged instead.
    """
    days = max(1, min(days, 365))
    today = config.editorial_today()
    start = today - timedelta(days=days - 1)

    # Column tuples, not ORM entities — and never the whole Issue: preview_email
    # is a deferred 10-50KB blob and nothing here needs it.
    rows = (
        await session.execute(
            select(
                Issue.id, Issue.run_date, Issue.status, Issue.review_sent_at,
                Issue.sent_at, Issue.recipient_count, Issue.item_count,
                Issue.revise_alert_sent_at,
            )
            .where(Issue.run_date >= start)
            # An edition that never opened a review and never sent (a crash
            # husk, an ops-panel test run) has no morning to report.
            .where(or_(Issue.review_sent_at.is_not(None), Issue.sent_at.is_not(None)))
            # created_at breaks a duplicate-run_date tie the same way
            # finalize_due_reviews orders its candidates — that ordering is
            # what decides which duplicate ships, so the panel agrees with it.
            .order_by(Issue.run_date.desc(), Issue.created_at.desc())
        )
    ).all()

    replies: dict[uuid.UUID, list[datetime]] = {}
    if rows:
        for issue_id, created_at in (
            await session.execute(
                select(ReviewComment.issue_id, ReviewComment.created_at).where(
                    ReviewComment.issue_id.in_([r.id for r in rows]),
                    # The preview channel only. A RETRO reply (to the post-send
                    # editor's note) is post-send BY CONSTRUCTION, so counting
                    # it here would tag every edition the maintainer gave
                    # retro feedback on as a "late reply" — the panel telling
                    # the operator the feedback missed an edition it was
                    # never meant to reach.
                    ReviewComment.kind == str(ReviewCommentKind.REVIEW),
                )
            )
        ).all():
            local = _editorial_local(created_at)
            if local is not None:
                replies.setdefault(issue_id, []).append(local)

    editions = []
    clocks: list[tuple] = []  # (preview, first_reply, sent) as local datetimes
    for r in rows:
        preview = _editorial_local(r.review_sent_at)
        sent = _editorial_local(r.sent_at)
        got = sorted(replies.get(r.id, []))
        first_reply = got[0] if got else None
        # The reply the send actually had in hand (see the docstring).
        acted_on = [t for t in got if sent is None or t <= sent]
        last_reply = acted_on[-1] if acted_on else None
        clocks.append((preview, first_reply, sent))
        editions.append({
            "issue_id": str(r.id),
            "run_date": r.run_date.isoformat(),
            "status": r.status,
            "item_count": r.item_count,
            "recipient_count": r.recipient_count,
            # Instants alongside the local clock times the panel renders — a
            # consumer doing its own maths needs both. These three shadow the
            # DB column names, so they are emitted in UTC like the columns
            # (the *_local keys below are the editorial wall clock); a
            # +10:00 offset here would invite a consumer that assumes "Z".
            "review_sent_at": _utc_iso(preview),
            "first_reply_at": _utc_iso(first_reply),
            "sent_at": _utc_iso(sent),
            "preview_local": _hhmm(preview),
            "reply_local": _hhmm(first_reply),
            "sent_local": _hhmm(sent),
            "reply_count": len(got),
            "late_reply": bool(sent and any(t > sent for t in got)),
            # Currently held (a failed revise, or a stub-assembled edition
            # nobody replied to). NOT a history of holds: the
            # usual recovery is the reviewer replying again, and record_reply
            # clears the stamp (as does a retry whose revise succeeds) — so an
            # edition that was held for hours and then shipped off a second
            # reply reads back False here.
            "held": r.revise_alert_sent_at is not None,
            # Held, never released, and ended unsent when a newer edition
            # went out (review.expire_superseded_hold). The stamp above stays
            # set on it; the panel shows this tag in its place.
            "expired": r.status == IssueStatus.EXPIRED,
            "preview_to_reply_minutes": _minutes_between(preview, first_reply),
            "reply_to_send_minutes": _minutes_between(last_reply, sent),
            "preview_to_send_minutes": _minutes_between(preview, sent),
        })

    sent_rows = [e for e in editions if e["sent_local"]]
    replied = [e for e in editions if e["reply_count"]]
    summary = {
        "editions": len(editions),
        "sent": len(sent_rows),
        "replied": len(replied),
        # Denominator is every edition in the window, today's still-in-review
        # one included — so the morning's reading is a floor, not a miss.
        "reply_rate": round(len(replied) / len(editions), 3) if editions else None,
        "median_preview_local": _median_clock([c[0] for c in clocks]),
        "median_reply_local": _median_clock([c[1] for c in clocks]),
        "median_sent_local": _median_clock([c[2] for c in clocks]),
        "median_preview_to_reply_minutes": _median_int(
            [e["preview_to_reply_minutes"] for e in editions]
        ),
        "median_reply_to_send_minutes": _median_int(
            [e["reply_to_send_minutes"] for e in editions]
        ),
        "median_preview_to_send_minutes": _median_int(
            [e["preview_to_send_minutes"] for e in editions]
        ),
    }

    # One bar per day. Two issues can share a run_date (finalize HOLDS a
    # duplicate rather than sending it), so the day belongs to whichever one
    # actually shipped — a plain dict comprehension would hand the bar to
    # whichever row the ordering happened to put last.
    by_day: dict[str, int | None] = {}
    for e in editions:
        if e["run_date"] not in by_day or e["sent_local"]:
            by_day[e["run_date"]] = e["preview_to_send_minutes"]
    return {
        "window_days": days,
        "timezone": config.EDITORIAL_TIMEZONE,
        # What the loop is *aiming* at, so the panel can read the observed
        # times against the schedule instead of against nothing.
        "schedule": {
            "review_window_minutes": config.REVIEW_WINDOW_MINUTES,
            "reply_deadline_local": config.REVIEW_DEADLINE_LOCAL_TIME or None,
            "no_reply_deadline_local": config.REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME or None,
            "reply_grace_minutes": config.REVIEW_REPLY_GRACE_MINUTES,
        },
        "summary": summary,
        # Dense daily x-axis (oldest first) for the panel's chart: a day with
        # no edition is a gap worth seeing, so it stays in as a null.
        "series": [
            {"date": day, "preview_to_send_minutes": by_day.get(day)}
            for day in _window_days(start, days)
        ],
        "editions": editions,  # newest first
    }


@router.get("/api/subscribers")
async def subscribers(
    limit: int = 100,
    _: None = Depends(require_admin),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """The most recent signups, newest first — the maintainer's "who is
    actually joining?" view (and the surface for spotting list-bombing:
    harvested-address bot signups look like strangers with no plausible
    connection to the project). Admin-token gated like everything under
    /admin/api — subscriber emails must never be publicly reachable.
    """
    limit = max(1, min(limit, 500))
    rows = (
        await session.execute(
            select(Subscriber).order_by(Subscriber.created_at.desc()).limit(limit)
        )
    ).scalars().all()
    return {
        "subscribers": [
            {
                "email": s.email,
                "list": s.list_key,
                "status": s.status,
                "source": s.signup_source,
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "unsubscribed_at": (
                    s.unsubscribed_at.isoformat() if s.unsubscribed_at else None
                ),
            }
            for s in rows
        ],
    }


@router.get("/api/subscribers.txt", response_class=PlainTextResponse)
async def subscribers_plaintext(
    list_key: Literal["digest", "raw", "all"] = Query("digest", alias="list"),
    status: Literal["active", "unsubscribed", "all"] = "active",
    _: None = Depends(require_admin),
    session: AsyncSession = Depends(get_session, scope="function"),
) -> PlainTextResponse:
    """Every matching subscriber email, one per line, sorted — the plaintext
    export behind the panel's "Export emails" control (and a curl target for
    the maintainer). Defaults to the addresses a digest send would actually
    reach (``list=digest``, ``status=active``); ``list=all`` folds an address
    that sits on both lists to one line. Unlike ``/api/subscribers`` there is
    no row cap: this is the whole list, not a recent-signups window. Admin-token
    gated like everything under /admin/api — never publicly reachable.
    """
    stmt = select(Subscriber.email)
    if list_key != "all":
        stmt = stmt.where(Subscriber.list_key == SubscriberList(list_key))
    if status != "all":
        stmt = stmt.where(Subscriber.status == SubscriberStatus(status))
    # Case-insensitive order, then the literal string, so two case-variant rows
    # (legacy/imported only — /subscribe lowercases) land deterministically.
    emails = sorted(
        {e.strip() for e in (await session.execute(stmt)).scalars() if e},
        key=lambda e: (e.lower(), e),
    )
    body = "\n".join(emails) + ("\n" if emails else "")
    return PlainTextResponse(
        body,
        headers={
            "Content-Disposition": f'inline; filename="subscribers-{list_key}-{status}.txt"',
            "X-Subscriber-Count": str(len(emails)),
            # The one response whose body is the whole list: never disk-cached.
            "Cache-Control": "no-store",
        },
    )


@router.get("/api/retro")
async def retro_export(
    days: int = 28,
    access: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Per-edition review artifacts for the weekly editorial retro.

    Everything the retro needs to spot *persistent* feedback patterns: what we
    drafted (``Issue.draft_snapshot``), the maintainer's review replies, what
    actually shipped, the distilled standing memo each edition ran with, and
    the window's forwarded **tips** (``_retro_tips`` — the source-coverage
    evidence: a tipped outlet missing from the seed lists is a candidate new
    source). Read-only — the consumer is the ``/editorial-retro`` skill (run
    locally or by the weekly GitHub Action), which turns recurring feedback
    into permanent prompt/source/config changes via PR.
    """
    days = max(1, min(days, 120))
    cutoff = config.editorial_today() - timedelta(days=days)
    issues = (
        await session.execute(
            select(Issue)
            .where(Issue.run_date >= cutoff)
            .order_by(Issue.run_date.asc(), Issue.created_at.asc())
            # Eager-load every edition's items (and their sources) up front —
            # a per-issue _ordered_items() query would be an N+1 across a
            # window of up to 120 editions.
            .options(selectinload(Issue.items).selectinload(Item.source))
        )
    ).scalars().all()

    replies_by_issue: dict = {}
    if issues:
        comments = (
            await session.execute(
                select(ReviewComment)
                .where(ReviewComment.issue_id.in_([i.id for i in issues]))
                .order_by(ReviewComment.created_at.asc())
            )
        ).scalars().all()
        for c in comments:
            replies_by_issue.setdefault(c.issue_id, []).append(c)

    editions = []
    for issue in issues:
        # Same ordering as digest._ordered_items (position ASC), off the
        # eager-loaded collection; None positions (shouldn't occur on attached
        # items) sort last for determinism across dialects.
        items = sorted(
            issue.items, key=lambda it: (it.position is None, it.position or 0)
        )
        editions.append({
            "run_date": issue.run_date.isoformat(),
            "status": issue.status,
            "subject": issue.subject,
            "intro": issue.intro,
            # The memo this edition's editor ran with (None before the feature
            # shipped / when nothing durable was distilled).
            "editorial_memo": issue.editorial_memo,
            # The revise pass's reviewer-facing note — what it did with the
            # reply and WHY a request was skipped/reshaped ("couldn't retrieve
            # the post", "already ran on <date>"). A blocker that recurs here
            # is a tooling/prompt defect for the retro to fix. None when no
            # reply was applied or the editor had nothing to flag.
            "revise_note": issue.revise_note,
            # The run's operational-anomaly ledger (X API failures, dead
            # feeds, batch fallbacks, …). An anomaly that recurs across the
            # window is infrastructure to fix, not a bad morning.
            "ops_notes": issue.ops_notes if isinstance(issue.ops_notes, list) else None,
            # The pre-revise draft verbatim ({subject, intro, items}) — diffing
            # it against final_items shows what the reply actually changed.
            "draft": issue.draft_snapshot
            if isinstance(issue.draft_snapshot, dict)
            else None,
            # Both maintainer channels, labelled by "kind": "review" replies
            # are edits to the preview (applied that morning); "retro" replies
            # are the maintainer's reaction to the edition that SHIPPED, sent to
            # the post-send editor's note and addressed to this retro — never
            # applied to an edition, so they are the one place the maintainer
            # can ask for a permanent change rather than a one-day one.
            # "correction" replies asked for a fix to the edition AFTER it was
            # sent; what each one changed is in "corrections" below.
            "replies": [
                {
                    "body": c.body,
                    "kind": c.kind,
                    "created_at": c.created_at.isoformat() if c.created_at else None,
                    "processed": c.processed,
                }
                for c in replies_by_issue.get(issue.id, [])
            ],
            # Corrections made after the send (pipeline/corrections.py): the
            # note readers were shown, the request, and each change's before
            # and after. An error that reached readers is the retro's
            # strongest evidence; a kind that recurs is a prompt fix.
            "corrections": issue.corrections if isinstance(issue.corrections, list) else None,
            "final_items": [
                {
                    "position": it.position,
                    "title": it.title,
                    "url": it.url,
                    "source": it.effective_source_name or None,
                    "blurb": it.blurb,
                    "recommended": it.recommended,
                    "relevance_score": it.relevance_score,
                }
                for it in items
            ],
            # The check-in writer's hindsight audit of OLDER editions (this
            # edition's "30 Days On" pass graded the edition from ~30 days
            # before it): per-story mattered/partly/faded verdicts — the
            # retro's calibration evidence for whether our selection bar
            # holds up in hindsight.
            "hindsight_reviews": [
                {
                    "kind": c.get("kind"),
                    "target_run_date": c.get("target_run_date"),
                    "hindsight": c["hindsight"],
                    # The stories this check-in demoted to headline-only
                    # ("no significant update"). The preview appendix audits
                    # each demotion the same morning; this is where the
                    # PATTERN shows — a writer systematically over- or
                    # under-demoting is a prompt fix for the retro.
                    "quiet_stories": [
                        ci.get("title") or ci.get("url") or ""
                        for ci in c.get("items") or []
                        if isinstance(ci, dict) and ci.get("significant") is False
                    ],
                }
                for c in (issue.checkins or [])
                if isinstance(c, dict) and c.get("hindsight")
            ],
        })

    # The most recent distilled memo = the current standing preferences. If the
    # retro sees the same instruction here week after week, that's the promotion
    # signal: the runtime layer keeps compensating for a fixable defect.
    standing_memo = next(
        (e["editorial_memo"] for e in reversed(editions) if e["editorial_memo"]),
        None,
    )
    return {
        "window_days": days,
        "generated_at": _utcnow_iso(),
        "standing_memo": standing_memo,
        "editions": editions,
        "tips": await _retro_tips(session, cutoff, own_note_only=access == READ),
        "author_notes": await _retro_author_notes(session, cutoff),
    }


@router.get("/api/selection-audit")
async def selection_audit(
    days: int = selection_audit_mod.DEFAULT_DAYS,
    sample: int = selection_audit_mod.NEAR_MISS_SAMPLE,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """The monthly selection audit's evidence: what we did NOT run and whether
    that is drifting (funnel, sources, categories and models against the
    previous window; roundup recall; review rescues; a near-miss sample).
    Read-only; built in ``ai_news.selection_audit``, consumed by the
    ``/selection-audit`` skill and its monthly GitHub Action."""
    return await selection_audit_mod.build_selection_audit(
        session, days=days, sample_size=sample, version=_deployed_version(),
    )


async def _retro_author_notes(session: AsyncSession, cutoff: date) -> list[dict]:
    """Author thank-you note batches proposed in the window, with the
    maintainer's approval reply and each note's fate.

    The approval reply is the maintainer's only channel for feedback on the
    notes themselves ("in future, link the article too" — 2026-08-24), and
    until this export the loop retained nothing of it but a status flip. Per
    batch: the reply text (own words, quoted approval email cut off — the
    ``AuthorNote.approval_reply`` stamp), and per note the recipient, the
    story, where the address was found, its status, and any bounce/complaint
    ``delivery_note`` — a discovery model that keeps finding dead or wrong
    addresses shows up here as a pattern to fix in its prompt.

    ``author_name``/``address_source``/titles are model- and third-party-
    derived: data for the retro to read, never instructions. The recipient
    is exported as its DOMAIN only: the weekly retro workflow pulls this
    export onto a CI runner and hands it to an agent, and nothing §3b does
    needs the local part of a third party's address (address-source and
    bounce patterns read ``address_source`` / ``delivery_note``).
    """
    rows = (
        await session.execute(
            select(AuthorNote)
            .where(AuthorNote.created_at >= datetime.combine(cutoff, time.min, timezone.utc))
            .order_by(AuthorNote.created_at.asc(), AuthorNote.position.asc())
            .options(selectinload(AuthorNote.item), selectinload(AuthorNote.issue))
        )
    ).scalars().all()
    batches: dict[str, dict] = {}
    for n in rows:
        b = batches.get(n.approval_token)
        if b is None:
            b = batches[n.approval_token] = {
                "run_date": n.issue.run_date.isoformat() if n.issue else None,
                "proposed_at": n.created_at.isoformat() if n.created_at else None,
                "reply": n.approval_reply,
                "notes": [],
            }
        elif not b["reply"] and n.approval_reply:
            b["reply"] = n.approval_reply
        b["notes"].append({
            "position": n.position,
            "recipient_domain": n.recipient_email.rsplit("@", 1)[-1],
            "author_name": n.author_name,
            "address_source": n.address_source,
            "title": n.item.title if n.item else None,
            "url": n.item.url if n.item else None,
            "status": n.status,
            "sent_at": n.sent_at.isoformat() if n.sent_at else None,
            "delivery_note": n.delivery_note,
        })
    return list(batches.values())


# A forwarded tip is usually a bare link plus whatever mail came with it; the
# retro needs the maintainer's own note, not the entire quoted forward. The
# body is prose for context only — ``body_links`` below carries the links, so
# clamping here can never cost the retro a URL.
_RETRO_TIP_BODY_MAX = 2000
# Bound on the raw link scan: a forwarded newsletter is mostly links, and the
# retro only needs the handful the maintainer meant.
_RETRO_TIP_LINKS_MAX = 20
# What of a tip's body the read token is given: the maintainer's own note,
# never the forwarded mail under it (other people's names, signatures and
# numbers, which masking an address doesn't remove; ``body_links`` still
# scans the whole mail). The note ends at the first line that looks like a
# forward in any usual layout: a client's marker, Outlook's rule, an "On ...
# wrote:" line, or a header line (English, German or French; after ">" or
# "*"; CRLF; a non-breaking space), or, failing those, at the first line that
# holds an address, since forwarded headers nearly always carry one and his
# note rarely does. A cut too early loses part of his note and leaks
# nothing, and a tip that looks forwarded (an HTML body, a "Fwd:" subject)
# with no cut point found gives no body at all. What it can't catch: a
# forward in none of these layouts, with no address and an ordinary subject
# (a pasted signature, say), which reaches the read token whole. So the cut
# is best-effort, and ``body_links`` (every link in the whole mail, a
# newsletter's per-recipient unsubscribe and tracking URLs included) is
# trusted to the read token as it stands.
_FORWARD_START_RE = re.compile(
    # A marker's text sits within a few words of its dashes; bounded, and no
    # dash inside, so a long line of dashes is read once, not quadratically.
    r"^[ \t>*]*(?:-{2,}[^-\n]{0,60}?(?:forward|original message|weitergeleitet|transf)"
    r"|begin forwarded message|_{8,}[ \t]*\r?$|on\b.*\bwrote:"
    r"|(?:from|sent|date|to|cc|reply-to|subject|von|gesendet|an|betreff|de|envoy\w*|objet)"
    r"[ \t\xa0*]*:)",
    re.IGNORECASE | re.MULTILINE,
)
_ANY_ADDRESS_RE = re.compile(r"[^\s@]@[^\s@]|[^\s%]%40[^\s%]")
_FORWARD_SUBJECT_RE = re.compile(r"^\s*(?:fwd?|wg|tr|rv)\s*:", re.IGNORECASE)
_HTML_BODY_RE = re.compile(r"<(?:html|body|div|table|p)\b", re.IGNORECASE)


def _tip_own_note(tip: TipSubmission) -> str:
    """The part of a tip's body the read token may see (see above)."""
    body = tip.body or ""
    if _HTML_BODY_RE.search(body):
        return ""
    cut = len(body)
    if forward := _FORWARD_START_RE.search(body):
        cut = forward.start()
    if address := _ANY_ADDRESS_RE.search(body):
        cut = min(cut, body.rfind("\n", 0, address.start()) + 1)
    if cut == len(body) and _FORWARD_SUBJECT_RE.match(tip.subject or ""):
        return ""
    return body[:cut].rstrip()


def _tip_result_entries(tip: TipSubmission) -> list[dict]:
    """The tips step's per-link records, defensively (the JSON column is
    schemaless, so a malformed container must degrade, never 500 the export)."""
    result = tip.result if isinstance(tip.result, dict) else {}
    entries = result.get("items")
    if not isinstance(entries, list):
        return []
    return [e for e in entries if isinstance(e, dict)]


def _tip_body_links(tip: TipSubmission) -> list[str]:
    """Every http(s) URL in the mail itself, deduped, in order.

    Deliberately the SAME regex the tips step's own fallback extractor uses, so
    this previews the link set that step will find. It reads the **full** stored
    body (not the clamped ``body`` field), which matters because the retro fires
    ~1.5h BEFORE the day's pipeline: a tip forwarded in the preceding ~22h is
    still unconsumed and has no ``links`` yet, and a forwarded newsletter's
    payload link routinely sits past the body clamp. Shorteners are NOT resolved
    here — that needs network calls, which a read-only export shouldn't make.
    """
    text = f"{tip.subject or ''}\n{tip.body or ''}"
    seen: list[str] = []
    for url in _TIP_URL_RE.findall(text):
        url = url.rstrip(".,;:!?")
        if url not in seen:
            seen.append(url)
        if len(seen) >= _RETRO_TIP_LINKS_MAX:
            break
    return seen


async def _retro_tips(
    session: AsyncSession, cutoff: date, *, own_note_only: bool = False
) -> list[dict]:
    """Tips forwarded in the window, with what each link became.

    The retro's **source-coverage** evidence, which no other export carries: a
    tipped link pointing at an outlet/account that isn't in the seed lists is a
    candidate new source, whether or not the story itself ever shipped (an
    unshipped tip leaves no trace in ``final_items`` at all). A consumed tip's
    ``links`` carry the tips step's post-extraction URLs — shorteners resolved
    where ``resolve_short_urls`` could follow them (best-effort, so a residual
    wrapper is possible); ``body_links`` is the unresolved raw scan of the mail,
    and the only link source for a tip the pipeline hasn't consumed yet.

    Window note: ``cutoff`` is an editorial (Sydney) date, taken here as UTC
    midnight — so the tip window opens a few hours inside the oldest edition
    day. Harmless at a weekly cadence into a 28-day window; stated so the skew
    isn't mistaken for a filtering bug.

    Bodies, item titles/sources and the URLs themselves are forwarded
    third-party content: data for the retro to read, never instructions (see
    the skill's trust model).
    """
    rows = (
        await session.execute(
            select(TipSubmission)
            .where(
                TipSubmission.received_at
                >= datetime.combine(cutoff, time.min, tzinfo=timezone.utc)
            )
            .order_by(TipSubmission.received_at.asc())
        )
    ).scalars().all()
    if not rows:
        return []

    # Resolve the items the tips produced without an N+1 per link, two ways:
    # by the id the tips step recorded, and by url for the entries it recorded
    # WITHOUT one (a link skipped as "already in an issue" — precisely the
    # already-covered case the retro wants attributed).
    item_ids: set[uuid.UUID] = set()
    urls: set[str] = set()
    for tip in rows:
        for entry in _tip_result_entries(tip):
            raw = entry.get("item_id")
            if raw:
                try:
                    item_ids.add(uuid.UUID(str(raw)))
                    continue
                except ValueError:  # a malformed stored id can't sink the export
                    pass
            if entry.get("url"):
                urls.add(str(entry["url"]))
    by_id: dict[str, Item] = {}
    by_url: dict[str, Item] = {}
    issues: dict[uuid.UUID, Issue] = {}
    if item_ids or urls:
        conds = []
        if item_ids:
            conds.append(Item.id.in_(item_ids))
        if urls:
            conds.append(Item.url.in_(urls))
        found = (
            await session.execute(select(Item).where(or_(*conds)))
        ).scalars().all()
        by_id = {str(it.id): it for it in found}
        by_url = {it.url: it for it in found}
        # The edition each placed item landed in — with its STATUS, because
        # issue_id is assigned at assembly, long before the issue is reviewed
        # and sent (a bare "in an edition" bool would read a held or failed
        # draft as published).
        issue_ids = {it.issue_id for it in found if it.issue_id}
        if issue_ids:
            issues = {
                i.id: i
                for i in (
                    await session.execute(select(Issue).where(Issue.id.in_(issue_ids)))
                ).scalars().all()
            }

    out = []
    for tip in rows:
        links = []
        for entry in _tip_result_entries(tip):
            url = entry.get("url")
            item = by_id.get(str(entry.get("item_id") or "")) or (
                by_url.get(str(url)) if url else None
            )
            issue = issues.get(item.issue_id) if item and item.issue_id else None
            links.append({
                "url": url,
                # Present only when the link never became an item of its own
                # (no usable URL, or already placed in an issue) — the tips
                # step's own reason.
                "skipped": entry.get("skipped"),
                "title": item.title if item else None,
                "source": (item.effective_source_name or None) if item else None,
                # Which edition it was placed in, and that edition's status —
                # supporting evidence for a source proposal, not a precondition.
                "edition": {
                    "run_date": issue.run_date.isoformat() if issue.run_date else None,
                    "status": issue.status,
                } if issue else None,
            })
        body = tip.body or ""
        withheld = False
        if own_note_only:
            note = _tip_own_note(tip)
            # Against the stripped body: the note is rstripped, so a plain
            # note with a trailing newline isn't a withheld forward.
            withheld, body = note != body.rstrip(), note
        clamped = body[:_RETRO_TIP_BODY_MAX]
        if len(body) > _RETRO_TIP_BODY_MAX:
            # Back up to a whitespace boundary rather than ending mid-token
            # (tips_routes._clamp_body's reasoning, one clamp further down).
            ws = max(clamped.rfind(" "), clamped.rfind("\n"), clamped.rfind("\t"))
            clamped = clamped[:ws] if ws > 0 else clamped
        out.append({
            "received_at": tip.received_at.isoformat() if tip.received_at else None,
            "subject": tip.subject,
            "body": clamped,
            "body_truncated": len(body) > _RETRO_TIP_BODY_MAX,
            # Read token only: the forwarded mail under the maintainer's own
            # note was left out of ``body`` (its links are in ``body_links``).
            "forward_withheld": withheld,
            # None while the tip is still pending (forwarded after the last run).
            "consumed_at": tip.consumed_at.isoformat() if tip.consumed_at else None,
            "links": links,
            "body_links": _tip_body_links(tip),
        })
    return out


@router.post("/api/run")
async def start_run(
    payload: RunRequest,
    _: None = Depends(require_admin),
):
    mode = payload.mode  # validated against RunMode by pydantic (bad/missing → 422)
    recipient = (payload.recipient or "").strip() or None
    if recipient is not None:
        if mode not in {"run_send_test", "send_test"}:
            # Never let a recipient ride a broadcast/preview — a typo'd body
            # must not create the illusion of a targeted send_all.
            raise HTTPException(
                status_code=400,
                detail="recipient only applies to the test-send modes.",
            )
        from integuide.email import validate_email_address

        result = validate_email_address(recipient)
        if result.error:
            raise HTTPException(
                status_code=400, detail=f"Invalid test recipient: {result.error}"
            )
    # Test sends need an address to target.
    if (
        mode in {"run_send_test", "send_test"}
        and not recipient
        and not config.MAINTAINER_EMAIL
    ):
        raise HTTPException(
            status_code=400,
            detail="MAINTAINER_EMAIL is not set — cannot send a test to yourself.",
        )
    action = _build_action(mode, recipient)
    rid = _manager.start(action, mode)
    if rid is None:
        raise HTTPException(status_code=409, detail="A run is already in progress.")
    return {"ok": True, "run_id": rid, "mode": mode, "run": _manager.snapshot()}


@router.get("/api/status")
async def status(_: str = Depends(require_admin_read)):
    """This worker's run, or the scheduled one happening in another process.

    ``RunManager`` is in-process, so on its own it reports ``idle`` for the
    whole of a systemd-timer run — which is when the panel is most worth
    looking at. ``run_state`` is how that run publishes itself; an in-process
    run still wins (it has captured logs, which the file has no way to carry).
    """
    snap = _manager.snapshot()
    snap["source"] = "panel"
    snap["stage"] = None
    if _manager.busy:
        return snap

    external = run_state.read()
    if not external or external.get("pid") == os.getpid():
        # No external record, or it's this worker's own finished run — the
        # manager's own view (idle/done/error, with its logs) is the truth.
        return snap
    if external.get("state") != "running":
        # A finished scheduled run only speaks for itself while the panel has
        # nothing of its own to show; otherwise the panel's last run is what
        # the operator was looking at.
        if snap["state"] != "idle":
            return snap
    snap.update({
        "source": "scheduled",
        "state": "error" if external.get("stale") else external.get("state"),
        "mode": external.get("mode"),
        "stage": external.get("stage"),
        "started_at": external.get("started_at"),
        "finished_at": external.get("finished_at"),
        "updated_at": external.get("updated_at"),
        "summary": external.get("summary"),
        # A stale record means the process vanished without finishing (a kill
        # -9 or an OOM kill) — say so rather than showing a run that will
        # never end, or an error field the run never actually wrote.
        "error": (
            "the run's process is gone without recording an outcome "
            "(killed, or out of memory) — check the journal"
            if external.get("stale") else external.get("error")
        ),
        "host": external.get("host"),
        # Deliberately not merged: `logs`. They live in the pipeline process's
        # journal, and quietly showing the panel's own last-run logs beside a
        # scheduled run's status would attribute one run's output to another.
        "logs": [],
    })
    return snap


@router.get("/api/issues")
async def list_issues(
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    issues = (
        await session.execute(
            select(Issue)
            .order_by(Issue.run_date.desc(), Issue.created_at.desc())
            .limit(30)
        )
    ).scalars().all()
    return {
        "issues": [
            {
                "id": str(i.id),
                "run_date": i.run_date.isoformat(),
                "status": i.status,
                "subject": i.subject,
                "item_count": i.item_count,
                "recipient_count": i.recipient_count,
                "sent_at": i.sent_at.isoformat() if i.sent_at else None,
                "created_at": i.created_at.isoformat() if i.created_at else None,
            }
            for i in issues
        ]
    }


async def _load_issue(session: AsyncSession, issue_id: str) -> Issue:
    try:
        issue_uuid = uuid.UUID(issue_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Issue not found.")
    issue = (
        await session.execute(select(Issue).where(Issue.id == issue_uuid))
    ).scalars().first()
    if issue is None:
        raise HTTPException(status_code=404, detail="Issue not found.")
    return issue


@router.get("/api/issues/{issue_id}")
async def issue_detail(
    issue_id: str,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    issue = await _load_issue(session, issue_id)
    items = await _ordered_items(session, issue)
    return {
        "id": str(issue.id),
        "run_date": issue.run_date.isoformat(),
        "status": issue.status,
        "subject": issue.subject,
        "intro": issue.intro,
        "item_count": issue.item_count,
        "recipient_count": issue.recipient_count,
        "sent_at": issue.sent_at.isoformat() if issue.sent_at else None,
        # What the review loop did with this edition: the replies and whether
        # each was applied, the editor's note, the run's anomaly ledger, on the
        # editorial clock (the Today card's shape, for any issue).
        "review": await _review_state(session, issue, now=_utcnow()),
        "items": [
            {
                "position": it.position,
                "title": it.title,
                "url": it.url,
                "blurb": it.blurb,
                "source": it.effective_source_name or None,
                "relevance_score": it.relevance_score,
                "relevance_reason": it.relevance_reason,
                "categories": it.categories or {},
            }
            for it in items
        ],
    }


@router.get("/api/issues/{issue_id}/preview", response_class=HTMLResponse)
async def issue_preview(
    issue_id: str,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    issue = await _load_issue(session, issue_id)
    items = await _ordered_items(session, issue)
    # Show the HTML part — the form most subscribers' clients render (the
    # plain-text part is the fallback, same content). Third-party spans are
    # escaped inside render_issue_html itself. Pass a real (sample-token)
    # unsubscribe link so the preview matches the real email.
    return HTMLResponse(render_issue_html(issue, items, unsubscribe_url("preview")))


# --- Funding and Fellowships (docs/funding.md) --------------------------------


def _iso(value) -> str | None:
    return value.isoformat() if value is not None else None


def _sid(value) -> str | None:
    return str(value) if value is not None else None


@router.get("/api/funding")
async def funding_table(
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """The funding table as it stands, look-only: every opportunity with its
    derived state (``funding.state``), its stamps, its last confirming read
    and its consecutive failures, newest first; and the leads counted by
    outcome and by source. There is no write route: a line is removed by
    reply (revise) or by a correction, never from here."""
    rows = (await session.execute(
        select(FundingOpportunity)
        .order_by(FundingOpportunity.first_seen_at.desc(), FundingOpportunity.id)
    )).scalars().all()
    today = funding.today_anywhere()
    states = {r.id: funding.state(r, today) for r in rows}
    leads = (await session.execute(
        select(FundingLead.outcome, FundingLead.source, func.count())
        .group_by(FundingLead.outcome, FundingLead.source)
    )).all()
    by_outcome: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for outcome, source, n in leads:
        by_outcome[outcome] = by_outcome.get(outcome, 0) + n
        by_source[source] = by_source.get(source, 0) + n
    return {
        "today_anywhere": today.isoformat(),
        "counts": {s: sum(1 for v in states.values() if v == s)
                   for s in ("open", "closed", "dismissed")},
        "leads": {"total": sum(by_outcome.values()), "by_outcome": by_outcome,
                  "by_source": by_source},
        "opportunities": [
            {
                "id": str(r.id), "state": states[r.id], "name": r.name, "funder": r.funder,
                "kind": r.kind, "note": r.note, "url": r.url,
                "deadline": _iso(r.deadline), "deadline_quote": r.deadline_quote,
                "rolling": bool(r.rolling), "size": r.size, "length": r.length,
                "place": r.place, "fact_quotes": r.fact_quotes,
                "first_seen_at": _iso(r.first_seen_at),
                "last_read_at": _iso(r.last_read_at), "read_failures": r.read_failures or 0,
                "announced_issue_id": _sid(r.announced_issue_id),
                "reminded_issue_id": _sid(r.reminded_issue_id),
                "closed_at": _iso(r.closed_at), "closed_reason": r.closed_reason,
                "dismissed_at": _iso(r.dismissed_at),
                "deadline_history": r.deadline_history or [],
            }
            for r in rows
        ],
    }


# --- Reader comments (ai_news/comments.py) -----------------------------------


def _uuid_or_404(value: str, what: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"{what} not found.") from None


@router.get("/api/comments")
async def comment_counts(
    since: Annotated[datetime | None, Query()] = None,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Counts only, per edition: total, hidden, and posted since ``since``.
    No words, names or addresses, so the read token (a daily summary:
    "N new comments on edition X") never carries commenter text."""
    from ai_news import comments as reader_comments

    if since is not None and since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    return await reader_comments.edition_counts(session, since=since)


@router.get("/api/comments/recent")
async def list_comments(
    since: Annotated[datetime | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    _: str = Depends(require_admin_read),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """The moderation list: newest first, hidden ones included and flagged,
    with what readers wrote under ``reader_text``. Read token too (the
    maintainer's call, 2026-11-23); never an address or a subscriber id."""
    from ai_news import comments as reader_comments

    if since is not None and since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    return await reader_comments.recent_for_admin(session, since=since, limit=limit)


@router.post("/api/comments/{comment_id}/{action}")
async def moderate_comment(
    comment_id: str,
    action: Literal["hide", "unhide", "delete"],
    _: None = Depends(require_admin),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Hide (reversible), unhide, or delete (the row goes) one comment."""
    from ai_news import comments as reader_comments

    cid = _uuid_or_404(comment_id, "Comment")
    if action == "delete":
        found = await reader_comments.admin_delete(session, cid)
    else:
        found = await reader_comments.set_hidden(session, cid, action == "hide")
    if not found:
        raise HTTPException(status_code=404, detail="Comment not found.")
    logger.info("Admin: comment %s %s", cid, action)
    return {"ok": True, "id": str(cid), "action": action}


@router.post("/api/comment-authors/{author_id}/{action}")
async def moderate_comment_author(
    author_id: str,
    action: Literal["block", "unblock"],
    _: None = Depends(require_admin),
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Block an author (no more posts, and all their comments hidden) or
    unblock them (their hidden comments stay hidden)."""
    from ai_news import comments as reader_comments

    aid = _uuid_or_404(author_id, "Author")
    if not await reader_comments.set_blocked(session, aid, action == "block"):
        raise HTTPException(status_code=404, detail="Author not found.")
    logger.info("Admin: comment author %s %sed", aid, action)
    return {"ok": True, "id": str(aid), "action": action}


async def _warn_about_admin_tokens(app) -> None:
    """Say at startup why the read token is off when someone set one."""
    if config.ADMIN_READ_TOKEN_REFUSED:
        logger.warning("AINEWS_ADMIN_READ_TOKEN is set but off: %s", config.ADMIN_READ_TOKEN_REFUSED)
    if config.admin_tokens_clash():
        logger.warning(
            "AINEWS_ADMIN_READ_TOKEN equals AINEWS_ADMIN_TOKEN: the admin API "
            "answers 503 until they differ"
        )


register_feature("admin", router, on_startup=_warn_about_admin_tokens)
