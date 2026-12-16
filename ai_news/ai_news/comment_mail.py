"""Mail to the maintainer about reader comments (docs/subscribers.md, "Mail to
the maintainer"; his ask, 2026-12-09: "Could I get emailed whenever a reader
comments?").

The rule, in one place (:func:`_plan`, and :attr:`_Row.own_email`):

- **A comment gets an email of its own**, to ``MAINTAINER_EMAIL``, as soon as
  its fate is known: when the spam check has written its verdict
  (``comments.check_spam`` calls :func:`notify_due`), or
  ``comments.CHECK_LOST_AFTER`` after the post when the check was lost. That
  is a comment on the site, and a guest's comment HELD for him (the check
  didn't clear it: "unclear", "failed", "unchecked" or lost), which nobody
  else sees until he unhides it; the email says which. Read when the email
  is claimed.
- **Two kinds are only counted, never quoted**: one the spam check called
  spam, and one hidden on the panel before its email went. Each is counted in
  the next email, or, when none comes, in one email at
  ``COMMENT_NOTIFY_HIDDEN_HOUR`` (editorial time) counting those posted
  before that hour. Spam comes in bursts; a count costs one line, and a
  wrongly hidden comment is in front of him within a day.
- **At most ``COMMENT_NOTIFY_HOURLY_MAX`` emails in any hour, every attempt
  counted.** When the comments waiting don't fit in what is left of the hour
  they go together in one email; when the hour is used up they wait, and go
  together once it has room.
- **The maintainer's own comments are never mailed** (``maintainer_author_ids``).
- **Reader text never shapes the mail's headers or its links.** The subject
  is ours alone. The email is plain text, so there is no HTML to escape; a
  reader's words come only as lines quoted under ``> `` (the words can't end
  the quote: a newline in them starts another quoted line), the name only at
  the end of a line our label starts, and anything a mail program would turn
  into a link (``scheme://``, a domain in any script, an address, an IP) is
  broken with ``[:]`` / ``[.]``, on the text folded to NFKC as IDNA folds a
  host (:func:`defang`). Only our own links are clickable.

**One email at a time: claim, send, record** (``docs/state-machines.md``,
"Mail to the maintainer"). Each email is a ``CommentNotice`` row in "sending",
with its comments' ``notice_id``, committed under one lock BEFORE the Mailgun
call, and the pass claims its next email only after this one's outcome is
recorded: a pass that dies leaves at most the one email it was sending. A
send Mailgun certainly never took ("failed": no connection, or a 4xx refusal
other than 408) puts its comments back for the next pass, however long
Mailgun stays down; the cap, which counts every attempt, bounds the retries.
A send that may have gone ("unsure": a lost answer, a 5xx or 408, an error
after the request), or one a dead process left "sending", is never
repeated (a second copy would be a guess): the next email that goes says so
(:func:`_doubtful`). Its Reply-To is his own address, so a reply never
reaches the review webhook as a reply to the edition in review.

**Nothing here raises into a caller.** It runs after the comment is saved (a
background task after the response, or the web process's sweep), and every
failure is a log line naming ids only (an exception's text goes through
``mask_addresses``: a failed query's parameters can hold his address).
"""

from __future__ import annotations

import asyncio
import logging
import re
import traceback
import unicodedata
import uuid
import weakref
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import httpx
from sqlalchemy import func, or_, select, update
from sqlalchemy import text as text_sql

from integuide.privacy import mask_addresses

from ai_news import comments, config
from ai_news.models import Comment, CommentNotice, Issue

logger = logging.getLogger(__name__)

# A folded email quotes this many comments in full, then counts the rest.
BATCH_QUOTED_MAX = 20
# "AINF", "NOTI": the claim's advisory lock (see digest._SEND_LOCK_NAMESPACE).
_LOCK = (0x41494E46, 0x4E4F5449)
_HOUR = timedelta(hours=1)
# A notice still "sending" this long after its claim was stranded by a death:
# a live send ends within a minute (the client's own timeouts).
_STRANDED_AFTER = timedelta(minutes=10)
# The notice kinds the hourly cap counts: every email that was attempted.
_MAILS = ("comment", "batch", "hidden")
# A guest's comment with one of these verdicts is held for the maintainer
# (comments.check_spam: it shows only on "clean"); None is a lost check.
_HELD = (None, "unclear", "failed", "unchecked")


# --- reader text, made inert ----------------------------------------------------

# Reader text is first folded to NFKC, as IDNA folds a host name before it
# reads one ("ｅｘａｍｐｌｅ．ｃｏｍ", "evil⒈com", "Ⓒom" become plain letters, digits
# and dots), and every rule below reads the folded text. After the fold the
# only characters IDNA reads as a label's dot are "." and the ideographic one.
_DOTS = re.compile("[.\u3002]")
# Four or more numbers joined by dots: an IPv4 address, or near enough.
_DOTTED_NUMBERS = re.compile(r"\d+(?:[.\u3002]\d+){3,}")
_SCHEME = re.compile(r":(?=[/\\]{2})")
# Mailgun fills %unsubscribe_url%, %recipient.x% and the like in a message's
# body; a reader's "%name%" must reach him as typed, never as one of those.
_MAILGUN_VAR = re.compile(r"%(?=[A-Za-z_][\w.\-]*%)")
_SPACES = re.compile(r"[^\S\n]+")


def _kind(ch: str) -> str:
    return unicodedata.category(ch)[0]


def _in_label(ch: str) -> bool:
    """A letter, a digit or a combining mark in any script, or "_"."""
    return _kind(ch) in "LMN" or ch == "_"


def _host_dots(text: str) -> str:
    """Every dot a link finder would read as part of a host, as ``[.]``: one
    after a letter, digit or mark and before a label that starts with a
    letter and runs on ("example.com", "t.me", "café.com", "x.বাংলা",
    "evil.Next"; marks right after the dot are skipped). "e.g.", "3.5" and
    "v1.2" are left alone."""
    out, last = [], 0
    for m in _DOTS.finditer(text):
        i = m.start()
        if i == 0 or not _in_label(text[i - 1]):
            continue
        j = i + 1
        while j < len(text) and _kind(text[j]) == "M":
            j += 1
        if j + 1 < len(text) and _kind(text[j]) == "L" and _in_label(text[j + 1]):
            out += [text[last:i], "[.]"]
            last = i + 1
    return "".join(out) + text[last:]


def defang(text: str) -> str:
    """Reader text, folded to NFKC, with nothing a mail program will make a
    link of: every ``://`` reads ``[:]//``, every host's dot ``[.]`` (so an
    address, a bare domain and ``www.`` go too), and so does every dot of a
    run of four or more dotted numbers (an IPv4 address); and nothing
    Mailgun fills in (``%name%`` reads ``[%]name%``)."""
    text = unicodedata.normalize("NFKC", text)
    text = _SCHEME.sub("[:]", text)
    text = _MAILGUN_VAR.sub("[%]", text)
    text = _DOTTED_NUMBERS.sub(lambda m: _DOTS.sub("[.]", m.group()), text)
    return _host_dots(text)


def quoted(body: str) -> str:
    """A reader's words as lines of a quote: every line starts with ``> ``,
    so nothing they wrote can pass for a line of ours, and a run of spaces
    is one space, so a line can't be padded out to put chosen words at the
    start of the next wrapped line."""
    return "\n".join(f"> {_SPACES.sub(' ', line).strip()}".rstrip()
                     for line in defang(body).split("\n"))


def _inline(text: str) -> str:
    """Reader text on one line of ours (a name): defanged, one line."""
    return re.sub(r"\s+", " ", defang(text)).strip()


# --- what is due, and the plan --------------------------------------------------


@dataclass
class _Row:
    """What an email says about one comment: plain data, read in the claim."""

    id: uuid.UUID
    issue_id: uuid.UUID
    run_date: date
    name: str
    guest: bool
    body: str
    created_at: datetime
    verdict: str | None
    hidden: bool

    @property
    def held(self) -> bool:
        """A guest's comment waiting on the maintainer (the check didn't clear it)."""
        return self.hidden and self.guest and self.verdict in _HELD

    @property
    def own_email(self) -> bool:
        """It gets an email of its own: on the site, or held for him."""
        return not self.hidden or self.held


@dataclass
class _Plan:
    kind: str
    quoted: list[_Row]
    counted: list[_Row] = field(default_factory=list)
    notice_id: uuid.UUID | None = None
    claimed_at: datetime | None = None
    # Earlier emails that may not have reached him (unsure, or stranded), since
    # the last that did: (emails, comments they quoted).
    doubtful: tuple[int, int] = (0, 0)
    subject: str = ""
    text: str = ""


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _morning(now: datetime) -> datetime:
    """Today's ``COMMENT_NOTIFY_HIDDEN_HOUR`` on the editorial clock, in UTC."""
    local = now.astimezone(config.EDITORIAL_TZ)
    at = local.replace(hour=config.COMMENT_NOTIFY_HIDDEN_HOUR, minute=0, second=0, microsecond=0)
    return at.astimezone(timezone.utc)


def _plan(own: list[_Row], counted: list[_Row], *, room: int, now: datetime,
          counted_today: bool) -> _Plan | None:
    """THE rule (the module docstring): the next email, or None.

    ``own`` (each gets its own email) and ``counted`` are the due comments,
    oldest first; ``room``
    is how many more emails the hour allows; ``counted_today`` says the
    morning count already went today."""
    if room <= 0:
        return None
    if own:
        if len(own) <= room:
            # One email each, oldest first; the counted ones ride on this one.
            return _Plan("comment", own[:1], counted)
        return _Plan("batch", own, counted)
    morning = _morning(now)
    if counted and now >= morning and not counted_today:
        before = [row for row in counted if row.created_at < morning]
        if before:
            return _Plan("hidden", [], before)
    return None


# One claim at a time in this process (the web process is one worker: every
# check's task and the sweep share it), on any database; per event loop,
# because an asyncio.Lock belongs to the loop it was first used on.
_claim_locks: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _claim_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _claim_locks.get(loop)
    if lock is None:
        lock = _claim_locks[loop] = asyncio.Lock()
    return lock


async def _claim(now: datetime) -> _Plan | None:
    """Choose the next email and claim it: a notice in "sending" and its
    comments' ``notice_id``, committed before it is sent. One claim at a time:
    an in-process lock, and on Postgres an advisory lock for any other
    process, so two passes (a check finishing during the sweep) can't both
    read the same room or claim the same comment; the claiming UPDATE
    re-checks ``notice_id IS NULL`` all the same."""
    async with _claim_lock():
        return await _claim_locked(now)


async def _claim_locked(now: datetime) -> _Plan | None:
    from ai_news.db import session_scope

    async with session_scope() as session:
        conn = await session.connection()
        if conn.dialect.name == "postgresql":
            await session.execute(text_sql("SELECT pg_advisory_xact_lock(:a, :b)"),
                                  {"a": _LOCK[0], "b": _LOCK[1]})
        mine = await comments.maintainer_author_ids(session)
        found = (
            await session.execute(
                select(Comment, Issue.run_date)
                .join(Issue, Issue.id == Comment.issue_id)
                .where(
                    Comment.notice_id.is_(None),
                    or_(Comment.spam_verdict.is_not(None),
                        Comment.created_at < now - comments.CHECK_LOST_AFTER),
                    or_(Comment.author_id.is_(None), Comment.author_id.not_in(list(mine))),
                    # "skipped" is his own post, also under an address he no
                    # longer uses (comments_routes: the check skips his).
                    or_(Comment.spam_verdict.is_(None), Comment.spam_verdict != "skipped"),
                )
                .order_by(Comment.created_at, Comment.id)
            )
        ).all()
        if not found:
            return None
        rows = [
            _Row(id=c.id, issue_id=c.issue_id, run_date=run_date, name=c.display_name,
                 guest=c.author_id is None, body=c.body, created_at=_aware(c.created_at),
                 verdict=c.spam_verdict, hidden=c.hidden_at is not None)
            for c, run_date in found
        ]
        attempts = await _notices_since(session, now - _HOUR, _MAILS)
        counted = await _notices_since(session, _morning(now), ("hidden",), went=True)
        plan = _plan([r for r in rows if r.own_email], [r for r in rows if not r.own_email],
                     room=config.COMMENT_NOTIFY_HOURLY_MAX - attempts, now=now,
                     counted_today=counted > 0)
        if plan is None:
            return None
        notice = CommentNotice(created_at=now, kind=plan.kind, quoted=len(plan.quoted),
                               counted=len(plan.counted), outcome="sending")
        session.add(notice)
        await session.flush()
        ids = [r.id for r in plan.quoted + plan.counted]
        claimed = await session.execute(
            update(Comment)
            .where(Comment.id.in_(ids), Comment.notice_id.is_(None))
            .values(notice_id=notice.id)
            .execution_options(synchronize_session=False)
        )
        if claimed.rowcount != len(ids):
            raise RuntimeError("another pass claimed these comments first")
        plan.notice_id, plan.claimed_at = notice.id, now
        plan.doubtful = await _doubtful(session, now)
        plan.subject, plan.text = render(plan)
    return plan


async def _notices_since(session, since: datetime, kinds: tuple[str, ...], *,
                         went: bool = False) -> int:
    """Notices of ``kinds`` claimed since ``since``: every attempt, or with
    ``went`` only those that weren't refused outright."""
    query = select(func.count(CommentNotice.id)).where(
        CommentNotice.created_at >= since, CommentNotice.kind.in_(kinds))
    if went:
        query = query.where(CommentNotice.outcome != "failed")
    return (await session.execute(query)).scalar_one()


async def _doubtful(session, now: datetime) -> tuple[int, int]:
    """Emails that may not have reached him since the last that did ("sent"
    or "logged"): "unsure" ones, and "sending" ones a death stranded. Never
    sent again, so the next email says so (each is mentioned until one
    goes)."""
    went = (
        await session.execute(
            select(func.max(CommentNotice.created_at)).where(
                CommentNotice.kind.in_(_MAILS),
                CommentNotice.outcome.in_(("sent", "logged")))
        )
    ).scalar_one()
    query = select(func.count(CommentNotice.id),
                   func.coalesce(func.sum(CommentNotice.quoted), 0)).where(
        CommentNotice.kind.in_(_MAILS),
        or_(CommentNotice.outcome == "unsure",
            (CommentNotice.outcome == "sending")
            & (CommentNotice.created_at < now - _STRANDED_AFTER)),
    )
    if went is not None:
        query = query.where(CommentNotice.created_at > went)
    emails, quoted_n = (await session.execute(query)).one()
    return int(emails), int(quoted_n)


# --- the email ------------------------------------------------------------------


def _edition(d: date) -> str:
    return f"{d.day} {d:%B %Y}"


def _when(dt: datetime) -> str:
    """"9 Dec, 2:03 pm Sydney time": the edition calendar's clock, as the page."""
    local = dt.astimezone(config.EDITORIAL_TZ)
    place = config.EDITORIAL_TIMEZONE.rsplit("/", 1)[-1].replace("_", " ")
    return (f"{local.day} {local:%b}, {local.hour % 12 or 12}:{local:%M} "
            f"{'am' if local.hour < 12 else 'pm'} {place} time")


_VERDICT = {
    "clean": "not spam",
    "unclear": "unsure",
    "failed": "no answer (an error or a timeout)",
    "unchecked": "off",
    "overruled": "overruled on the panel",
    None: "lost to a restart",
}


def _who(row: _Row) -> str:
    return "someone who isn't a subscriber" if row.guest else "a subscriber"


def _link(row: _Row) -> str:
    return f"{config.APP_BASE_URL}/archive/{row.issue_id}#c-{row.id.hex[:12]}"


def _panel() -> str:
    return f"{config.APP_BASE_URL}/admin#comments-card"


_HELD_LINE = "Held for you: nobody else sees it until you unhide it on the panel."


def _counted_line(counted: list[_Row], *, alone: bool = False) -> str:
    """The count of comments the email doesn't quote: never their words or names."""
    if not counted:
        return ""
    spam = sum(1 for r in counted if r.verdict == "spam")
    rest = len(counted) - spam
    parts = ([f"{spam} hidden as spam by the check"] if spam else []) + (
        [f"{rest} hidden on the panel"] if rest else [])
    n = len(counted)
    came = f"{n} comment{'s' if n != 1 else ''} came in that nobody can see"
    lead = (f"Since the last of these emails, up to {config.COMMENT_NOTIFY_HIDDEN_HOUR} am "
            f"today, {came}" if alone else f"Also, since the last of these emails, {came}")
    return f"{lead}: {' and '.join(parts)}. If one is real, unhide it on the panel: {_panel()}"


def _doubtful_line(doubtful: tuple[int, int]) -> str:
    emails, n = doubtful
    if not emails:
        return ""
    about = f" about {n} comment{'s' if n != 1 else ''}" if n else ""
    return (f"Also: {emails} earlier email{'s' if emails != 1 else ''}{about} may not have "
            "reached you (Mailgun's answer was lost, so it wasn't sent again). Those comments "
            f"are on the panel: {_panel()}")


_FOOTER = (
    "--\nAI News emails you each reader comment, on the site or held for you, at "
    "most {cap} emails an hour (past that they come together). Comments the spam "
    "check calls spam are only counted. Web addresses in a reader's words are "
    "broken with [.] so none is a link."
)


def render(plan: _Plan) -> tuple[str, str]:
    """(subject, plain text) for one email. Reader text appears only as
    quoted lines and at the end of a ``Name:`` line, defanged; the subject
    is built from our own values (a date, a count) alone."""
    footer = _FOOTER.format(cap=config.COMMENT_NOTIFY_HOURLY_MAX)
    tails = [line for line in (_counted_line(plan.counted, alone=not plan.quoted),
                               _doubtful_line(plan.doubtful)) if line]
    if plan.kind == "comment":
        row = plan.quoted[0]
        edition = _edition(row.run_date)
        if row.held:
            subject = f"[ai_news] Reader comment held for you on the {edition} edition"
            opening = (f"Someone who isn't a subscriber commented on the {edition} edition, "
                       "and the spam check didn't clear it.")
            where = f"{_HELD_LINE}\nTo show it: {_panel()}"
        else:
            subject = f"[ai_news] New reader comment on the {edition} edition"
            opening = f"A reader commented on the {edition} edition, and it is on the site."
            act = "To hide it" if row.guest else "To hide it or block the author"
            where = f"On the page: {_link(row)}\n{act}: {_panel()}"
        parts = [
            opening,
            "\n".join([
                f"Posted: {_when(row.created_at)}, by {_who(row)}",
                f"Spam check: {_VERDICT.get(row.verdict, row.verdict)}",
                f"Name: {_inline(row.name)}",
            ]),
            quoted(row.body),
            where,
        ]
    elif plan.kind == "batch":
        n = len(plan.quoted)
        held = sum(1 for r in plan.quoted if r.held)
        subject = f"[ai_news] {n} new reader comments"
        parts = [
            f"{n} reader comments came in. They come in one email because more were "
            f"waiting than the limit of {config.COMMENT_NOTIFY_HOURLY_MAX} emails an hour "
            "allows one each."
            + (f" {held} of them {'is' if held == 1 else 'are'} held for you (marked): "
               "nobody else sees those until you unhide them on the panel." if held else "")
        ]
        # Held ones first: they wait on him, so none falls past the quoted 20.
        rows = sorted(plan.quoted, key=lambda r: not r.held)
        for i, row in enumerate(rows[:BATCH_QUOTED_MAX], 1):
            parts.append(
                f"{i}. On the {_edition(row.run_date)} edition, {_when(row.created_at)}, "
                f"by {_who(row)}. Name: {_inline(row.name)}\n"
                f"{_HELD_LINE if row.held else _link(row)}\n{quoted(row.body)}"
            )
        if n > BATCH_QUOTED_MAX:
            parts.append(f"And {n - BATCH_QUOTED_MAX} more, on the panel.")
        parts.append(f"To hide, show or block: {_panel()}")
    else:
        n = len(plan.counted)
        subject = f"[ai_news] {n} reader comment{'s' if n != 1 else ''} hidden"
        parts = []
    return subject, "\n\n".join(parts + tails + [footer]) + "\n"


# --- send, and record how it went -----------------------------------------------


def enabled() -> bool:
    """An email goes from here: switched on (production's default), an
    address to send it to, and Mailgun configured."""
    return bool(config.COMMENT_NOTIFY and config.MAINTAINER_EMAIL and config.has_mailgun())


def _refused(status: int | None) -> bool:
    """Mailgun's answer says the message certainly didn't go: a 4xx (a bad
    key, a bad request, 429's slow down), but not 408, a timeout on its side
    after which it may have gone. A 5xx may have landed too."""
    return status is not None and 400 <= status < 500 and status != 408


async def _deliver(plan: _Plan) -> str:
    """"sent", "logged" (no email goes from here), "failed" (Mailgun certainly
    never took it: the comments go back) or "unsure" (it may have gone:
    never repeated)."""
    if not enabled():
        return "logged"
    try:
        from integuide.email import MailgunClient

        from ai_news.monitoring import delivery_failed

        client = MailgunClient()
    except Exception as exc:  # noqa: BLE001 — no request went
        logger.warning("Comment mail %s not sent (%s, before any request); it is tried again",
                       plan.notice_id, type(exc).__name__)
        return "failed"
    try:
        # Reply-To his own inbox: a reply to our From would reach the review
        # webhook (the Mailgun catch-all), where a tokenless reply from him is
        # read as a reply to the edition in review, and "Approved" sends it.
        result = await client.send(to=config.MAINTAINER_EMAIL, subject=plan.subject,
                                   text=plan.text, reply_to=config.MAINTAINER_EMAIL)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        logger.warning("Comment mail %s not delivered (%s); it is tried again",
                       plan.notice_id, type(exc).__name__)
        return "failed"
    except Exception as exc:  # noqa: BLE001 — the request may have gone
        logger.error("Comment mail %s may not have been delivered (%s); it is not sent again, "
                     "and the next email says so", plan.notice_id, type(exc).__name__)
        return "unsure"
    if not delivery_failed(client, result):
        return "sent"
    status = getattr(client, "last_status", None)
    if _refused(status):
        logger.warning("Comment mail %s refused by Mailgun (%s); it is tried again",
                       plan.notice_id, status)
        return "failed"
    logger.error("Comment mail %s may not have been delivered (Mailgun answered %s); "
                 "it is not sent again, and the next email says so", plan.notice_id, status)
    return "unsure"


def _log_failure(what: str) -> None:
    """An unexpected exception, with its traceback, every address masked."""
    logger.error("Comment mail: %s\n%s", what, mask_addresses(traceback.format_exc()))


async def _finish(plan: _Plan, outcome: str) -> None:
    """Record the outcome; a "failed" send hands its comments back. If this
    write fails the notice stays "sending": accounted for, never re-sent."""
    from ai_news.db import session_scope

    try:
        async with session_scope() as session:
            await session.execute(
                update(CommentNotice).where(CommentNotice.id == plan.notice_id)
                .values(outcome=outcome, finished_at=comments._utcnow())
            )
            failing_since = None
            if outcome == "failed":
                await session.execute(
                    update(Comment).where(Comment.notice_id == plan.notice_id)
                    .values(notice_id=None).execution_options(synchronize_session=False)
                )
                failing_since = await _failing_since(session)
    except Exception:  # noqa: BLE001
        _log_failure(f"{plan.notice_id}: its outcome ({outcome}) could not be recorded")
        return
    logger.info("Comment mail %s (%s: %d quoted, %d counted): %s", plan.notice_id, plan.kind,
                len(plan.quoted), len(plan.counted), outcome)
    if failing_since is not None and plan.claimed_at - _aware(failing_since) > _HOUR:
        logger.error("Comment mail has failed for over an hour (notice %s): its comments wait "
                     "for Mailgun, and are on the panel", plan.notice_id)


async def _failing_since(session) -> datetime | None:
    """When the run of "failed" sends began: the first since the last email
    that wasn't refused outright."""
    last = (
        await session.execute(
            select(func.max(CommentNotice.created_at)).where(
                CommentNotice.kind.in_(_MAILS), CommentNotice.outcome != "failed")
        )
    ).scalar_one()
    query = select(func.min(CommentNotice.created_at)).where(
        CommentNotice.kind.in_(_MAILS), CommentNotice.outcome == "failed")
    if last is not None:
        query = query.where(CommentNotice.created_at > last)
    return (await session.execute(query)).scalar_one()


async def notify_due(now: datetime | None = None) -> None:
    """Send what is due, one email at a time: each claimed before it goes and
    recorded before the next is claimed. Stops at the first email that didn't
    go. Never raises an Exception (a cancellation still propagates)."""
    # Each claim counts against the cap, so the cap bounds the loop too.
    for _ in range(config.COMMENT_NOTIFY_HOURLY_MAX):
        try:
            plan = await _claim(now or comments._utcnow())
        except Exception:  # noqa: BLE001 — nothing was claimed; the next pass retries
            _log_failure("the claim failed; nothing was sent")
            return
        if plan is None:
            return
        try:
            outcome = await _deliver(plan)
        except Exception as exc:  # noqa: BLE001 — unknown: it may have gone
            logger.error("Comment mail %s may not have been delivered (%s); it is not sent "
                         "again, and the next email says so", plan.notice_id, type(exc).__name__)
            outcome = "unsure"
        await _finish(plan, outcome)
        if outcome not in ("sent", "logged"):
            return


async def run_sweeper(stop: asyncio.Event) -> None:
    """The web process's loop: a pass every ``COMMENT_NOTIFY_SWEEP_S`` until
    ``stop`` is set, for what no check's answer triggers (a lost check, a
    fold waiting on the hour, a retry, the morning count)."""
    logger.info("Comment mail sweep running (every %ss)", config.COMMENT_NOTIFY_SWEEP_S)
    while True:
        try:
            await asyncio.wait_for(stop.wait(), timeout=config.COMMENT_NOTIFY_SWEEP_S)
            return
        except asyncio.TimeoutError:
            pass
        try:
            await notify_due()
        except Exception:  # noqa: BLE001 — notify_due never raises; the loop outlives a bug
            _log_failure("a sweep pass failed")
