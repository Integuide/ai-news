"""Author thank-you notes — tell a featured story's author, with approval.

After the digest actually ships, this step drafts a short, clearly-automated
"your article was featured in today's edition" email to the individual authors
of the edition's stories, where a **published** contact address can be found
(``provider.discover_author_contacts`` — a search-tier web_search/web_fetch
call with a deliberately conservative bar; no address → no note). The drafts
are cold outreach, so **nothing sends without the maintainer's explicit reply
approval**:

1. ``propose_author_notes`` (called post-send, SAVEPOINT-guarded, best-effort)
   stores each draft as a PENDING :class:`AuthorNote` and emails the batch to
   ``REVIEW_EMAIL`` — recipient, where the address was found, and the exact
   subject/body — under an ``[ai-notes#<token>]`` subject marker.
2. The maintainer replies in their own words; the inbound webhook
   (``server/review_routes.py``) routes the reply here by its token and
   ``apply_author_note_approval`` sends exactly the approved notes — from the
   dedicated notes domain (``AUTHOR_NOTES_MAILGUN_DOMAIN``) so cold-outreach
   complaints can't touch the digest domain's reputation — then acks the
   outcome back to the maintainer. Reading the reply is
   ``provider.interpret_note_approval``'s job, with the word-list parser
   ``parse_approval`` as its fallback: the regex only knew the phrasings
   somebody had enumerated, and a plain "Sounds good!" read as no decision
   (2026-09-05). A reply that asks for a change to the drafts gets it — the
   reading returns the revised bodies, ``_checked_edit`` validates every one
   before any is applied, and a refusal holds the whole batch rather than
   sending either the bad rewrite or the draft the maintainer wanted changed.
3. **No reply = nothing sends**, and a batch older than
   ``AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS`` expires ("featured today" must be
   true when the note lands). The deliberate opposite of the digest review's
   silence-ships default: silence must never cold-email a stranger.

Volume guards: one note per (item, recipient) ever — every co-author with a
published address gets their own note (2026-08-25 reviewer ask), capped at
``AUTHOR_NOTES_MAX_PER_ITEM`` per story, and an item with any note is never
re-proposed — a per-person cooldown (``AUTHOR_NOTES_COOLDOWN_DAYS``, keyed on the
address AND the folded author name, :func:`author_key`), and a
per-edition cap (``AUTHOR_NOTES_MAX_PER_DAY``). Recipient guards in code, on top of the
prompt's rules: syntactic validity and a role-inbox blocklist — a wrong or
shared recipient is the worst failure mode, so every rejection is a silent
skip listed in the approval email, never a send.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import secrets
import unicodedata
from datetime import datetime, timedelta, timezone

import httpx
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import set_committed_value

from html import escape

from ai_news import config
from ai_news.models import AuthorNote, AuthorNoteStatus, Issue, Item
from ai_news.monitoring import delivery_failed, send_checked
from integuide.privacy import mask_email
from ai_news.restore_hold import refuse_while_held

logger = logging.getLogger(__name__)

# Send failures that prove the request never reached Mailgun, so releasing a
# note's claim for a retry can't double it. Anything else (a read timeout, a
# dropped response) may follow an accepted send.
_NEVER_REACHED_MAILGUN = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_aware(dt: datetime | None) -> datetime | None:
    """SQLite hands back naive datetimes; treat those as UTC (the house rule)."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# Shared/role inboxes we must never cold-email even when the discovery model
# returns one — the note is addressed to a person, and a newsroom alias draws
# exactly the spam complaint the approval gate exists to prevent. Matched on
# the exact lowercased localpart, plus a substring catch for no-reply variants.
_ROLE_LOCALPARTS = frozenset({
    "press", "info", "contact", "contacts", "hello", "admin", "support",
    "sales", "media", "team", "office", "enquiries", "inquiries", "help",
    "news", "newsroom", "newsdesk", "tips", "editor", "editors", "editorial",
    "pr", "comms", "communications", "marketing", "webmaster", "postmaster",
    "jobs", "careers", "security", "abuse", "privacy", "legal", "feedback",
    "mail", "email", "subscriptions", "newsletter",
})


def _reject_reason(email: str) -> str | None:
    """Why ``email`` may not receive a note, or None when it's acceptable."""
    from integuide.email import is_valid_email_format

    if not is_valid_email_format(email):
        return "not a valid email address"
    local = email.split("@", 1)[0].lower()
    if local in _ROLE_LOCALPARTS or "reply" in local or "notification" in local:
        return "a shared/role inbox, not a personal address"
    return None


# --- The note itself ----------------------------------------------------------


def _one_line(s: str | None, limit: int) -> str:
    """Collapse model-/feed-derived text to one clamped line — these strings
    ride into email headers and our own email body, so no newlines survive."""
    return " ".join((s or "").split())[:limit].strip()


_NOTE_STYLE = (
    "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,"
    "sans-serif;font-size:15px;line-height:1.55;color:#1f2328"
)
_NOTE_LINK_STYLE = "color:#0b57a4"
_SIGNOFF = (
    "This is an automated note, sent once — you're not on any mailing "
    "list, and you won't hear from us again unless another of your "
    "articles is featured. You can reply directly to reach the editor."
)


def _article_href(item: Item) -> str | None:
    """The item's stored (third-party, unvalidated) URL, if it's http(s) —
    the same allowlist every other surface applies before an ``href``."""
    from ai_news.digest import _href

    return _href(item.url)


def build_note(item: Item, issue: Issue, author_name: str) -> tuple[str, str, str]:
    """The (subject, text body, HTML body) of one thank-you note — a
    deterministic template.

    Deliberately templated, not model prose: the email announces itself as
    automated in the first line it's read with, so nobody spends time on what
    they think is a personal letter — and the personal content is the blurb,
    which a real editor pass DID write about their piece. The edition link is
    built from our own issue id (the check-in precedent, never model text);
    the article link is the item's own stored URL (2026-08-25 reviewer ask:
    "link the article they published directly"), http(s)-allowlisted before
    it becomes an ``href``. The HTML part carries both as real hyperlinks
    (the other half of that ask); the text part keeps each URL on its own
    line for clients that auto-linkify. Both are stored at draft time so
    what the reviewer approves is byte-for-byte what sends.
    """
    title = _one_line(item.title, 200)
    name = _one_line(author_name, 100)
    greeting = f"Hi {name}," if name else "Hi,"
    edition_url = f"{config.APP_BASE_URL}/archive/{issue.id}"
    article_url = (item.url or "").strip()
    subject = "Your article was featured in Integuide AI News"
    if title:
        subject = f'"{_one_line(item.title, 80)}" was featured in Integuide AI News'

    from ai_news.digest import _blurb_text, blurb_html

    blurb = (_blurb_text(item) or "").strip()

    lines = [
        greeting,
        "",
        f'Your article "{title}" was featured in today\'s edition of the '
        "Integuide AI News digest.",
    ]
    if article_url:
        lines += ["", "Your article:", f"  {article_url}"]
    lines += ["", "The edition:", f"  {edition_url}"]
    if blurb:
        lines += [
            "",
            "It was introduced with this blurb:",
            "",
            f'  "{blurb}"',
        ]
    lines += [
        "",
        "Thanks for doing work worth sharing!",
        "",
        _SIGNOFF,
        "",
        "All the best,",
        "Integuide AI News",
        config.APP_BASE_URL,
    ]

    # The HTML part: the same content with the links as links. The title,
    # blurb, and article URL are third-party/model text → escaped; the
    # article href goes through the http(s) allowlist (an unsafe URL renders
    # as plain escaped text, never an href); the edition/site URLs are ours.
    art_href = _article_href(item)
    title_html = escape(title) or "your article"
    if art_href:
        title_html = (
            f'<a href="{escape(art_href, quote=True)}" '
            f'style="{_NOTE_LINK_STYLE}">{title_html}</a>'
        )
    edition_a = (
        f'<a href="{escape(edition_url, quote=True)}" '
        f'style="{_NOTE_LINK_STYLE}">today\'s edition</a>'
    )
    site_a = (
        f'<a href="{escape(config.APP_BASE_URL, quote=True)}" '
        f'style="{_NOTE_LINK_STYLE}">{escape(config.APP_BASE_URL)}</a>'
    )
    paras = [
        escape(greeting),
        f"Your article &ldquo;{title_html}&rdquo; was featured in {edition_a} "
        "of the Integuide AI News digest.",
    ]
    if article_url and not art_href:
        paras.append(f"Your article: {escape(article_url)}")
    if blurb:
        paras.append("It was introduced with this blurb:")
        paras.append(
            '<blockquote style="margin:0 0 14px 1em;padding-left:1em;'
            'border-left:3px solid #d0d7de;color:#444">'
            f'&ldquo;{blurb_html(item, link_style=_NOTE_LINK_STYLE)}&rdquo;'
            "</blockquote>"
        )
    paras += [
        "Thanks for doing work worth sharing!",
        f'<span style="color:#6a737d">{escape(_SIGNOFF)}</span>',
        f"All the best,<br>Integuide AI News<br>{site_a}",
    ]
    # Same wrapper as render_issue_html: an explicit charset so the em dashes
    # and curly quotes survive when the mail is saved or forwarded outside
    # Mailgun's MIME headers.
    html = (
        '<!doctype html><html><head><meta charset="utf-8"></head><body>'
        f'<div style="{_NOTE_STYLE}">'
        + "".join(
            # A blockquote is its own block, never nested inside a <p>.
            p if p.startswith("<blockquote") else f'<p style="margin:0 0 14px">{p}</p>'
            for p in paras
        )
        + "</div></body></html>"
    )
    return subject, "\n".join(lines), html


def _notes_client():
    """A MailgunClient pointed at the dedicated notes domain (when configured).

    MailgunClient reads env vars at __init__; the notes domain/From are our
    config overlay on the same account-level API key. With no notes domain set
    the notes ride the main domain — fine for testing, documented as
    set-it-for-real-use in DEPLOY.md.
    """
    from integuide.email import MailgunClient

    client = MailgunClient()
    if config.AUTHOR_NOTES_MAILGUN_DOMAIN:
        client.domain = config.AUTHOR_NOTES_MAILGUN_DOMAIN
        client.from_address = (
            config.AUTHOR_NOTES_FROM
            or f"Integuide AI News <editor@{client.domain}>"
        )
    elif config.AUTHOR_NOTES_FROM:
        client.from_address = config.AUTHOR_NOTES_FROM
    return client


# --- Step 1: discover + draft + ask for approval ------------------------------


async def _expire_stale_pending(session: AsyncSession) -> int:
    """Flip PENDING notes past the approval window to EXPIRED.

    Run at both ends (propose time and approval time) so a stale batch can
    neither send late nor linger PENDING forever feeding the cooldown.

    One compare-and-set UPDATE, ``WHERE status = 'pending'`` re-checked at
    write time. Finalize runs this in a transaction that lasts minutes of
    discovery, and it used to load the PENDING rows, then write EXPIRED over
    them by id: a note the approval loop sent and committed in between ended
    EXPIRED with ``sent_at`` set (2026-11-07 audit, SUB-11). Now a note the
    loop has claimed (SENDING, committed before its send) is no longer PENDING,
    and on Postgres a claim still uncommitted makes this wait and re-check."""
    now = _utcnow()
    cutoff = now - timedelta(hours=config.AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS)
    n = (
        await session.execute(
            update(AuthorNote)
            .where(
                AuthorNote.status == AuthorNoteStatus.PENDING,
                AuthorNote.created_at < cutoff,
            )
            .values(status=AuthorNoteStatus.EXPIRED, decided_at=now)
            .execution_options(synchronize_session="fetch")
        )
    ).rowcount
    if n:
        logger.info("Author notes: expired %d stale pending note(s)", n)
    return n


# Words that say nothing about WHICH person a name is ("Dr. Jane Doe" is Jane
# Doe). Initials are dropped separately (any one-letter word).
_NAME_NOISE = frozenset({"dr", "prof", "professor", "mr", "mrs", "ms", "mx", "phd"})


def author_key(name: str | None) -> str:
    """A person's name folded for the cooldown: case, accents, punctuation,
    initials and honorifics dropped, so "Dr. Jane Q. Doe" and "jane doe" are
    one key. "" when nothing is left (no name → the address alone keys).
    Deliberately loose: a false match only skips a thank-you (listed with its
    reason in the approval email); a miss cold-emails a person twice."""
    # Accents off, then every non-letter (punctuation, digits, space) is a
    # word break — but a spacing vowel sign stays inside its word (Devanagari
    # and friends; a \w-based split broke names apart at those).
    folded = "".join(
        c for c in unicodedata.normalize("NFKD", name or "")
        if not unicodedata.combining(c)
    ).casefold()
    folded = "".join(
        c if unicodedata.category(c)[0] in "LM" else " " for c in folded
    )
    return " ".join(
        w for w in folded.split() if len(w) > 1 and w not in _NAME_NOISE
    )


async def _recently_noted(session: AsyncSession) -> tuple[set[str], set[str]]:
    """``(addresses, author keys)`` inside the cooldown window (sent, still
    pending, or claimed for a send that may have gone out). Keyed on the
    person as well as the address (2026-10-03, the 09-25 retro's observation):
    the 09-25 batch thanked an author noted on 09-11, at a second address from
    the same personal site — a per-address cooldown can't see that."""
    if config.AUTHOR_NOTES_COOLDOWN_DAYS <= 0:
        return set(), set()
    cutoff = _utcnow() - timedelta(days=config.AUTHOR_NOTES_COOLDOWN_DAYS)
    rows = (
        await session.execute(
            select(
                AuthorNote.recipient_email, AuthorNote.author_name,
                AuthorNote.created_at,
            ).where(
                AuthorNote.status.in_([
                    AuthorNoteStatus.PENDING, AuthorNoteStatus.SENDING,
                    AuthorNoteStatus.SENT,
                ])
            )
        )
    ).all()
    recent = [
        (email, name) for email, name, created in rows
        if (_as_aware(created) or _utcnow()) >= cutoff
    ]
    return (
        {email.lower() for email, _ in recent},
        {key for _, name in recent if (key := author_key(name))},
    )


async def propose_author_notes(
    session: AsyncSession,
    issue: Issue,
    provider,
    *,
    client=None,
) -> dict:
    """Draft the edition's author notes and email them for approval.

    Called after a real send (the issue is SENT and in inboxes — never notify
    an author about an edition a reviewer might still rewrite). Best-effort by
    design and SAVEPOINT-guarded by the caller: any failure here must never
    matter to the digest, which already shipped. Returns a summary dict for
    the log.
    """
    if not config.author_notes_enabled():
        return {"drafted": 0, "skipped": []}
    if config.AUTHOR_NOTES_MAX_PER_DAY <= 0:
        # An honest off-switch: with a zero cap nothing could ever draft, so
        # spending the discovery call would be pure waste.
        return {"drafted": 0, "skipped": []}
    await _expire_stale_pending(session)

    from ai_news.digest import _ordered_items

    items = await _ordered_items(session, issue)
    skipped: list[tuple[str, str]] = []  # (title, reason) → the approval email
    candidates: list[Item] = []
    for it in items:
        if not (it.author or "").strip():
            continue  # no byline — not even worth listing as skipped
        candidates.append(it)
    if not candidates:
        logger.info("Author notes: no bylined items in issue %s", issue.run_date)
        return {"drafted": 0, "skipped": []}

    # One batch per item ever — an item re-proposed (finalize retry, manual
    # re-send) is silently skipped, not re-drafted, even if a co-author was
    # skipped last time (a re-run must never re-thank the ones already sent).
    already = {
        row
        for row in (
            await session.execute(
                select(AuthorNote.item_id).where(
                    AuthorNote.item_id.in_([it.id for it in candidates])
                )
            )
        ).scalars()
    }
    candidates = [it for it in candidates if it.id not in already]
    if not candidates:
        return {"drafted": 0, "skipped": []}

    # One discovery call PER STORY (2026-08-25): with the co-author cap at 100
    # a single batch-wide tool loop would carry every paper's search results
    # in one context, so each story gets its own call and its own search/
    # fetch budget. A call that fails degrades to no contacts for that story
    # only (the provider returns [] on error) — the other stories still draft.
    # Bounded concurrency (``AUTHOR_NOTES_DISCOVERY_CONCURRENCY``): the calls
    # are independent multi-minute tool loops, and running them strictly in
    # series would hold the finalize flock for the SUM of them.
    sem = asyncio.Semaphore(config.AUTHOR_NOTES_DISCOVERY_CONCURRENCY)

    async def _discover(it: Item) -> tuple[str, list]:
        item_id = str(it.id)
        async with sem:
            try:
                contacts = await provider.discover_author_contacts([
                    {"item_id": item_id, "title": it.title or "",
                     "url": it.url, "author": it.author or ""}
                ])
            except Exception:
                logger.exception(
                    "Author-contact discovery failed for item %s", item_id
                )
                contacts = []
        # Keep only this story's entries — a stray id from the model can't
        # attach a contact to a different paper.
        return item_id, [c for c in contacts if c.item_id == item_id]

    by_item: dict[str, list] = dict(
        await asyncio.gather(*(_discover(it) for it in candidates))
    )

    cooldown, cooldown_authors = await _recently_noted(session)
    token = secrets.token_urlsafe(12)
    now = _utcnow()
    notes: list[AuthorNote] = []
    batch_recipients: set[str] = set()
    batch_authors: set[str] = set()
    for it in candidates:
        title = _one_line(it.title, 120) or it.url
        found = by_item.get(str(it.id)) or []
        if not found:
            skipped.append((title, "no published individual address found"))
            continue
        # Every co-author with a published address gets their own note
        # (2026-08-25 reviewer ask), each guarded like a single recipient;
        # an item's skips are listed per address so the approval email says
        # why a named co-author is missing.
        item_notes = 0
        item_emails: set[str] = set()
        for contact in found:
            email = contact.email.strip().lower()
            if email in item_emails:
                continue  # the discovery call listed the same address twice
            item_emails.add(email)
            who = f"{title} ({email})"
            reason = _reject_reason(email)
            if reason:
                skipped.append((who, f"found but it is {reason}"))
                continue
            person = author_key(contact.author_name)
            if email in cooldown or person in cooldown_authors:
                skipped.append((
                    who,
                    "already thanked within the last "
                    f"{config.AUTHOR_NOTES_COOLDOWN_DAYS} days"
                    + ("" if email in cooldown else " (at another address)"),
                ))
                continue
            if email in batch_recipients or person in batch_authors:
                skipped.append((
                    who,
                    "already gets a note in this batch"
                    + ("" if email in batch_recipients else " (at another address)"),
                ))
                continue
            if item_notes >= config.AUTHOR_NOTES_MAX_PER_ITEM:
                skipped.append((
                    who,
                    f"over the per-story co-author cap "
                    f"({config.AUTHOR_NOTES_MAX_PER_ITEM})",
                ))
                continue
            if len(notes) >= config.AUTHOR_NOTES_MAX_PER_DAY:
                skipped.append((who, "over today's note cap"))
                continue
            subject, body, body_html = build_note(it, issue, contact.author_name)
            note = AuthorNote(
                issue_id=issue.id,
                item_id=it.id,
                position=len(notes) + 1,
                author_name=_one_line(contact.author_name, 200),
                recipient_email=email,
                address_source=_one_line(contact.found_at, 300),
                subject=subject,
                body=body,
                body_html=body_html,
                status=AuthorNoteStatus.PENDING,
                approval_token=token,
                created_at=now,
            )
            session.add(note)
            notes.append(note)
            batch_recipients.add(email)
            if person:
                batch_authors.add(person)
            item_notes += 1

    if not notes:
        logger.info(
            "Author notes: nothing to propose for %s (%d candidate(s), all skipped)",
            issue.run_date, len(candidates),
        )
        return {"drafted": 0, "skipped": [r for _, r in skipped]}
    await session.flush()

    await _send_approval_email(issue, notes, skipped, token, client=client)
    logger.info(
        "Author notes: drafted %d note(s) for %s (awaiting approval)",
        len(notes), issue.run_date,
    )
    return {"drafted": len(notes), "skipped": [r for _, r in skipped]}


async def _send_approval_email(
    issue: Issue,
    notes: list[AuthorNote],
    skipped: list[tuple[str, str]],
    token: str,
    *,
    client=None,
) -> None:
    """The maintainer's approval digest: every draft in full, plus the skips.

    Sent from the MAIN domain (it's maintainer mail, like the review preview);
    only the approved notes later ride the dedicated notes domain. Best-effort
    — a failed approval email just means an unapproved (and eventually
    expiring) batch, never an unsent digest.
    """
    from integuide.email import MailgunClient

    hours = config.AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS
    lines = [
        "AUTHOR THANK-YOU NOTES — nothing sends without your approval.",
        f"{len(notes)} draft note(s) to the authors of today's stories are "
        "below. Just reply in your own words — \"sounds good\" sends every "
        "note; \"1 and 3\" or \"all except 2\" sends a subset; \"no\" sends "
        "none."
        # Only offered when a reader that can ACT on it is configured. With the
        # LLM off, the fallback parser cannot see an edit request at all: it
        # would match "send them" and mail the drafts with the wording the
        # maintainer asked to change still in them (#604 review).
        + (" You can also ask for a change (\"send them, but drop the blurb "
           "quote\") — the revision is applied and sent, and the outcome email "
           "quotes what actually went out."
           if config.AUTHOR_NOTES_LLM_APPROVAL else ""),
        f"No reply = nothing is sent; this batch expires in {hours} hours.",
        "",
    ]
    for note in notes:
        lines += [
            f"{note.position}. To: {note.recipient_email}"
            + (f"  ({note.author_name})" if note.author_name else ""),
            f"   Address found: {note.address_source or 'no detail given'}",
            f"   Subject: {note.subject}",
            "   " + "-" * 57,
        ]
        lines += [f"   {ln}" for ln in note.body.splitlines()]
        lines += ["   " + "-" * 57, ""]
    if skipped:
        lines += ["Skipped today (no note drafted):"]
        lines += [f"- {title}: {reason}" for title, reason in skipped]
        lines += [""]
    lines += [
        "(Shown as plain text; the notes also carry an HTML part with the "
        "article and edition links as hyperlinks. Notes send from "
        + (config.AUTHOR_NOTES_MAILGUN_DOMAIN or "the main Mailgun domain")
        + "; author replies go to "
        + (config.AUTHOR_NOTES_REPLY_TO or "nowhere — set AUTHOR_NOTES_REPLY_TO")
        + ".)",
    ]
    subject = (
        f"[AI News] Author thank-you notes for approval — {issue.run_date} "
        f"[ai-notes#{token}]"
    )
    await send_checked(
        client or MailgunClient(),
        to=config.REVIEW_EMAIL,
        subject=subject,
        text="\n".join(lines),
        what=f"author-notes approval email for {issue.run_date}",
    )


# --- Step 2: parse the reply + send the approved notes ------------------------

# What counts as a note number: a bare 1-3 digit token, or an INCLUSIVE range
# of two — "1-3", "1–3", "1 to 3", "1 through 3" (2026-09-02; "1-3" used to
# read as {1, 3}). Three digits with a trailing boundary on EVERY pattern
# (2026-08-25 review): with the per-day cap at 200, positions >= 100 are
# reachable, and a two-digit pattern with no trailing boundary read "all
# except 100" as "except 10" — withholding note 10 and cold-emailing the one
# recipient the maintainer excluded. Note 1000+ is unreachable (the cap), so
# \d{1,3} is exact. Every pattern below embeds ``_ATOM`` with the same three
# groups (range lo, range hi, single) so ``_atom_numbers`` reads them all.
_ATOM = (
    r"(?<!\d)(?:(\d{1,3})[ \t]*(?:[-–]|\bto\b|\bthrough\b|\bthru\b)[ \t]*(\d{1,3})"
    r"|(\d{1,3}))(?!\d)"
)
_NUM_RE = re.compile(r"\b" + _ATOM + r"\b")
# Every way a reply says "don't send" — shared by the exclusion and decline
# patterns so they can't drift. "not send" covers "do not", "let's not",
# "please not": with only the literal "do not send", "let's not send them"
# read as "send them" (approve-all); "can't send them yet" still did (#744).
_NEGATED_SEND = (
    r"(?:don|won|can|shouldn|wouldn|couldn)'?t\s+send|cannot\s+send|"
    r"not\s+send|never\s+send"
)
# Numbers named as exclusions: "all except 2", "skip 2", "don't send 2", "not 3".
_EXCLUDE_NUM_RE = re.compile(
    r"(?:except|excluding|(?:all|everything|everyone)\s+but|but\s+not|"
    + _NEGATED_SEND + r"|skip|drop|minus|without|"
    r"other\s+than|apart\s+from|not)\s+(?:number\s+|#|no\.?\s*)?" + _ATOM,
    re.IGNORECASE,
)
# Numbers named in an explicit APPROVAL context: "send 1", "yes to 1",
# "approve 3". These outrank a decline word elsewhere in the sentence
# ("yes to 1, no to 2"). \D{0,8} tolerates "send number 3" but stops at any
# intervening digit, so "send 1 and 3" approves 1 here and 3 as a bare number.
_APPROVE_NUM_RE = re.compile(
    r"(?:send|approve|include|ship|yes\s+to|ok\s+to)\D{0,8}?" + _ATOM,
    re.IGNORECASE,
)
# Digit runs that are plainly NOT note numbers are blanked before any pattern
# runs (``_note_number_text``): times and dates (10:30, 25/08, 2026-08-25,
# 08-25), decimals (1.5), thousands (1,000), money and percentages ($5, 20%),
# and any 4+ digit run (years, phone numbers, ids) — "meeting at 10:30, send
# all" used to send notes 10 and 30 only. A two-number hyphen/en-dash run
# ("1-3") survives as the range candidate; an unspaced short list ("1,3")
# survives as two numbers.
_NUMBER_RUN_RE = re.compile(
    r"(?:[$£€][ \t]?)?\d+(?:(?:[ \t]?[-–][ \t]?|[:/.,])\d+)*(?:[ \t]?%)?"
)
_RUN_SPLIT_RE = re.compile(r"[ \t]?[-–][ \t]?|[:/.,]")
_RUN_SEP_RE = re.compile(r"[-–:/.,]")
# "sounds good" / "let's send" / "good to send" (2026-10-03, the 09-11 and
# 10-02 retros' ask): the maintainer's actual approvals since 09-05, word for
# word, and the approval email itself promises '"sounds good" sends every
# note'. The LLM reader carries them; this is the outage fallback, and it
# read the 09-05 "Sounds good, let's send!" as no decision (both notes
# expired). Safe to widen: a decline word and any named number are read
# before this pattern is consulted.
_APPROVE_ALL_RE = re.compile(
    r"\b(send\s+(?:all|both|them|it|everything)|all|both|yes|yep|approve[d]?|"
    r"ok(?:ay)?|looks\s+good|sounds\s+good|good\s+to\s+(?:go|send)|"
    r"let'?s\s+send|lgtm|go\s+ahead|ship\s+(?:it|them))\b",
    re.IGNORECASE,
)
_DECLINE_RE = re.compile(
    r"\b(no|none|nope|" + _NEGATED_SEND + r"|"
    r"skip\s+(?:all|them|these)|reject|hold)\b",
    re.IGNORECASE,
)

# The approval email's own first line. A reply that quotes the email without
# ">"-prefixing (some mobile clients, forwards, the body-html webhook
# fallback) survives the conservative quote-strip, and the quoted draft list
# ("1. To: …") is full of in-range digits — parsing past this sentinel could
# read a bare "no" as "send all". Everything from the sentinel on is OUR text,
# never the maintainer's reply.
_APPROVAL_SENTINEL = "AUTHOR THANK-YOU NOTES"
# Clamp on the stored reply — the retro needs the maintainer's note, not an
# unbounded pasted forward.
_APPROVAL_REPLY_MAX_CHARS = 4000
# The quote HEADER a client puts above the quoted approval email — Outlook's
# From:/Sent:/To:/Subject: block and its separators, and the Gmail/Apple
# attribution line ("On Tue, Aug 25, 2026 at 7:15 AM … wrote:", handled
# below). The route's quote-strip drops the attribution only when a
# ">"-quoted line follows it; the un-prefixed quote the sentinel exists for
# leaves it in place, above the sentinel — and its date/time digits are
# in-range note numbers: "send all" over a 40-note batch parsed as
# {7, 15, 25} (sent three notes, DECLINED the other 37). Everything from the
# header on is the client's, never the maintainer's.
_QUOTE_HEADER_LINE_RE = re.compile(
    r"^(?:(?:From|Sent|Date|To|Cc|Subject):\s"
    r"|-{2,}\s*Original Message\s*-{2,}\s*$"
    r"|_{5,}\s*$)",
    re.IGNORECASE,
)
_ATTRIB_TAIL_RE = re.compile(r"\b(?:wrote|sent):\s*$", re.IGNORECASE)
# The opener must carry a date: "On Tue, Aug 25…", "On 25 Aug…", "On 2026-08-25…".
# A bare "^On\b" ate the maintainer's own "On reflection, send 1 and 2." when the
# next line happened to end "wrote:" (2026-09-02 review).
_ATTRIB_START_RE = re.compile(
    r"^On\s+(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\b|\d{1,4}\b"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b)",
    re.IGNORECASE,
)
_QUOTE_SEPARATOR_RE = re.compile(r"^(?:-{2,}\s*Original Message\s*-{2,}|_{5,})\s*$", re.IGNORECASE)


def _stamp_reply(notes, body: str) -> None:
    """Keep the maintainer's own words on every note of the batch.

    APPENDS rather than overwrites: the unparsed path invites a second reply
    ("reply again with 'send all'"), and the first reply — the one with the
    feedback in it — must survive the verdict that follows. Clamped as a
    whole so a pasted forward can't grow the row without bound.
    """
    text = _reply_own_text(body)
    if not text:
        return
    for n in notes:
        prior = (n.approval_reply or "").strip()
        joined = f"{prior}\n\n---\n{text}" if prior else text
        n.approval_reply = joined[:_APPROVAL_REPLY_MAX_CHARS]


def _reply_own_text(body: str) -> str:
    """The reply minus any quoted copy of the approval email itself — and
    minus the quote header dangling at the end of what's left (see
    ``_QUOTE_HEADER_LINE_RE``)."""
    text = (body or "").split(_APPROVAL_SENTINEL, 1)[0]
    lines = text.rstrip().splitlines()
    while lines:
        last = lines[-1].strip()
        if not last:
            lines.pop()
            continue
        if _QUOTE_HEADER_LINE_RE.match(last):
            # A header BLOCK (From:/Sent:/To:/Subject: — at least two lines, or
            # a separator line) is quote chrome; a lone "To: be clear, not 3"
            # is the maintainer's own sentence and stays (2026-09-02 review).
            start = len(lines) - 1
            while start > 0 and _QUOTE_HEADER_LINE_RE.match(lines[start - 1].strip()):
                start -= 1
            run = lines[start:]
            if len(run) >= 2 or any(_QUOTE_SEPARATOR_RE.match(l.strip()) for l in run):
                del lines[start:]
                continue
            break
        if _ATTRIB_TAIL_RE.search(last):
            # "On <date>, <who> wrote:" — Gmail wraps a long one onto a
            # second or third line, so walk back up to two lines above the
            # "wrote:" line (three lines in all, never across a blank one)
            # to the "On …" opener. A line that merely ends "wrote:" with no
            # opener above it is the maintainer's own words and stays.
            start = len(lines) - 1
            while (
                not _ATTRIB_START_RE.match(lines[start].strip())
                and start > 0
                and len(lines) - start < 3
                and lines[start - 1].strip()
            ):
                start -= 1
            if _ATTRIB_START_RE.match(lines[start].strip()):
                del lines[start:]
                continue
        break
    return "\n".join(lines).strip()


# Typographic apostrophes (’ ‘ ʼ ′) → "'" before any reply pattern runs.
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u2032": "'"})


def _note_number_text(text: str) -> str:
    """``text`` with every digit run that cannot be a note number blanked out
    (see ``_NUMBER_RUN_RE``). Blanks are spaces, so word boundaries and the
    approval/decline phrases around them are untouched."""

    text = re.sub(r"#(?=\d)", "", text)  # "#1-#3" reads as "1-3"
    # A phone types typographic apostrophes, and every pattern here spells
    # them ASCII: "don’t send them" missed the decline pattern and matched
    # "send them" — the fallback sent a batch the maintainer refused.
    text = text.translate(_APOSTROPHES)

    def _keep(m: re.Match) -> str:
        run = m.group(0)
        if run[0] in "$£€" or run.endswith("%"):
            return " "
        parts = _RUN_SPLIT_RE.split(run)
        if any(len(p) >= 4 or (len(p) > 1 and p[0] == "0") for p in parts):
            return " "  # a year / phone number / id, or a zero-padded date part
        if len(parts) == 1:
            return run
        seps = _RUN_SEP_RE.findall(run)
        if all(s == "," for s in seps):
            # Thousands (1,000; 12,345,678) — every group after the first is
            # exactly three digits; anything else ("1,3") is an unspaced list.
            return " " if all(len(p) == 3 for p in parts[1:]) else run
        if len(parts) == 2 and seps[0] in "-–":
            return run  # the range candidate the patterns read
        return " "  # 10:30, 25/08, 1.5, 1-3-5 …

    return _NUMBER_RUN_RE.sub(_keep, text)


class _AmbiguousRange(Exception):
    """A range whose end is past the pending positions, or runs backwards —
    a garbled reading, never silently clamped."""


def _atom_numbers(matches, every: set[int], *, bare: bool = False) -> set[int]:
    """The pending positions named by ``_ATOM`` matches: singles filtered to
    ``every``, ranges expanded inclusively (also filtered). Raises
    ``_AmbiguousRange`` for a range that overreaches or runs backwards.

    ``bare=True`` is the unattached-number sweep, where a hyphenated pair
    that starts PAST every pending position is incidental prose, not a
    garbled range — "the GPT-4-5 note is fine, send all" over a 3-note batch,
    or "9-11 was the odd one" — and is skipped rather than voiding the whole
    decision (2026-09-02 review). A pair that overlaps the pending positions
    ("1-9" over five) stays ambiguous either way, and a pair attached to an
    approval or exclusion word is always read strictly.
    """
    out: set[int] = set()
    top = max(every) if every else 0
    for m in matches:
        lo, hi, single = m.group(1), m.group(2), m.group(3)
        if single is not None:
            if int(single) in every:
                out.add(int(single))
            continue
        lo, hi = int(lo), int(hi)
        if bare and lo > top:
            continue
        if lo > hi or hi > top:
            raise _AmbiguousRange(f"{lo}-{hi}")
        out |= {n for n in range(lo, hi + 1) if n in every}
    return out


def parse_approval(body: str, positions: set[int]) -> set[int] | None:
    """The maintainer's reply → the subset of ``positions`` to send, or None.

    ``positions`` is the set of note positions actually still pending — not
    ``1..n`` — so a retry after a partial send failure still resolves ("send
    all" on a remaining ``{2}`` sends note 2). ``None`` = no decision could
    be read (nothing sends; the ack email says so). An empty set is an
    explicit "send none".

    Number semantics: numbers name notes TO SEND — a bare number or an
    inclusive range ("1-3", "1 to 3"; a range that runs past the pending
    positions or backwards is a garbled reading → ``None``, never clamped) —
    while times, dates, decimals, thousands, money, percentages and 4+ digit
    runs are never note numbers (``_note_number_text``); numbers attached to
    an exclusion word ("all except 2", "skip 2") subtract; numbers attached to
    an approval verb ("yes to 1") are the strongest signal. A decline word
    ("no", "don't send") wins over BARE numbers — "no, 2 of these are wrong"
    must not send note 2 — but a decline word next to bare numbers with no
    approval verb is treated as ambiguous → ``None``, so a garbled reading
    stays recoverable (declining outright would decide the batch). Anything
    unreadable degrades to no-decision, never to a send: this parser's
    failure mode must always be silence.
    """
    text = _note_number_text(_reply_own_text(body))
    if not text.strip():
        return None
    every = set(positions)

    try:
        excluded = _atom_numbers(_EXCLUDE_NUM_RE.finditer(text), every)
        # Exclusions subtract FIRST: "don't send 2" also contains the substring
        # "send 2", which must not read as an approval of note 2.
        approved = _atom_numbers(_APPROVE_NUM_RE.finditer(text), every) - excluded
        bare = _atom_numbers(_NUM_RE.finditer(text), every, bare=True) - excluded - approved
    except _AmbiguousRange as exc:
        logger.warning("Author-notes approval names an unreadable range (%s) — "
                       "treating the reply as no decision", exc)
        return None
    # "send all 40" / "all 3 look good" over exactly that many pending notes:
    # the count is not a position (2026-09-02 review) — drop it and let the
    # approve-all / exclusion reading below decide ("send all 40 except 2").
    # This runs BEFORE the decline branch: "send all 40 but don't send 12"
    # trips the decline word, and with the count still in ``approved`` that
    # branch sent note 40 alone and DECLINED the other 39 (2026-09-02 review).
    m = re.search(r"\b(?:all|both)\s+(\d{1,3})\b", text, re.IGNORECASE)
    if m and int(m.group(1)) == len(every):
        approved.discard(int(m.group(1)))
        bare.discard(int(m.group(1)))
    # Decline is consulted BEFORE the approve-all pattern on purpose: "don't
    # send them" contains "send them", and the costly mistake is a send the
    # maintainer refused — a mis-read decline keeps the safe default.
    if _DECLINE_RE.search(text):
        if approved:
            return approved  # "yes to 1, no to 2"
        if bare:
            return None  # "no, 2 of these are wrong" — ambiguous, ask again
        if excluded:
            return every - excluded  # "don't send 2"
        return set()
    positive = approved | bare
    if positive:
        return positive
    if excluded:
        return every - excluded
    if _APPROVE_ALL_RE.search(text):
        return every
    return None


# --- Reading the reply with an LLM, and the edits it may ask for --------------

# Every http(s) URL in a note body. Trailing sentence punctuation is excluded so
# "see https://x.org/a." doesn't read the full stop as part of the URL — the
# same shape the digest's own link scanner uses. Used for rendering, where only
# a real scheme can become an ``href``.
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
# Everything a MAIL CLIENT will turn into a link, which is a wider net than the
# one above: Gmail and friends autolink a bare "www.evil.example/x", a
# "host.tld/path" with no scheme at all, and an email address. The URL wall
# checks THIS set, so "must never carry a link we didn't put there" means what
# it says — a scheme-anchored check let a schemeless host through (#604 review).
# A bare host needs a path or a "www." to count, so ordinary prose ("i.e. the
# eval.") isn't read as a link; over-refusing here is cheap anyway (the batch
# stays PENDING for a reply), under-refusing mails a stranger a link we never
# wrote.
_LINKISH_IN_TEXT_RE = re.compile(
    r"""(?xi)
    https?://[^\s<>"'\)\]]+                     # a real scheme
    | www\.[^\s<>"'\)\]]+                      # www.host[/path]
    | [\w.+-]+@[\w-]+\.[\w.-]+                  # an email address
    | \b[a-z0-9-]+(?:\.[a-z0-9-]+)+/[^\s<>"'\)\]]*   # host.tld/path
    """
)
# Anything that looks like a tag or a code fence in a body that must be plain
# text. The revised body is escaped before it becomes HTML, so markup here
# would render as visible junk rather than as an injection — but a model
# returning HTML means it misread the brief, and a note is not the place to
# find out. A closing ">" is required so an honest "if a < b" (or an
# angle-bracketed address, whose "<ada@" can't start a tag name) isn't refused
# as markup (#604 review). Defence in depth either way — the body is escaped
# before it becomes HTML — so a false NEGATIVE here costs nothing.
_MARKUP_IN_TEXT_RE = re.compile(
    r"<\s*/?\s*[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]{0,300})?\s*/?>|```"
)
# The one piece of the template a reply-edit may not remove. These are cold
# emails to strangers; the note announcing itself as automated in the line it is
# read with is what keeps that honest (``_SIGNOFF``), and a rewrite now sends
# with nobody seeing it first. Dropping it is a decision about what this channel
# IS, so it belongs in ``build_note`` behind a commit — not in one morning's
# reply. Loose on wording ("auto-generated" is fine) so an honest reword passes.
_AUTOMATED_DISCLOSURE_RE = re.compile(r"automat(?:ed|ic)|auto-generated", re.IGNORECASE)


class _EditRefused(Exception):
    """A rewritten note failed validation — the batch holds rather than sends.

    Sending the UNEDITED draft would ignore an instruction the maintainer
    actually gave, and sending the bad rewrite is worse; so a refusal means
    nothing sends and the maintainer is asked again (the recoverable outcome —
    the notes stay PENDING).
    """


def _urls_in(text: str) -> set[str]:
    """Real http(s) URLs — what can become an ``href`` when we render."""
    return {u.rstrip(".,;:!?") for u in _URL_IN_TEXT_RE.findall(text or "")}


_LINK_HOST_RE = re.compile(r"^((?:https?://)?[^/]*)(.*)$", re.IGNORECASE | re.DOTALL)


def _linkish_in(text: str) -> set[str]:
    """Everything a mail client would linkify — what the URL wall compares.

    Case-folded on the scheme and host only (those ARE case-insensitive), never
    on the path: "/AbC" and "/abc" are different pages, and a rewrite that
    changes one to the other would ship a dead link (#605 review).
    """
    out = set()
    for u in _LINKISH_IN_TEXT_RE.findall(text or ""):
        head, tail = _LINK_HOST_RE.match(u.rstrip(".,;:!?")).groups()
        out.add(head.lower() + tail)
    return out


def _html_from_text(text: str) -> str:
    """A plain-text note body → the HTML part, built entirely by us.

    Only used for an EDITED note (an untouched one keeps ``build_note``'s
    crafted HTML). Deliberately plainer than the template's: paragraphs split
    on blank lines, newlines inside one become ``<br>``, everything is escaped,
    and a URL becomes an ``href`` only through the same http(s) allowlist every
    other surface uses. We never render model markup — the model returns text,
    and the markup is ours.
    """
    from ai_news.digest import _href

    def _linkify(raw_line: str) -> str:
        """One left-to-right pass over the RAW line, escaping as it goes.

        Deliberately not "escape, then substitute each URL": our own template
        puts ``APP_BASE_URL`` in the sign-off AND ``APP_BASE_URL/archive/<id>``
        above it, so one URL is a prefix of the other — substituting them one
        at a time rewrites the inside of the anchor it just built.
        """
        out: list[str] = []
        pos = 0
        for m in _URL_IN_TEXT_RE.finditer(raw_line):
            url, trail = m.group(0), ""
            while url and url[-1] in ".,;:!?":
                url, trail = url[:-1], url[-1] + trail
            out.append(escape(raw_line[pos:m.start()]))
            href = _href(url)
            out.append(
                f'<a href="{escape(href, quote=True)}" '
                f'style="{_NOTE_LINK_STYLE}">{escape(url)}</a>'
                if href else escape(url)  # non-http(s): printed, never linked
            )
            out.append(escape(trail))
            pos = m.end()
        out.append(escape(raw_line[pos:]))
        return "".join(out)

    paras = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        rendered = "<br>".join(_linkify(ln) for ln in lines)
        paras.append(f'<p style="margin:0 0 14px">{rendered}</p>')
    return (
        '<!doctype html><html><head><meta charset="utf-8"></head><body>'
        f'<div style="{_NOTE_STYLE}">' + "".join(paras) + "</div></body></html>"
    )


def _checked_edit(note: AuthorNote, edit) -> tuple[str, str]:
    """Validate one rewrite against ``note`` and return its (subject, body).

    Pure — the caller mutates only once EVERY edit in the batch has passed, so
    a refusal on note 3 can't leave notes 1 and 2 half-rewritten (and can't
    cost us the reply text ``_stamp_reply`` just recorded).

    Every check raises ``_EditRefused`` rather than degrading — this is the one
    path where model prose reaches a stranger's inbox, so the guards are walls,
    not hints:

    - a body that is empty or over ``AUTHOR_NOTES_EDIT_MAX_CHARS``;
    - a body carrying HTML/markdown markup (it was asked for plain text);
    - a body that no longer says the note is automated — see
      ``_AUTOMATED_DISCLOSURE_RE``;
    - **anything link-shaped the draft did not already contain** — the model may
      keep, move or drop the article/edition links it was given, but a note that
      cold-emails a stranger must never carry a link we didn't put there.
      Exact on the path and case-folded on the host (a one-letter change to a
      host is a different site; a case change to a path is a different page),
      matched on ``_LINKISH_IN_TEXT_RE``, not on a real scheme: mail clients
      autolink "www.evil.example/x" and bare "host.tld/path" too.
    """
    body = (edit.body or "").strip()
    if not body:
        raise _EditRefused(f"note #{note.position}: the revised body was empty")
    if len(body) > config.AUTHOR_NOTES_EDIT_MAX_CHARS:
        raise _EditRefused(
            f"note #{note.position}: the revised body is "
            f"{len(body)} chars (max {config.AUTHOR_NOTES_EDIT_MAX_CHARS})"
        )
    if _MARKUP_IN_TEXT_RE.search(body):
        raise _EditRefused(
            f"note #{note.position}: the revised body contains markup, not plain text"
        )
    if not _AUTOMATED_DISCLOSURE_RE.search(body):
        raise _EditRefused(
            f"note #{note.position}: the revised body no longer says the note is "
            "automated (that disclosure is what keeps this cold outreach honest — "
            "changing it is a template change, not a reply edit)"
        )
    added = _linkish_in(body) - _linkish_in(note.body)
    if added:
        raise _EditRefused(
            f"note #{note.position}: the revised body adds a link that wasn't in "
            f"the draft ({sorted(added)[0][:120]})"
        )
    subject = (_one_line(edit.subject, 300) if edit.subject else "") or note.subject
    return subject, body


def _apply_edit(note: AuthorNote, subject: str, body: str) -> str:
    """Write a validated rewrite onto ``note``; returns a one-line description
    of what changed (empty when it changed nothing), for the outcome ack."""
    changed = []
    if subject != note.subject:
        note.subject = subject
        changed.append("subject")
    if body != note.body:
        note.body = body
        # The stored HTML must match the stored text — ``body_html`` is what
        # actually sends as the rich part, and a stale one would deliver the
        # pre-edit wording to any client that prefers HTML (most of them).
        note.body_html = _html_from_text(body)
        changed.append("body")
    return (
        f"#{note.position} to {note.recipient_email}: {' + '.join(changed)} revised"
        if changed else ""
    )


# The words that make a numbered reply an approval of the WHOLE batch rather
# than of just the numbers it names ("send them all, especially 1 and 3" vs
# "send 1 and 3"). Deliberately narrower than ``_APPROVE_ALL_RE``: "yes to 1
# and 3" carries an approval word, but it names two notes, not the batch.
_WHOLE_BATCH_RE = re.compile(r"\b(all|both|everything|them|each)\b", re.IGNORECASE)


def approves_whole_batch(body: str) -> bool:
    """Does the reply's own text carry a whole-batch word (``_WHOLE_BATCH_RE``)?

    Feeds ``reconcile_readings``' superset veto: a reading that sends MORE
    notes than a numbers-only reply named is overruled, unless a word like
    "all"/"them" says the numbers were emphasis rather than the list.
    """
    return bool(_WHOLE_BATCH_RE.search(_note_number_text(_reply_own_text(body))))


def explicit_exclusions(body: str, positions: set[int]) -> set[int]:
    """The positions the reply names as exclusions in so many words.

    The same `_EXCLUDE_NUM_RE` pass `parse_approval` runs ("all except 2",
    "skip 2", "don't send 2"), exposed on its own so `reconcile_readings` can
    tell "the parser withheld note 2 because the reply SAID so" from "the
    parser simply didn't name it". Only the first justifies overruling the
    model. An unreadable range degrades to no exclusions — this is a veto, and
    a veto that fires on a garbled reading would block sends nobody objected to.
    """
    try:
        return _atom_numbers(
            _EXCLUDE_NUM_RE.finditer(_note_number_text(_reply_own_text(body))),
            set(positions),
        )
    except _AmbiguousRange:
        return set()


def reconcile_readings(
    decision: set[int] | None, reading, *,
    excluded: set[int] | None = None, whole_batch: bool = False,
) -> tuple:
    """(parser decision, LLM reading) → ``(decision, edits, read_note)``.

    Pure, and the single definition of the precedence rule — ``_apply_approval``
    and ``scripts/walkthrough_author_notes.py`` both call it, so the trace can't
    drift from what actually runs. ``excluded`` is the set of positions the reply
    names as exclusions in so many words (``explicit_exclusions``);
    ``whole_batch`` says whether it carries a word like "all"/"them"
    (``approves_whole_batch``).

    The **LLM leads**: it is what reads casual approval ("Sounds good!"), an
    exclusion in prose ("not the one to Ben"), or a request to change the drafts.
    ``parse_approval`` is the fallback for every case the reading abstains on or
    can't be reached for (``reading is None``), which keeps a model outage on
    exactly the pre-LLM behaviour.

    **Every disagreement resolves to ``None``**, never to an action neither
    reader clearly asked for. ``None`` is the one recoverable outcome: the notes
    stay PENDING and a fresh reply still works, where a send is irreversible mail
    to a stranger and a decline permanently loses the thank-yous (an item with
    any note is never re-proposed). The four conflicts, each found by the #604
    review except the first:

    1. a "send" reading over a reply whose own words carry an explicit decline
       (``decision == set()``) — a decline word reads as reliably to a regex as
       to a model;
    2. a "send" reading that includes a position the reply **named** as an
       exclusion ("all except 2"). Numbers are where the regex is strongest, and
       mailing someone the maintainer named is this module's worst failure — the
       three-digit-boundary incident was exactly that. Only this direction: a
       reading that sends FEWER notes than the parser is the prose-exclusion case
       the LLM exists to catch, and must keep working;
    3. a "decline" reading over a parser that read an approval — same rule, other
       side. Losing the notes forever on a hallucinated decline is not the safe
       default just because nothing goes out;
    4. a reply that asked for a change the reading could not deliver
       (``edit_requested`` with no usable edits). Without this the reply fell
       through to ``parse_approval``, which cannot see edit requests: "send them,
       but drop the blurb quote" matched "send them" and mailed the drafts with
       the blurb quote still in them;
    5. a "send" reading that is a strict superset of the numbers a reply named
       with no whole-batch word (#605 review): "send 1 and 3" read as {1, 2, 3}
       mails note 2 to someone the maintainer never approved. Numbers are where
       the regex is strongest, so the reading only gets to widen a numbered
       list when the reply also says "all"/"them"/"both" — "send them all,
       especially 1 and 3" parses as {1, 3} too, and there the reading is
       right. A same-set or narrower reading is untouched (rule 2's direction).

    ``read_note`` is the reading's one line for the outcome ack — carried on the
    nothing-sent paths too, so an unexpected outcome is explained.
    """
    excluded = excluded or set()

    def _no_decision(log: str, told: str, *args) -> tuple:
        logger.warning("author-notes approval: " + log, *args)
        return None, [], told

    if reading is None:
        return decision, [], ""
    if reading.action == "unclear":
        if reading.edit_requested:
            return _no_decision(
                "the reply asks for a change the reading could not make — "
                "treating it as no decision so the parser can't send the "
                "drafts unchanged",
                "You asked for a change I couldn't make, so NOTHING was sent — "
                "the drafts are untouched and still pending. "
                + (reading.summary or ""),
            )
        return decision, [], reading.summary
    if reading.action == "decline":
        if decision:
            return _no_decision(
                "the reading declined but the reply parses as an approval of "
                "%s — treating it as no decision", 
                "Your reply reads as a decline to me but parses as an approval, "
                "so I did nothing rather than throw the batch away.",
                sorted(decision),
            )
        return set(), [], reading.summary
    # "send"
    if decision == set():
        return _no_decision(
            "the reading said send %s but the reply carries an explicit "
            "decline — treating it as no decision",
            "Your reply reads as an approval to me but carries a decline "
            "word, so I did nothing rather than guess.",
            reading.positions,
        )
    overridden = excluded & set(reading.positions)
    if overridden:
        return _no_decision(
            "the reading wants to send %s, which the reply names as an "
            "exclusion — treating it as no decision",
            "Your reply excludes "
            + ", ".join(f"#{n}" for n in sorted(overridden))
            + " but also reads as approving it, so I did nothing rather than "
            "mail someone you ruled out.",
            sorted(overridden),
        )
    if decision and not whole_batch and set(reading.positions) > decision:
        return _no_decision(
            "the reading wants to send %s but the reply named only %s and no "
            "whole-batch word — treating it as no decision",
            "Your reply names "
            + ", ".join(f"#{n}" for n in sorted(decision))
            + " but reads to me as approving more than that, so I did nothing "
            "rather than mail someone you didn't name.",
            sorted(reading.positions), sorted(decision),
        )
    if reading.edit_requested and not reading.edits:
        return _no_decision(
            "the reply asks for a change the reading produced no body for — "
            "treating it as no decision",
            "You asked for a change I couldn't make, so NOTHING was sent — "
            "the drafts are untouched and still pending. "
            + (reading.summary or ""),
        )
    return set(reading.positions), list(reading.edits), reading.summary


async def _read_reply_with_llm(notes: list[AuthorNote], body: str):
    """The LLM's reading of the reply, or None to leave it to the parser.

    Best-effort in every direction: disabled by config, no API key, an outage,
    a garbled answer — all return None, and ``parse_approval`` then decides
    exactly as it did before this call existed.
    """
    if not config.AUTHOR_NOTES_LLM_APPROVAL:
        return None
    from ai_news.llm.provider import get_provider

    payload = [
        {
            "position": n.position,
            "recipient_email": n.recipient_email,
            "author_name": n.author_name,
            "subject": n.subject,
            "body": n.body,
        }
        for n in notes
    ]
    try:
        return await get_provider().interpret_note_approval(
            _reply_own_text(body), payload
        )
    except Exception:
        logger.warning(
            "author-notes approval reading raised; falling back to the "
            "deterministic parser", exc_info=True,
        )
        return None


# Per approval token: the replies queued or being applied (by a hash of their
# text), and the lock that runs them one at a time. A 200-note batch sends for
# minutes, and a Mailgun webhook that times out is REDELIVERED — a second apply
# on the same token would re-query PENDING and double-send every note the
# first loop hadn't reached. Process-local is enough: the app runs a single
# worker (see /admin's RunManager) and the pipeline never calls this.
_IN_FLIGHT: dict[str, set[str]] = {}
_TOKEN_LOCKS: dict[str, asyncio.Lock] = {}


async def apply_author_note_approval(
    session: AsyncSession,
    *,
    token: str,
    sender: str | None,
    body: str,
    notes_client=None,
    ack_client=None,
) -> dict | None:
    """Act on a reply to an approval email — see ``_apply_approval``.

    Serialises per token. A reply whose exact text is already queued or being
    applied (a Mailgun redelivery) returns ``{"in_progress": True}`` without
    sending or acking. A DIFFERENT reply waits its turn and is then applied
    against whatever is still pending, with its own ack: it used to be
    dropped, with no ack, no stamp and no keep, so a correction sent while the
    first reply was still sending vanished (2026-11-07 audit, SUB-5). The turn
    ends with a commit, so the next reply reads this one's decisions.
    """
    digest = hashlib.sha256((body or "").encode("utf-8")).hexdigest()
    queued = _IN_FLIGHT.setdefault(token, set())
    if digest in queued:
        logger.warning(
            "Author-notes approval for token %s… is already being applied — "
            "ignoring the replayed reply", token[:6],
        )
        return {"sent": 0, "declined": 0, "in_progress": True}
    queued.add(digest)
    lock = _TOKEN_LOCKS.setdefault(token, asyncio.Lock())
    try:
        async with lock:
            outcome = await _apply_approval(
                session, token=token, sender=sender, body=body,
                notes_client=notes_client, ack_client=ack_client,
            )
            await session.commit()
            return outcome
    finally:
        queued.discard(digest)
        if not queued:  # nobody else holds or waits on this token's lock
            _IN_FLIGHT.pop(token, None)
            _TOKEN_LOCKS.pop(token, None)


async def apply_approval_in_background(
    *, token: str, sender: str | None, body: str
) -> None:
    """The inbound webhook's hand-off: run the approval in its own session
    AFTER the webhook has answered 200. Inline, a long send loop outlived
    Mailgun's delivery timeout and the retry raced the still-running first
    apply. A reply the approval can't act on (non-reviewer From, token
    matching no batch) is kept as a contact message, exactly as the inline
    path used to keep it — nothing is dropped."""
    from email.utils import parseaddr

    from ai_news.db import session_scope
    from ai_news.models import ContactKind, ContactMessage

    try:
        async with session_scope() as session:
            outcome = await apply_author_note_approval(
                session, token=token, sender=sender, body=body
            )
            # The reply-reading call bills to this webhook, not to a pipeline
            # run: without a flush here its cost would sit in the provider's
            # in-memory ledger until the next run drained it, and land in
            # /admin/api/costs under the WRONG day. Best-effort, like every
            # other flush point.
            from ai_news.llm.provider import get_provider
            from ai_news.llm.usage import flush_llm_usage

            await flush_llm_usage(session, get_provider())
            if outcome is None:
                _, addr = parseaddr(sender or "")
                session.add(ContactMessage(
                    email=(addr or None), body=(body or "")[:5000],
                    kind=str(ContactKind.REPLY),
                ))
                logger.info(
                    "Author-notes reply matched no actionable batch; stored "
                    "as a contact message"
                )
    except Exception:
        logger.exception("Author-notes approval failed in the background")


async def _apply_approval(
    session: AsyncSession,
    *,
    token: str,
    sender: str | None,
    body: str,
    notes_client=None,
    ack_client=None,
) -> dict | None:
    """Act on a reply to an approval email; returns a summary, or None when
    the reply can't be authenticated / matched (the webhook then stores the
    mail as a contact message — nothing is lost, nothing is sent).

    STRICTER than the review reply's token-only stance, deliberately: this is
    the one inbound channel that triggers outbound mail to third parties, so
    it requires the token AND a reviewer From (``_sender_is_reviewer``) — the
    maintainer replies from ``REVIEW_EMAIL`` anyway, so the extra factor costs
    nothing. The From is spoofable on its own, so the webhook additionally
    refuses a reply whose Mailgun SPF verdict isn't a pass (the tips webhook's
    downgrade) before this function is ever called. There is likewise NO
    tokenless fallback: the fail-safe default here is always silence (the
    maintainer can simply re-reply).
    """
    from ai_news.pipeline.review import _sender_is_reviewer

    if not _sender_is_reviewer(sender):
        logger.warning(
            "Author-notes approval token from non-reviewer sender %r — "
            "refusing to act (kept as a contact message)", mask_email(sender),
        )
        # Tell the maintainer only when the token is one of ours (they
        # replied from another address): a stranger's guessed or random
        # token gets nothing, so it can't make us email the maintainer.
        known = (
            await session.execute(
                select(AuthorNote.id).where(AuthorNote.approval_token == token).limit(1)
            )
        ).first()
        if known:
            await ack_refused_approval(
                "it came from an address other than this one, and approvals count "
                "only from here", client=ack_client,
            )
        return None
    batch = (
        await session.execute(
            select(AuthorNote)
            .where(AuthorNote.approval_token == token)
            .order_by(AuthorNote.position)
        )
    ).scalars().all()
    notes = [n for n in batch if n.status == AuthorNoteStatus.PENDING]
    # Claimed by an earlier pass that never recorded the outcome (SUB-4):
    # maybe sent, never re-sent, and every ack below says so.
    stranded = [
        f"#{n.position} to {n.recipient_email}"
        for n in batch if n.status == AuthorNoteStatus.SENDING
    ]
    stranded_line = (
        " NEVER CONFIRMED from an earlier reply (a crash or database error during "
        "the send left them marked 'sending'; they will not be sent again, and "
        "Mailgun's logs say whether they went out): " + ", ".join(stranded) + "."
        if stranded else ""
    )
    # Keep the maintainer's words on the whole batch BEFORE any parsing or
    # early return: the reply is where they comment on the notes themselves
    # ("in future, link the article too"), and until 2026-08-25 nothing
    # retained it — the weekly editorial retro reads it from
    # /admin/api/retro. A late reply to a decided batch is feedback too.
    _stamp_reply(batch, body)
    if not notes:
        if batch:
            await session.flush()
            # The batch exists but was already decided/expired — replying
            # twice deserves an answer, not silence.
            await _send_outcome_ack(
                "That batch of author notes has already been handled "
                "(sent, declined, or expired) — this reply changed nothing."
                + stranded_line,
                client=ack_client,
            )
            return {"sent": 0, "declined": 0, "already_decided": True}
        await ack_refused_approval(
            "its [ai-notes#…] tag matches no batch of notes", client=ack_client,
        )
        return None

    now = _utcnow()
    cutoff = now - timedelta(hours=config.AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS)
    if any((_as_aware(n.created_at) or now) < cutoff for n in notes):
        for n in notes:
            n.status = AuthorNoteStatus.EXPIRED
            n.decided_at = now
        await session.flush()
        await _send_outcome_ack(
            "Your approval arrived after the batch expired "
            f"({config.AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS}h) — nothing was "
            "sent. The notes said \"featured in today's edition\", so a late "
            "send would be wrong anyway.",
            client=ack_client,
        )
        return {"sent": 0, "declined": 0, "expired": len(notes)}

    # Two readers, resolved below. Both work against the positions actually
    # pending, NOT 1..n: after a partial send failure the remaining batch might
    # be just {2}, and "send all" / "send 2" on the retry must still resolve.
    pending_positions = {n.position for n in notes}
    decision = parse_approval(body, pending_positions)
    reading = await _read_reply_with_llm(notes, body)

    # The precedence rule lives in one pure place (see ``reconcile_readings``).
    parser_decided = reading is None or reading.action == "unclear"
    decision, edits, read_note = reconcile_readings(
        decision, reading,
        excluded=explicit_exclusions(body, pending_positions),
        whole_batch=approves_whole_batch(body),
    )

    if decision is None:
        await _send_outcome_ack(
            "I couldn't read a clear decision in your reply, so NO author "
            "notes were sent — they're still pending. Reply again; plain words "
            "are fine (\"send them all\", \"1 and 3\", \"all except 2\", or "
            "\"no\" to decline the batch).",
            read_note=read_note,
            client=ack_client,
        )
        return {"sent": 0, "declined": 0, "unparsed": True}

    # Rewrites the maintainer asked for, applied to the stored drafts BEFORE
    # anything sends, so ``body``/``body_html`` stay "exactly what went out".
    # A refused edit holds the WHOLE batch: sending the drafts unedited would
    # ignore an instruction they actually gave, and the notes stay PENDING so a
    # fresh reply still works.
    edit_lines: list[str] = []
    edited_positions: set[int] = set()
    if edits:
        by_position = {n.position: n for n in notes}
        try:
            checked = [
                (by_position[e.position], *_checked_edit(by_position[e.position], e))
                for e in edits
                if e.position in by_position
            ]
        except _EditRefused as exc:
            logger.warning("author-notes edit refused: %s", exc)
            await _send_outcome_ack(
                f"I read your reply as a change request, but the rewrite it "
                f"produced didn't pass validation ({exc}) — so NOTHING was "
                "sent and the batch is still pending. Reply again, either with "
                "the change described differently or with a plain approval to "
                "send the drafts as they stand.",
                read_note=read_note,
                client=ack_client,
            )
            return {"sent": 0, "declined": 0, "edit_refused": True}
        for note, sub, bod in checked:
            line = _apply_edit(note, sub, bod)
            if line:  # an edit that changed nothing is not an edit
                edit_lines.append(line)
                edited_positions.add(note.position)
        if edit_lines:
            await session.flush()

    # Notes go to third parties: none while a restore is held (nothing is
    # committed yet, so the batch stays PENDING; ai_news/restore_hold.py).
    refuse_while_held("author notes")
    client = notes_client if notes_client is not None else _notes_client()
    # Plain data for the ack: a failed commit rolls the session back, which
    # expires every row, and the ack must still say what happened.
    label = {n.id: f"#{n.position} to {n.recipient_email}" for n in notes}
    revised = {
        n.id: (n.recipient_email, n.position, n.subject, n.body)
        for n in notes if n.position in edited_positions
    }
    # Decide the whole batch first and commit it (declines, edits, the reply
    # stamp), so a crash mid-loop leaves every note decided, sent or claimed.
    to_send: list[AuthorNote] = []
    for note in notes:
        if note.position in decision:
            to_send.append(note)
        else:
            note.status = AuthorNoteStatus.DECLINED
            note.decided_at = now
    declined = len(notes) - len(to_send)
    send_ids = [n.id for n in to_send]  # rows expire on a rollback; ids don't
    sent: list = []      # Mailgun accepted it and SENT is committed
    failed: list = []    # Mailgun refused it; back to PENDING for a fresh reply
    unsure: list = []    # claimed, but the outcome couldn't be recorded
    no_answer: list = [] # claimed, sent, but Mailgun's answer never arrived
    lapsed: list = []    # expired (or decided) after this reply was read
    saved = await _commit(session, "the batch's decisions")
    stopped = not saved
    if not saved:
        declined = 0  # rolled back with everything else: still pending
    attempted = 0
    for note, nid in [] if stopped else zip(to_send, send_ids):
        # Claim before the send, committed (2026-11-07 audit, SUB-4): the SENT
        # stamp used to be the only record, written after Mailgun accepted, so
        # a crash or a failed commit in between left a delivered note PENDING
        # and the next "send all" cold-emailed the author again. A claimed
        # note is never re-sent: one that can't be confirmed is lost, never
        # doubled. The claim is a compare-and-set, so a note the expiry
        # sweep got first is skipped (SUB-11).
        attempted += 1
        if not await _claim_for_send(session, note, now):
            lapsed.append(nid)
            continue
        if not await _commit(session, "a send claim"):
            attempted -= 1  # rolled back: still PENDING, so list it as untried
            stopped = True
            break
        try:
            result = await client.send(
                to=note.recipient_email,
                subject=note.subject,
                text=note.body,
                html=note.body_html or None,  # pre-0027 rows: text-only
                reply_to=config.AUTHOR_NOTES_REPLY_TO or None,
            )
            refused = delivery_failed(client, result)
        except _NEVER_REACHED_MAILGUN as exc:
            logger.warning(
                "Author note to %s failed to send: %s", mask_email(note.recipient_email), exc
            )
            refused = True
        except Exception as exc:
            # The request may have reached Mailgun (a read timeout after it
            # accepted, a dropped response): releasing the claim would let a
            # retry cold-email the author twice. Keep it SENDING and say so.
            logger.warning(
                "Author note to %s: no answer from Mailgun (%s); keeping its claim",
                mask_email(note.recipient_email), type(exc).__name__,
            )
            no_answer.append(nid)
            continue
        if refused:
            logger.warning(
                "Author note to %s not accepted by Mailgun; releasing its claim",
                mask_email(note.recipient_email),
            )
            # Nothing went out: release the claim so a fresh reply can retry.
            note.status = AuthorNoteStatus.PENDING
            note.decided_at = None
            if await _commit(session, "a released claim"):
                failed.append(nid)
            else:
                unsure.append(nid)  # stays SENDING: never retried
                stopped = True
                break
            continue
        note.status = AuthorNoteStatus.SENT
        note.sent_at = now
        if await _commit(session, "a SENT stamp"):
            sent.append(nid)
        else:
            # Delivered, and the claim stands: it will never be sent again.
            unsure.append(nid)
            stopped = True
            break
    untried = send_ids[attempted:] if stopped else []

    def _names(ids) -> str:
        return ", ".join(label[i] for i in ids) + "."

    parts = []
    if sent:
        parts.append("Sent: " + _names(sent))
    if declined:
        parts.append(f"Not sent (your call): {declined} note(s).")
    if failed:
        parts.append("FAILED to send (still pending — reply again to retry): " + _names(failed))
    if unsure:
        parts.append(
            "NOT CONFIRMED — a database error after the send attempt, so these are "
            "marked 'sending' and will never be sent again (Mailgun's logs say "
            "whether they went out): " + _names(unsure)
        )
    if no_answer:
        parts.append(
            "NOT CONFIRMED — no answer from Mailgun, so these may have gone out; "
            "they are marked 'sending' and will never be sent again (Mailgun's "
            "logs say whether they went out): " + _names(no_answer)
        )
    if lapsed:
        parts.append("Expired before they could be sent: " + _names(lapsed))
    if untried:
        parts.append(
            "Not attempted after a database error (still pending — reply again "
            "to retry): " + _names(untried)
        )
    if not saved:
        parts.append(
            "Nothing was sent or declined: saving this reply's decisions failed, "
            "so the whole batch is still pending — reply again."
        )
    if not parts:
        parts.append("Nothing was pending.")
    if stranded_line:
        parts.append(stranded_line.strip())
    if edit_lines and saved:
        parts.append("Revised per your reply before sending: " + "; ".join(edit_lines) + ".")
    elif sent and parser_decided:
        # No LLM reading stood behind this one, so nothing could have acted on a
        # change request. Say so rather than let a silently-ignored one look
        # like an approval (#604 review).
        parts.append(
            "These went out AS DRAFTED — I read your reply with the word "
            "matcher, not the editor, so any change you asked for was NOT "
            "applied."
        )
    await _send_outcome_ack(
        " ".join(parts),
        read_note=read_note,
        # Only the ones whose wording changed AND actually went out.
        sent_bodies=[revised[i] for i in sent if i in revised],
        client=ack_client,
    )
    logger.info(
        "Author notes: %d sent, %d declined, %d failed, %d unconfirmed, %d lapsed "
        "(token batch of %d)",
        len(sent), declined, len(failed), len(unsure) + len(no_answer), len(lapsed), len(notes),
    )
    out = {"sent": len(sent), "declined": declined, "failed": len(failed)}
    if unsure or no_answer or lapsed or untried:
        out.update(unconfirmed=len(unsure) + len(no_answer), lapsed=len(lapsed),
                   untried=len(untried))
    return out


async def _commit(session: AsyncSession, what: str) -> bool:
    """Commit, or roll back and say so. A failed commit leaves the session
    needing a rollback, and the loop must still reach the ack."""
    try:
        await session.commit()
        return True
    except Exception:
        logger.exception("Author notes: could not commit %s; stopping this batch's sends", what)
        try:
            await session.rollback()
        except Exception:
            logger.exception("Author notes: rollback after a failed commit also failed")
        return False


async def _claim_for_send(session: AsyncSession, note: AuthorNote, now: datetime) -> bool:
    """PENDING → SENDING, only if it is still PENDING (a compare-and-set)."""
    claimed = (
        await session.execute(
            update(AuthorNote)
            .where(AuthorNote.id == note.id, AuthorNote.status == AuthorNoteStatus.PENDING)
            .values(status=AuthorNoteStatus.SENDING, decided_at=now)
            .execution_options(synchronize_session=False)
        )
    ).rowcount == 1
    if claimed:
        set_committed_value(note, "status", AuthorNoteStatus.SENDING)
        set_committed_value(note, "decided_at", now)
    else:
        await session.refresh(note)  # what the expiry (or another writer) made it
    return claimed


async def ack_refused_approval(why: str, *, client=None) -> None:
    """Tell the maintainer an approval reply was kept, not acted on.

    The refusals (a failed SPF verdict, a From other than ``REVIEW_EMAIL``, a
    token matching no batch) used to keep the mail as a ContactMessage that
    nothing reads, with no ack, so a refused "send all" looked exactly like
    one still being worked on (2026-11-07 audit, SUB-10). The notice goes to
    ``REVIEW_EMAIL``, never to the sender, so a spoofed reply only tells the
    maintainer that someone tried.
    """
    await _send_outcome_ack(
        f"A reply to an author-notes approval email was NOT acted on: {why}. "
        "Nothing was sent, and any pending notes are still pending. If it was "
        "yours, reply again from this address to the approval email itself, "
        "keeping the [ai-notes#…] tag in the subject.",
        client=client,
    )


async def _send_outcome_ack(
    text: str, *, read_note: str = "",
    sent_bodies: list[tuple[str, int, str, str]] | None = None,
    client=None,
) -> None:
    """Close the loop with the maintainer after an approval reply.

    ``read_note`` is the reading model's one line on how it understood the
    reply — shown whenever there is one, including on the paths where nothing
    was sent, so an unexpected outcome is explained rather than merely
    reported. ``sent_bodies`` are ``(recipient, position, subject, body)`` of
    the notes whose text the reply CHANGED: the maintainer approved wording
    they hadn't seen, so the ack quotes what actually went out (the substitute
    for a second confirmation round). Plain tuples, not rows: the ack must be
    writable after a failed commit rolled the session back.

    Best-effort: the approval action itself already happened (or safely
    didn't); this is transparency, not delivery-critical."""
    from integuide.email import MailgunClient

    body = text
    if read_note:
        body += f"\n\nHow I read your reply: {read_note}"
    for recipient, position, subject, text_body in sent_bodies or []:
        body += (
            f"\n\n--- What went to {recipient} (#{position}), "
            f"as revised ---\nSubject: {subject}\n\n{text_body}"
        )
    if not config.REVIEW_EMAIL:
        logger.info("Author-notes outcome (no REVIEW_EMAIL configured): %s", body)
        return
    await send_checked(
        client or MailgunClient(),
        to=config.REVIEW_EMAIL,
        subject="[AI News] Author thank-you notes — outcome",
        text=body
        + "\n\n(Informational only. Author notes only ever send on your "
        "explicit reply approval.)",
        what="author-notes outcome ack",
        reply_to=config.REVIEW_EMAIL,
    )
