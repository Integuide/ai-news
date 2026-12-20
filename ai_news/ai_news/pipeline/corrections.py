"""Corrections to an edition that has already been sent.

Until this module nothing could change a SENT edition: a reply that arrived
after the send was stored and the maintainer told so, and an error noticed
later (a wrong figure, a misattributed quote, a story that turned out false)
stayed in the archive, the JSON API, the feed and every answer the MCP server
gives an assistant. The flow, with its state in the DB:

1. **Request** (``review.record_reply``, from the inbound webhook): a reply
   from the maintainer, through the review reply's own gates, on an edition
   that is SENT, whose body begins ``Correction:`` (``is_correction_request``).
   It may arrive on the preview thread or on the post-send ack thread. Stored
   as a ``ReviewComment`` of kind ``correction``, unprocessed.
2. **Apply** (``apply_corrections``, called by ``review.finalize_due_reviews``
   at the end of every finalize pass that had no edition to finalize, inside
   ``PASS_BUDGET_S``, and by the ops panel's "Apply corrections now"):
   under the per-issue send lock, one editor call in a narrow correction mode
   (``provider.correct``), whose validated patches are applied to the edition
   and recorded in ``Issue.corrections``.
3. **Ack**: the maintainer is emailed what changed (before and after, per
   piece), the note readers now see, and the edition's URL; or that nothing
   changed, and why.

What a correction can do is small on purpose. It rewords what was published
and removes published pieces; it never adds a piece, never changes which page
a piece links to, and never touches ``status``, ``sent_at``,
``recipient_count`` or any watermark, so nothing is re-sent and no
``edition.published`` event re-fires. A removed story keeps ``INCLUDED``
(detached from the issue), so it is in no candidate pool again, and the
correction records what it took down, which ``assemble.withdrawn_pages``
reads so the edition still counts as having run it.

Failure is bounded. Each attempt is counted and committed BEFORE its editor
call (``ReviewComment.attempts``, incremented in SQL), so a call that dies
with its process still counts, and given back when no call was made after
all (the send lock was lost, or the model account rejected the call). A
request gets ``MAX_ATTEMPTS`` calls, the second no sooner than
``RETRY_INTERVAL_S`` after the first, and then the maintainer is emailed
once that it was not applied. Lifecycle table: docs/state-machines.md,
"Corrections to a sent edition".
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, timezone

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config, funding
from ai_news.anomalies import drain_anomalies, merge_notes, note_anomaly
from ai_news.digest import (
    _blurb_entry,
    _checkin_links,
    _checkin_update_spans,
    _icymi_item,
    _issue_checkins,
    _issue_funding,
    _issue_icymi,
    _issue_quick_takes,
    _issue_releases,
    _ordered_items,
    _quick_take_attribution,
    _vibes_entries,
    blurb_markdown,
    checkin_update_markdown,
    correction_line,
    funding_numbered,
    issue_corrections,
    refresh_issue_columns,
    try_lock_issue_for_send,
    vibes_markdown,
)
from ai_news.llm import get_provider
from ai_news.llm.provider import (
    CorrectionInput,
    CorrectionResult,
    LLMAccountError,
    LLMProvider,
    grounded_subject,
)
from ai_news.models import (
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    ReviewCommentKind,
)
from ai_news.monitoring import send_checked
from ai_news.pipeline.assemble import (
    _EXCERPT_MIN_CHARS,
    CARD,
    ICYMI,
    RELEASE,
    STORY,
    _excerpt_quote,
    coverage_key,
    edition_pages,
    quick_take_dedup_key,
)
from ai_news.sources.base import to_utc
from integuide.privacy import mask_email

logger = logging.getLogger(__name__)

# Editor calls one correction request may spend, one per pass.
MAX_ATTEMPTS = 2
# Wall-clock seconds for a WHOLE corrections pass that rides a finalize pass:
# every editor call of the pass ends by this deadline. The finalize timers
# share a flock (deploy/systemd): the every-minute ticks skip while it is
# held and the 10:00 primary waits 300 s for it, then exits with no
# heartbeat ping. An editor call may run 30 minutes (provider._LLM_TIMEOUT_S,
# then the failover), so an unbounded pass over an OLD edition could hold
# today's send and miss the primary. 240 s leaves the primary a minute for
# an idle tick's own work and this pass's last commit and email;
# tests/test_corrections.py pins it against the unit's ``flock -w``.
PASS_BUDGET_S = 240.0
# A call cut off at the deadline costs one of the request's two attempts, so
# no call is started with less than this share of the budget left: the
# request waits for the next pass instead.
_MIN_CALL_SHARE = 0.5
# Seconds a failed request waits before its second attempt. The retry used to
# be the next finalize pass, a minute later in the catch-up window, so a
# two-minute outage spent both attempts and gave the request up for good.
# Measured from the first attempt's CLAIM (so the retry comes 11 to 15
# minutes after a failure, a call being at most PASS_BUDGET_S long), read
# off the edition row's ``updated_at``, which every claim stamps
# (``_claim``): ``review_comments`` has no timestamp of its own beyond
# ``created_at``. Anything else that writes the SENT edition (another
# correction, another request's claim) only makes the wait longer, never
# shorter. The panel's "Apply corrections now" does not wait: the
# maintainer asked.
RETRY_INTERVAL_S = 15 * 60
# How long a claim is taken to be live. A request found with every attempt
# claimed and no result is settled as given up only once the last claim is
# older than this: a younger one may belong to a pass between its claim and
# its call, or one about to give the attempt back. Longer than any call a
# finalize pass can make; the panel's longer calls hold the send lock, which
# this reader would not have got.
_CLAIM_LIVE_S = PASS_BUDGET_S + 60
# The one note an edition carries for calls the model account rejected.
_ACCOUNT_NOTE = (
    "the model account rejected a correction call (its key or its billing); the "
    "request stays queued with no attempt spent, and is applied once the account "
    "works again"
)
# The ops panel's button that runs ``apply_corrections`` now. The notices
# quote it; tests/test_corrections.py pins it to server/static/admin.html.
PANEL_LABEL = "Apply corrections now"
# What readers see when a correction changed something and the editor wrote
# no note for it: a change to a sent edition is never left unannounced.
DEFAULT_NOTE = "An error in an earlier version of this edition has been corrected."
# The request as kept on the edition (the whole reply stays on its
# ReviewComment row).
_REQUEST_MAX = 4000

# A removed funding line's kind in Issue.corrections (no assemble kind: the
# section publishes no page the edition "ran").
FUNDING = "funding"
_PREFIX_RE = re.compile(r"\s*correction\s*:", re.IGNORECASE)
# How many of a removed lead headline's opening words, found in a row in the
# subject the editor wrote for the correction, read as "still names it".
_SUBJECT_ECHO_WORDS = 4


# --- Removing a Funding and Fellowships line -------------------------------------
#
# The revise pass and a correction remove a funding line the same way
# (``funding.remove_lines``) and say so the same way, in OUR words only: a
# note is rendered unfenced (the preview's OPERATIONAL NOTES, the revise
# prompt, the retro export), so it names a line by its number in the
# preview's check block (``digest.funding_numbered``) and its id, never by
# the third-party name.


def _removal_parts(result: funding.Removed) -> tuple[list[dict], dict[str, list[date]]]:
    """``funding.remove_lines``'s answer (a ``funding.Removed``) as (the
    removed entries, each removed opportunity id -> the run dates of the
    SENT editions that still list it, oldest first)."""
    sent = getattr(result, "sent_run_dates", None) or {}
    return list(result or []), {str(k): sorted(v) for k, v in sent.items() if v}


async def remove_funding_lines(
    session: AsyncSession, issue: Issue, ids, *, who: str,
) -> list[dict]:
    """Remove the funding lines naming ``ids`` from ``issue`` (and, through
    ``funding.remove_lines``, from every unsent edition, off /grants, and
    from every future edition) and file the one note that says so: which
    lines by number and id, and the dates of SENT editions that still list
    one, with how to pull it there. ``who`` is the note's stage and says who
    asked: "revise" or "correction". Returns the removed entries."""
    numbers = {e["opportunity_id"]: n for n, e in funding_numbered(_issue_funding(issue))}
    removed, still_sent = _removal_parts(await funding.remove_lines(session, issue, ids))
    if removed:
        logger.info("%s: %d funding line(s) removed and dismissed: %s", who, len(removed),
                    ", ".join(str(e.get("opportunity_id")) for e in removed))
        # A revise's removal is filed under "funding", not "revise": the ack
        # reads any "revise" note as a story lost from the reply, and says so.
        note_anomaly("funding" if who == "revise" else who,
                     funding_removal_note(removed, numbers, still_sent, who=who))
    return removed


def funding_removal_note(
    removed: list[dict], numbers: dict[str, int], still_sent: dict[str, list[date]],
    *, who: str,
) -> str:
    """The note a funding removal files, in our words only (ids, numbers and
    dates are ours; a name never appears)."""
    asked = "at the reviewer's request" if who == "revise" else "by this correction"
    ids = [str(e.get("opportunity_id")) for e in removed]

    def label(oid: str) -> str:
        n = numbers.get(oid)
        return f"line {n}, id {oid}" if n else f"id {oid}"

    one = len(ids) == 1
    text = (
        f"{'funding line' if one else f'{len(ids)} funding lines'} removed {asked} "
        f"({'; '.join(label(i) for i in ids)}): removing a line takes it out of this "
        "edition and any other unsent one, off /grants, and the opportunity is never "
        "listed again"
    )
    for oid in ids:
        dates = still_sent.get(oid) or []
        if not dates:
            continue
        # By id only: a sent edition numbers its lines its own way.
        one_date = len(dates) == 1
        text += (
            f". The {', '.join(d.isoformat() for d in dates)} "
            f"edition{'' if one_date else 's'}, already sent, still "
            f"list{'s' if one_date else ''} the line with id {oid}: to pull it there, "
            f'reply "Correction: remove funding line {oid}" on '
            f"{'that edition' if one_date else 'each one'}'s thread"
        )
    return text


def is_correction_request(body: str | None) -> bool:
    """Does this reply ask for a correction? Its first word is ``Correction:``
    (any case), read on the body as stored: after the webhook's own
    quote-strip, so a quoted preview underneath does not count and a reply
    that merely mentions a correction further down is not one."""
    return bool(_PREFIX_RE.match(body or ""))


# A reply that talks about a correction without asking for one in the form
# that applies it. On 2026-11-22 the maintainer replied "Correction / Frick!"
# above his quoted earlier note, meaning a correction, and three minutes later
# did not want it applied; his direction was that a reply with the word in it
# "should be read and considered". So it is read and answered, never applied:
# the reviewer is told nothing changed and how to confirm (review.
# _notify_unconfirmed_correction). Only the explicit prefix changes an edition.
_MENTION_RE = re.compile(r"\bcorrections?\b", re.IGNORECASE)
# Where quoted history starts in a reply the webhook's quote-strip left alone:
# that strip keeps anything it is unsure of (it feeds the revise editor, where a
# lost line is worse than a kept quote), but the notices quoted in a reply carry
# the word "Correction:" themselves. So the mention is read only above the
# first line that looks like a quote: a ">" line, an "… wrote:" attribution
# (with the up-to-two lines a client wraps it onto), an Outlook header or
# divider, or a forwarded-message banner.
_QUOTE_START_RE = re.compile(
    r"^(>|-{2,}\s*(original|forwarded) message|_{8,}\s*$|from:\s|sent:\s|"
    r"begin forwarded message)",
    re.IGNORECASE,
)
_WROTE_RE = re.compile(r"wrote:\s*$", re.IGNORECASE)


def _own_text(body: str) -> str:
    """The reply's own words: everything above its first quoted-history line."""
    lines = body.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if _QUOTE_START_RE.match(stripped):
            return "\n".join(lines[:i])
        if _WROTE_RE.search(stripped):
            # A wrapped "On <date>, <name> <address>\nwrote:" starts up to
            # two lines up; without an "On " opener the line itself does.
            start = next((j for j in (i, i - 1, i - 2)
                          if j >= 0 and lines[j].strip().lower().startswith("on ")), i)
            return "\n".join(lines[:start])
    return body


def mentions_correction(body: str | None) -> bool:
    """Does this reply's own text mention a correction without being one?

    True for "Correction" with no colon, "a correction to yesterday's lead",
    "corrections" anywhere above the quoted history; False for a reply that
    IS a correction request (``is_correction_request``) and for one whose only
    mention is in what it quotes."""
    if not body or is_correction_request(body):
        return False
    return bool(_MENTION_RE.search(_own_text(body)))


def _subject_echoes(subject: str | None, headline: str | None) -> bool:
    """Does ``subject`` still carry the opening words of ``headline``, a lead
    story this correction removed? Case and punctuation are ignored; whole
    words only. The first ``_SUBJECT_ECHO_WORDS`` words of the headline, or
    all of it when it is shorter; a one-word headline is never matched (the
    word is too likely to name a story that stayed).

    A hint, not a test: a subject that paraphrases the removed story is
    missed, and one that names a kept story with the same opening words is
    matched. So the caller only notes it, and leaves the subject alone."""
    def words(text: str | None) -> list[str]:
        return re.findall(r"\w+", (text or "").casefold())

    opening = words(headline)[:_SUBJECT_ECHO_WORDS]
    if len(opening) < 2:
        return False
    return f" {' '.join(opening)} " in f" {' '.join(words(subject))} "


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _clock() -> float:
    """The pass budget's clock: the event loop's monotonic time, in seconds."""
    return asyncio.get_running_loop().time()


async def _ask_editor(
    provider: LLMProvider, data: CorrectionInput, deadline: float | None,
) -> CorrectionResult:
    """``provider.correct``, cut off at the pass's ``deadline`` (a ``_clock``
    reading; None = the provider's own timeouts). Raises ``TimeoutError``
    when the deadline passes first.

    Only the provider call sits inside the timeout. It touches no DB
    session, so cancelling it mid-request leaves the caller's transaction
    (and the edition's send lock) exactly as they were."""
    if deadline is None:
        return await provider.correct(data)
    async with asyncio.timeout(max(0.0, deadline - _clock())):
        return await provider.correct(data)


async def _claim(session: AsyncSession, comment_id, issue_id) -> bool:
    """Count one attempt for a request, in SQL (``attempts = attempts + 1``,
    never a read-modify-write: a pass that overlaps this one must add to
    the count, not overwrite it), and stamp the edition row so the retry
    interval and the live-claim guard have a time to read. False when there
    is nothing to claim: settled meanwhile, or at the cap. The caller
    commits."""
    claimed = await session.execute(
        update(ReviewComment)
        .where(ReviewComment.id == comment_id, ReviewComment.processed.is_(False),
               ReviewComment.attempts < MAX_ATTEMPTS)
        .values(attempts=ReviewComment.attempts + 1)
        .execution_options(synchronize_session=False)
    )
    if not claimed.rowcount:
        return False
    await session.execute(
        update(Issue).where(Issue.id == issue_id).values(updated_at=_utcnow())
        .execution_options(synchronize_session=False)
    )
    return True


async def _unclaim(session: AsyncSession, comment_id) -> None:
    """Give a claimed attempt back: no editor call was made for it. In SQL,
    like the claim, because it can run without the edition's send lock. The
    caller commits."""
    await session.execute(
        update(ReviewComment)
        .where(ReviewComment.id == comment_id, ReviewComment.attempts > 0)
        .values(attempts=ReviewComment.attempts - 1)
        .execution_options(synchronize_session=False)
    )


def _failure_label(exc: BaseException) -> str:
    """A failed attempt in our own words: the exception's class at most,
    never its message (it can quote the model)."""
    if isinstance(exc, TimeoutError):
        return "the editor did not answer in time"
    return type(exc).__name__


# --- What the editor is shown ---------------------------------------------------


def _edition_links(issue: Issue, items: list[Item]) -> list[str]:
    """Every URL the edition already shows a reader: each piece's own page
    and every inline or trailing link in its prose. With the URLs in the
    request, the only links a corrected passage may carry."""
    links = [url for _kind, url in edition_pages(issue, items)]

    def linked(entry: dict) -> list[str]:
        return [s["u"] for s in _checkin_update_spans(entry) if s.get("u")]

    for it in items:
        links += linked(_blurb_entry(it))
    for e in _issue_icymi(issue):
        links += linked({"update": e.get("blurb"), "spans": e.get("blurb_spans")})
    for c in _issue_checkins(issue):
        links += [lk["url"] for lk in _checkin_links(c)]
        for ci in c.get("items") or []:
            if isinstance(ci, dict):
                links += [ci.get("url") or "", *linked(ci)]
                links += [lk["url"] for lk in _checkin_links(ci)]
    for para in _vibes_entries(issue):
        links += linked(para)
    return [u for u in dict.fromkeys(links) if u]


def _correction_input(issue: Issue, items: list[Item], request: str) -> CorrectionInput:
    return CorrectionInput(
        run_date=issue.run_date.isoformat(),
        subject=issue.subject or "",
        stories=[
            {"item_id": str(it.id), "title": it.title, "url": it.url,
             "source_name": it.effective_source_name, "blurb": blurb_markdown(it)}
            for it in items
        ],
        request=request,
        releases=_issue_releases(issue) or None,
        quick_takes=[
            {**qt, "attribution": _quick_take_attribution(qt)}
            for qt in _issue_quick_takes(issue)
        ] or None,
        icymi=_issue_icymi(issue) or None,
        checkins=_issue_checkins(issue) or None,
        funding=_issue_funding(issue) or None,
        vibes=vibes_markdown(issue) if issue.vibes else None,
        earlier=[{"date": c.get("date"), "note": c.get("note")}
                 for c in issue_corrections(issue)] or None,
        allowed_links=_edition_links(issue, items),
    )


# --- Applying the patches --------------------------------------------------------


def _edited(kind: str, field: str, title: str | None, before, after, *,
            url: str | None = None) -> dict:
    return {"kind": kind, "op": "edited", "field": field, "url": url,
            "title": title or "", "before": before or "", "after": after or ""}


def _removed(kind: str, url: str, title: str | None, before, *,
             thread_url: str | None = None) -> dict:
    """One removed piece, as ``assemble.withdrawn_pages`` reads it back: the
    kind, its page (a release's launch thread too) and its headline, plus the
    words it carried (the audit trail)."""
    change = {"kind": kind, "op": "removed", "url": url, "title": title or "",
              "before": before}
    if thread_url:
        change["thread_url"] = thread_url
    return change


async def _apply_patches(
    session: AsyncSession, issue: Issue, result: CorrectionResult,
) -> list[dict]:
    """Apply one correction's validated patches to ``issue``; return what
    actually changed, in reading order (a patch that restates the published
    words changes nothing and records nothing).

    The caller runs this under a SAVEPOINT and under the issue's send lock.
    Every JSON column is assigned a NEW list (in-place mutation is not
    change-tracked). Never written here: ``status``, ``sent_at``,
    ``recipient_count``, ``review_token``, any item's ``url``, and nothing
    outside this edition's own rows."""
    changes: list[dict] = []
    items = await _ordered_items(session, issue)
    by_id = {str(it.id): it for it in items}
    # The stories the subject could name: the first two as published.
    lead_ids = [str(it.id) for it in items[:2]]
    lead_removed = False
    removed_lead_titles: list[str] = []

    for p in result.stories:
        it = by_id.get(p["item_id"])
        if it is None:
            continue
        if p.get("remove"):
            changes.append(_removed(
                STORY, it.url, it.title, {"title": it.title, "blurb": blurb_markdown(it)}))
            # Detached, and still INCLUDED: it ran, so it is no candidate
            # again (the pools read SCORED), and no page of the edition draws
            # it (every renderer loads items by issue_id). The carded-row
            # precedent, assemble.mark_carded_items_included.
            it.issue_id = None
            it.status = ItemStatus.INCLUDED
            it.position = None
            it.blurb = None
            it.blurb_spans = None
            it.recommended = False
            if p["item_id"] in lead_ids:
                lead_removed = True
                removed_lead_titles.append(it.title or "")
            continue
        if p.get("title") and p["title"] != (it.title or ""):
            changes.append(_edited(STORY, "headline", it.title, it.title, p["title"], url=it.url))
            it.title = p["title"]
        spans = p.get("blurb_spans") or None
        if p.get("blurb") and (p["blurb"] != (it.blurb or "") or spans != (it.blurb_spans or None)):
            before = blurb_markdown(it)
            it.blurb, it.blurb_spans = p["blurb"], spans
            changes.append(_edited(STORY, "blurb", it.title, before, blurb_markdown(it), url=it.url))
    kept = [it for it in items if it.issue_id == issue.id]
    for position, it in enumerate(kept):
        it.position = position
    issue.item_count = len(kept)

    if result.releases and isinstance(issue.releases, list):
        patches = {(p["url"], p["name"]): p for p in result.releases}
        lines: list = []
        for e in issue.releases:
            p = patches.get((e.get("url"), e.get("name"))) if isinstance(e, dict) else None
            if p is None:
                lines.append(e)
            elif p.get("remove"):
                changes.append(_removed(
                    RELEASE, e["url"], e.get("name"), dict(e), thread_url=e.get("thread_url")))
            else:
                line = dict(e)
                for key, label in (("note", "note"), ("aa_score", "score"), ("cost", "price")):
                    if key in p and p[key] != (e.get(key) or ""):
                        changes.append(_edited(
                            RELEASE, label, e.get("name"), e.get(key), p[key], url=e.get("url")))
                        line[key] = p[key] or None
                lines.append(line)
        issue.releases = lines or None

    if result.quick_takes and isinstance(issue.quick_takes, list):
        patches = {quick_take_dedup_key(p["url"]): p for p in result.quick_takes}
        cards: list = []
        for qt in issue.quick_takes:
            p = (patches.get(quick_take_dedup_key(qt.get("url") or ""))
                 if isinstance(qt, dict) else None)
            if p is None:
                cards.append(qt)
                continue
            # The card's byline ("— Author via Site"), without its dash.
            label = (_quick_take_attribution(qt).lstrip("—– ")
                     or qt.get("title") or qt.get("url"))
            if p.get("remove"):
                changes.append(_removed(
                    CARD, qt["url"], label, {"quote": qt.get("quote"), "blurb": qt.get("blurb"),
                                             **({"image_text": qt["image_text"]}
                                                if qt.get("image_text") else {})}))
                continue
            card = dict(qt)
            if "blurb" in p and p["blurb"] != (qt.get("blurb") or ""):
                changes.append(_edited(CARD, "note", label, qt.get("blurb"), p["blurb"],
                                       url=qt.get("url")))
                card["blurb"] = p["blurb"]
            if "image_text" in p and qt.get("image_text"):
                # Only ever taken off (``_cleared``): the words are the
                # poster's, as the editor read them off the picture.
                changes.append(_edited(CARD, "text from the image", label,
                                       qt.get("image_text"), "", url=qt.get("url")))
                card.pop("image_text", None)
            if p.get("excerpt"):
                # A cut of the quote AS PUBLISHED: the card can only show
                # fewer of the author's words, never other words.
                quote = qt.get("quote") or ""
                cut = _excerpt_quote(quote, p["excerpt"])
                if cut is None or len(cut.strip("…")) < _EXCERPT_MIN_CHARS:
                    note_anomaly(
                        "correction",
                        "a quick take's new excerpt was not a passage of its quote "
                        f"(or kept under {_EXCERPT_MIN_CHARS} characters of it), so "
                        "the quote was left as published",
                    )
                elif cut != quote:
                    changes.append(_edited(CARD, "quote", label, quote, cut, url=qt.get("url")))
                    card["quote"] = cut
            cards.append(card)
        issue.quick_takes = cards or None

    if result.icymi and isinstance(issue.icymi, list):
        patches = {coverage_key(p["url"]): p for p in result.icymi}
        entries: list = []
        for e in issue.icymi:
            p = patches.get(coverage_key(e.get("url"))) if isinstance(e, dict) else None
            if p is None:
                entries.append(e)
            elif p.get("remove"):
                changes.append(_removed(
                    ICYMI, e["url"], e.get("title"),
                    {"title": e.get("title"), "blurb": blurb_markdown(_icymi_item(e))}))
            else:
                entry = dict(e)
                spans = p.get("blurb_spans") or None
                if p.get("blurb") and (p["blurb"] != (e.get("blurb") or "")
                                       or spans != (e.get("blurb_spans") or None)):
                    entry["blurb"], entry["blurb_spans"] = p["blurb"], spans
                    changes.append(_edited(
                        ICYMI, "note", e.get("title"), blurb_markdown(_icymi_item(e)),
                        blurb_markdown(_icymi_item(entry)), url=e.get("url")))
                entries.append(entry)
        issue.icymi = entries or None

    if result.checkins and isinstance(issue.checkins, list):
        patches = {(p["kind"], p["url"]): p for p in result.checkins}
        sections: list = []
        for c in issue.checkins:
            if not (isinstance(c, dict) and isinstance(c.get("items"), list)):
                sections.append(c)
                continue
            stories: list = []
            for ci in c["items"]:
                p = patches.get((c.get("kind"), ci.get("url"))) if isinstance(ci, dict) else None
                if p is None or p["update"] == (ci.get("update") or ""):
                    stories.append(ci)
                    continue
                story = {**ci, "update": p["update"], "spans": p.get("spans") or [],
                         "links": p.get("links") or []}
                changes.append(_edited(
                    "checkin", "note", ci.get("title"), checkin_update_markdown(ci),
                    checkin_update_markdown(story), url=ci.get("url")))
                stories.append(story)
            sections.append({**c, "items": stories})
        issue.checkins = sections

    # Funding and Fellowships: remove-only, and the row is dismissed with it
    # (the one step the revise pass takes too). Not a page the edition
    # "ran" (docs/funding.md), so withdrawn_pages leaves the kind alone.
    if result.funding:
        for e in await remove_funding_lines(session, issue, result.funding, who="correction"):
            changes.append(_removed(FUNDING, e["url"], e.get("name"), dict(e)))

    if result.vibes and issue.vibes and (
        result.vibes["text"] != issue.vibes
        or (result.vibes.get("spans") or None) != (issue.vibes_spans or None)
    ):
        before = vibes_markdown(issue)
        issue.vibes, issue.vibes_spans = result.vibes["text"], result.vibes.get("spans") or None
        changes.append(_edited("vibes", "column", "", before, vibes_markdown(issue)))

    subject = result.subject
    if subject is None and lead_removed and kept:
        # The subject names the first two stories; one of them is gone and
        # the editor left the line alone. The house rule (a lead-slot LOSS
        # rebuilds the subject, as on assemble and revise): regenerate it
        # from what the edition now carries. A re-headlined lead is not a
        # loss: the prompt has the editor reread the subject, and a subject
        # it left alone is a decision that it is still right (until
        # 2026-11-11 that too was overwritten, with the deterministic line,
        # as one more public change).
        subject = grounded_subject([it.title or "" for it in kept])
        note_anomaly(
            "correction",
            "a lead story was removed and the editor left the subject alone; "
            "the subject was regenerated from the remaining stories",
        )
    elif subject and any(_subject_echoes(subject, t) for t in removed_lead_titles):
        # The editor did write a new subject, and it still opens a removed
        # lead's headline. Kept as written: subjects paraphrase headlines, so
        # the match is a hint (``_subject_echoes``), and overriding an
        # editor-written line is one more public change. Said in the ack's
        # pipeline list, in our own words (a note never quotes a headline).
        note_anomaly(
            "correction",
            "a lead story was removed and the editor's new subject still carries "
            "the opening words of its headline; the subject was kept as the editor "
            "wrote it, so check it against the edition (a further correction can "
            "reword it)",
        )
    if subject and subject != (issue.subject or ""):
        changes.append(_edited("subject", "subject", "", issue.subject, subject))
        issue.subject = subject
    return changes


# --- The emails to the maintainer ------------------------------------------------

_KIND_WORDS = {STORY: "Story", CARD: "Quick take", RELEASE: "Release line",
               ICYMI: "In Case You Missed It entry", "checkin": "Check-in story",
               FUNDING: "Funding and Fellowships line",
               "vibes": "Claude's Vibes", "subject": "Subject"}


def _change_lines(changes: list[dict]) -> list[str]:
    """Each change as the ack prints it: what, then before and after."""
    out: list[str] = []
    for n, ch in enumerate(changes, 1):
        what = _KIND_WORDS.get(ch.get("kind"), str(ch.get("kind")))
        title = f' "{ch["title"]}"' if ch.get("title") else ""
        if ch.get("op") == "removed":
            out.append(f"{n}. REMOVED: {what.lower()}{title}\n   {ch.get('url') or ''}")
            continue
        field = "" if ch.get("field") in ("subject", "column") else f": {ch.get('field')}"
        out.append(
            f"{n}. {what}{title}{field}\n"
            f"   before: {ch.get('before') or '(nothing)'}\n"
            f"   after:  {ch.get('after') or '(nothing)'}"
        )
    return out


def _thread_tag(issue: Issue) -> str:
    """The subject marker that routes a reply back in (the ack thread's own:
    a reply beginning "Correction:" is another correction to this edition,
    any other reply is retro feedback). None on an edition that never
    previewed: there is no token to carry."""
    return f" [ai-retro#{issue.review_token}]" if issue.review_token else ""


def _reply_footer(issue: Issue) -> str:
    if not issue.review_token:
        return ("(Replies to this email are not routed: this edition has no reply "
                "tag. Reply to a later preview or editor's note instead.)")
    return ('To correct this edition again, reply to this email with "Correction:" '
            "as the first word. Any other reply goes to the weekly editorial retro.")


async def _send_ack(
    issue: Issue, request: str, result: CorrectionResult, entry: dict | None,
    recorded: list[str], *, client=None,
) -> None:
    """Tell the maintainer what a correction did. Best-effort: the change (or
    the decision not to make one) is already committed."""
    from integuide.email import MailgunClient

    if not config.REVIEW_EMAIL:
        logger.info("Correction ack for %s (no REVIEW_EMAIL configured)", issue.run_date)
        return
    url = f"{config.APP_BASE_URL}/archive/{issue.id}"
    if entry is not None:
        subject = f"[AI News review] Correction applied to the {issue.run_date} edition"
        where = "the archive page, the feed, the JSON API and what AI assistants are given"
        if any(ch.get("kind") == FUNDING for ch in entry["changes"]):
            # A removed funding line also leaves the public list of them.
            where = ("the archive page, the feed, the JSON API, what AI assistants "
                     "are given and /grants")
        parts = [
            f"Your correction to the {issue.run_date} edition has been applied to its "
            f"public copy: {where}. Nothing was re-sent; the email subscribers "
            "received is unchanged.",
            "What changed:\n\n" + "\n\n".join(_change_lines(entry["changes"])),
            "The note readers now see at the foot of the edition:\n\n"
            + correction_line(entry),
            f"The corrected edition: {url}\n(Public pages are cached for up to "
            "five minutes.)",
        ]
        if result.reply:
            parts.append("A note from the editor pass:\n\n" + result.reply)
    else:
        subject = f"[AI News review] No change made to the {issue.run_date} edition"
        parts = [
            f"Your correction request for the {issue.run_date} edition was read, "
            "and nothing was changed. The edition stands as it was: " + url,
            ("The editor pass's reason:\n\n" + result.reply) if result.reply else
            "The editor pass gave no reason.",
        ]
    if recorded:
        # Above the echo, as in the revise ack: the editor's note is the
        # model's account, this is the machinery's.
        parts.append(
            "⚠ What the pipeline recorded while applying it. Where this and the "
            "editor's note disagree, trust this list:\n\n"
            + "\n".join(f"- {line}" for line in recorded)
        )
    parts.append(
        "For the record, your request as it reached the editor (if part of it "
        "is missing here, it was lost on the way in):\n\n" + request.strip()
    )
    parts.append(_reply_footer(issue))
    if await send_checked(
        client or MailgunClient(), to=config.REVIEW_EMAIL,
        subject=subject + _thread_tag(issue), text="\n\n".join(parts),
        what=f"correction ack for {issue.run_date}",
    ):
        logger.info("Sent the correction ack for %s to %s", issue.run_date,
                    mask_email(config.REVIEW_EMAIL))


async def _send_not_applied(issue: Issue, request: str, why: str, *, client=None) -> None:
    """The one email for a correction request that was given up on. ``why`` is
    our own sentence (an exception's class at most, never its message, which
    can quote the model). Best-effort."""
    from integuide.email import MailgunClient

    if not config.REVIEW_EMAIL:
        logger.warning("Correction for %s was not applied and no REVIEW_EMAIL is "
                       "configured, so nobody was told", issue.run_date)
        return
    parts = [
        f"Your correction request for the {issue.run_date} edition was NOT applied: "
        f"{why}. The edition is unchanged: {config.APP_BASE_URL}/archive/{issue.id}",
        f"No further attempt will be made for this request (each gets at most "
        f"{MAX_ATTEMPTS}).",
        "To try again, send the correction again: "
        + ('reply to this email with "Correction:" as the first word.'
           if issue.review_token else
           'reply to a later preview or editor\'s note with "Correction:" as the '
           "first word."),
        "For the record, the request:\n\n" + request.strip(),
    ]
    await send_checked(
        client or MailgunClient(), to=config.REVIEW_EMAIL,
        subject=(f"[AI News review] Correction to the {issue.run_date} edition was "
                 f"NOT applied{_thread_tag(issue)}"),
        text="\n\n".join(parts),
        what=f"correction-not-applied notice for {issue.run_date}",
    )


# --- The pass ---------------------------------------------------------------------


def _fold_notes(issue: Issue) -> list[str]:
    """Drain this correction's anomalies onto the edition's ledger (the ops
    panel and the retro export read it there) and return them as lines."""
    notes = drain_anomalies()
    if notes:
        issue.ops_notes = merge_notes(issue.ops_notes, notes)
    return [f"{n.get('stage')}: {n.get('message')}" for n in notes]


async def _correct_one(
    session: AsyncSession, comment_id, issue_id, provider: LLMProvider, client,
    *, deadline: float | None = None, wait_between_attempts: bool = True,
) -> dict | None:
    """One correction request, start to finish. None when this pass left it
    alone: another run holds the edition, the request is already settled, its
    retry is not due yet, or its last claim may still be live.
    ``deadline``: when the editor call is cut off (``_ask_editor``).
    ``wait_between_attempts=False`` (the panel) retries without the
    ``RETRY_INTERVAL_S`` wait."""
    from ai_news.llm.usage import flush_llm_usage

    issue = await session.get(Issue, issue_id)
    if issue is None or not await try_lock_issue_for_send(session, issue):
        logger.info("Correction for issue %s: another run holds the edition; the "
                    "next pass retries", issue_id)
        return None

    async def leave() -> None:
        # Nothing was changed. The commit only lets the send lock go, so a
        # request this pass passes over is not held against another pass
        # until this one's next commit.
        await session.commit()
        return None

    # Re-read under the lock: the run that held it may have just settled this.
    await session.flush()
    await refresh_issue_columns(session, issue)
    comment = await session.get(ReviewComment, comment_id, populate_existing=True)
    if comment is None or comment.processed or issue.status != IssueStatus.SENT:
        return await leave()
    out = {"issue_id": str(issue.id), "run_date": issue.run_date.isoformat()}
    request = comment.body or ""

    async def give_up(why: str) -> dict:
        comment.processed = True
        note_anomaly("correction", f"a correction request was not applied: {why}")
        _fold_notes(issue)
        await session.commit()
        logger.error("Correction for issue %s NOT applied: %s", issue.run_date, why)
        await _send_not_applied(issue, request, why, client=client)
        return {**out, "outcome": "gave_up"}

    # Seconds since anything last wrote the edition row, which is at least
    # the age of the last claim's stamp (see RETRY_INTERVAL_S).
    touched = to_utc(issue.updated_at)
    quiet_s = (_utcnow() - touched).total_seconds() if touched else float("inf")
    if comment.attempts >= MAX_ATTEMPTS:
        if quiet_s < _CLAIM_LIVE_S:
            return await leave()
        # Every attempt was claimed and none reported back (the process died
        # mid-call): settle it rather than leave it queued for good.
        return await give_up(
            f"the editor pass did not finish on any of its {MAX_ATTEMPTS} attempts")
    if comment.attempts and wait_between_attempts and quiet_s < RETRY_INTERVAL_S:
        logger.info(
            "Correction for issue %s: the retry waits %d more second(s) (attempts "
            "are %d minutes apart)", issue.run_date, RETRY_INTERVAL_S - quiet_s,
            RETRY_INTERVAL_S // 60)
        return await leave()
    # The claim: counted and committed before the call, so this attempt is
    # spent if the process dies in it. The commit released the lock; take it
    # again, and hand the attempt back if no call is going to be made.
    claimed = await _claim(session, comment.id, issue.id)
    await session.commit()
    if not claimed:
        return None
    if not await try_lock_issue_for_send(session, issue):
        await _unclaim(session, comment.id)
        await session.commit()
        return None
    # Between that commit and this lock another pass may have settled the
    # request: read both rows again.
    await refresh_issue_columns(session, issue)
    await session.refresh(comment)
    if comment.processed:
        await _unclaim(session, comment.id)
        await session.commit()
        return None

    failure: str | None = None
    rejected = False
    result: CorrectionResult | None = None
    changes: list[dict] = []
    try:
        data = _correction_input(issue, await _ordered_items(session, issue), request)
        result = await _ask_editor(provider, data, deadline)
        # A SAVEPOINT: a patch that fails halfway leaves the edition exactly
        # as published, never half-corrected.
        async with session.begin_nested():
            changes = await _apply_patches(session, issue, result)
    except Exception as exc:
        # The account, not the request: every call fails this way until the
        # key or the balance is fixed.
        rejected = isinstance(exc, LLMAccountError)
        failure = _failure_label(exc)
        if not rejected:
            logger.warning("Correction attempt for issue %s failed", out["run_date"],
                           exc_info=True)
        # A rolled-back SAVEPOINT expires the rows it touched, and an expired
        # attribute is a lazy load (MissingGreenlet under asyncio): re-read.
        await refresh_issue_columns(session, issue)
        await session.refresh(comment)
    # The call spent tokens whether or not it could be applied.
    await flush_llm_usage(session, provider)

    if rejected:
        # No attempt is spent and nobody is emailed: the request stays queued
        # as it was. One note per edition, and one ERROR line, however many
        # ticks meet the same rejection.
        await _unclaim(session, comment.id)
        noted = any(isinstance(n, dict) and n.get("message") == _ACCOUNT_NOTE
                    for n in issue.ops_notes or [])
        if noted:
            drain_anomalies()
        else:
            note_anomaly("correction", _ACCOUNT_NOTE)
            _fold_notes(issue)
        await session.commit()
        logger.log(logging.INFO if noted else logging.ERROR,
                   "Correction for issue %s: the model account rejected the call; "
                   "the request stays queued and the pass stops", out["run_date"])
        return {**out, "outcome": "account"}

    if failure is not None:
        # Read after the call, not before it: a pass that claimed alongside
        # this one and made no call has given its attempt back by now.
        if comment.attempts >= MAX_ATTEMPTS:
            return await give_up(
                f"the editor pass failed on both attempts (the last failure: {failure})")
        note_anomaly(
            "correction",
            f"a correction attempt failed ({failure}); it is retried once, on the "
            f"first finalize pass at least {RETRY_INTERVAL_S // 60} minutes later, or "
            f"at once with \"{PANEL_LABEL}\" on the ops panel",
        )
        _fold_notes(issue)
        await session.commit()
        return {**out, "outcome": "retry"}

    entry = None
    if changes:
        now = _utcnow()
        entry = {
            "at": now.isoformat(timespec="seconds"),
            "date": config.editorial_today(now).isoformat(),
            "note": result.note or DEFAULT_NOTE,
            "request": request[:_REQUEST_MAX],
            "request_id": str(comment.id),
            "changes": changes,
        }
        issue.corrections = [*(issue.corrections or []), entry]
    # Settled in the same commit as the change: a redelivered mail is refused
    # at the webhook by its Message-Id, and a later pass finds this processed.
    comment.processed = True
    recorded = _fold_notes(issue)
    await session.commit()
    logger.info("Correction for issue %s: %d change(s) applied", issue.run_date, len(changes))
    await _send_ack(issue, request, result, entry, recorded, client=client)
    return {**out, "outcome": "applied" if entry else "no_change", "changes": len(changes)}


async def pending_corrections(session: AsyncSession) -> list[tuple]:
    """``(comment_id, issue_id)`` of every unsettled correction request on a
    SENT edition, oldest first."""
    return (
        await session.execute(
            select(ReviewComment.id, ReviewComment.issue_id)
            .join(Issue, Issue.id == ReviewComment.issue_id)
            .where(
                ReviewComment.kind == str(ReviewCommentKind.CORRECTION),
                ReviewComment.processed.is_(False),
                Issue.status == IssueStatus.SENT,
            )
            .order_by(ReviewComment.created_at, ReviewComment.id)
        )
    ).all()


async def apply_corrections(
    session: AsyncSession | None = None, *, provider: LLMProvider | None = None, client=None,
    budget_s: float | None = None, wait_between_attempts: bool = True,
) -> list[dict]:
    """Apply every pending correction request, oldest first, one editor call
    each; return one result per request this pass acted on (``outcome``:
    ``applied``, ``no_change``, ``retry``, ``gave_up``, or ``account`` when
    the model account rejected the call: nothing was spent, the request
    stays queued, and the pass stops there, since every other call would be
    rejected the same way).

    Commits as it goes, on ANY session: the attempt before its call, and the
    change with the request's ``processed`` stamp after it, so an ack email
    never describes a change that was then rolled back. Each request is
    handled under its edition's send lock (``digest.try_lock_issue_for_send``:
    a loser skips, the next pass retries). The idle case is one query.

    ``budget_s`` bounds the whole pass in wall-clock seconds (the finalize
    pass gives ``PASS_BUDGET_S``, because it runs under the timers' flock):
    every editor call ends by the pass's deadline, a call that is cut off
    there is a failed attempt like any other, and a request is not started
    with under ``_MIN_CALL_SHARE`` of the budget left (it stays queued, no
    attempt spent). None, the panel's, leaves each call to the provider's
    own timeouts: the panel holds no flock, so it can wait for a slow call.
    ``wait_between_attempts=False``, the panel's too, retries a failed
    request without the ``RETRY_INTERVAL_S`` wait.
    """

    async def _run(s: AsyncSession) -> list[dict]:
        pending = await pending_corrections(s)
        if not pending:
            return []
        from ai_news.pipeline.run import discard_stale_anomalies

        # The ledger is process-global: whatever an earlier stage of this
        # process left in it is not about the edition being corrected.
        discard_stale_anomalies("from before the corrections pass")
        prov = provider or get_provider()
        deadline = None if budget_s is None else _clock() + budget_s
        results = []
        for n, (comment_id, issue_id) in enumerate(pending):
            if deadline is not None and deadline - _clock() < budget_s * _MIN_CALL_SHARE:
                logger.info(
                    "Corrections pass: %d request(s) left for the next pass (under "
                    "%.0f%% of the %.0fs budget remains)", len(pending) - n,
                    _MIN_CALL_SHARE * 100, budget_s)
                break
            done = await _correct_one(
                s, comment_id, issue_id, prov, client, deadline=deadline,
                wait_between_attempts=wait_between_attempts)
            if done is not None:
                results.append(done)
                if done["outcome"] == "account":
                    break
        return results

    if session is not None:
        return await _run(session)
    from ai_news.db import session_scope

    async with session_scope() as own:
        return await _run(own)


async def apply_corrections_quietly(
    session: AsyncSession | None = None, *, provider: LLMProvider | None = None, client=None,
    budget_s: float | None = None,
) -> list[dict]:
    """``apply_corrections`` for a caller that must not fail with it: the
    finalize pass, whose results decide the heartbeat. A corrections failure
    is logged and the next pass tries again; it is never a missed digest.

    With no session it runs on its own, so nothing it does or fails to do
    can touch the finalize pass's transaction."""
    try:
        return await apply_corrections(
            session, provider=provider, client=client, budget_s=budget_s)
    except Exception:
        logger.exception("The corrections pass failed; the next finalize pass retries")
        return []
