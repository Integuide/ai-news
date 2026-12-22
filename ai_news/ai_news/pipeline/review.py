"""Human-review loop — preview to the maintainer, then finalize + send.

The flow is two scheduled steps (see DEPLOY.md), with state in the DB so it
survives restarts:

1. **Preview** (``send_preview``) — the assembled issue is emailed to the
   maintainer (``REVIEW_EMAIL``); the issue goes ``IN_REVIEW`` and gets a
   ``review_token`` embedded in the subject so a reply can be matched back.
2. **Reply** (``record_reply``, called by the inbound webhook) — the maintainer
   replies in plain English; we store it as a ``ReviewComment``.
3. **Finalize** (``finalize_issue`` / ``finalize_due_reviews``) — once the
   review window has elapsed, any replies are applied by the LLM revise pass
   (drop/reorder/reword, re-include candidates, or web-search for a suggested
   item — never an unsourced one), then the digest sends to subscribers. No
   reply → it sends as assembled.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
import secrets
import time
from collections.abc import Callable, Set as AbstractSet
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import config, funding
from ai_news.anomalies import (
    drain_anomalies,
    is_degraded,
    make_note,
    merge_notes,
    note_anomaly,
    note_key,
    repeat_mornings,
    stub_assembled,
)
from ai_news.archive_tools import ClientToolkit, archive_toolkit
from ai_news.audio import hold as audio_hold
from ai_news.digest import (
    _checkin_label,
    _checkin_story_title,
    _fmt_source,
    _issue_checkins,
    _issue_funding,
    _issue_icymi,
    _issue_quick_takes,
    _issue_releases,
    _ordered_items,
    _split_checkin_items,
    blurb_markdown,
    funding_numbered,
    funding_when,
    render_issue_text,
    send_issue,
    vibes_markdown,
)
from ai_news.llm import get_provider
from ai_news.llm.prompts import REVISE_TITLE_FENCE_LIMIT
from ai_news.llm.provider import (
    AssembledItem,
    LLMProvider,
    ReviseInput,
    ReviseResult,
    RevisedItem,
    _ensure_digest_prefix,
    _TIP_URL_RE,
    grounded_subject,
)
from ai_news.models import (
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    ReviewCommentKind,
    Subscriber,
    SubscriberList,
    SubscriberStatus,
)
from ai_news.monitoring import send_checked
from ai_news.pipeline.assemble import (
    Appearance,
    _attach_icymi,
    _attach_quick_takes,
    _attach_releases,
    _recent_issue_items,
    appearance_index,
    appearance_of,
    coverage_key,
    covered_urls,
    listed_release_keys,
    quick_take_dedup_key,
    release_update_key,
    release_update_targets,
    exclude_sent_snapshots,
    release_items,
    sent_snapshot_keys,
    snapshot_keys,
    CARD,
    ICYMI,
    RELEASE,
)
from ai_news.pipeline.checkin import apply_checkin_patches
from ai_news.pipeline.itemops import (
    PAGE_VERBATIM_KEY,
    X_ARTICLE_TITLE_KEY,
    ensure_verbatim_quotes,
    fetch_page_metadata,
    get_or_create_item,
    is_url_titled,
    is_verbatim_quotable,
    mark_verbatim_quote,
    note_x_author,
    note_x_media,
    stamp_item,
)
from ai_news.pipeline.media import (
    CRITICAL_PATH_BUDGET_S,
    log_picture_views,
    picture_toolkit,
    read_post_media,
)
from ai_news.pipeline.tips import _score_unscored
from ai_news.sources import base as sources_base
from ai_news.sources import x as x_source
from ai_news.trends import render_trend_context
from integuide.privacy import mask_email

logger = logging.getLogger(__name__)


def _review_token() -> str:
    return secrets.token_urlsafe(12)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_aware(dt: datetime | None) -> datetime | None:
    """SQLite hands back naive datetimes; treat those as UTC for comparison."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _local_floor(anchor: datetime, raw: str, *, name: str) -> datetime | None:
    """Parse an "HH:MM" editorial-wall-clock floor onto the anchor's date.

    DST note: replace() on a zoneinfo datetime silently takes the fold-default
    reading of an ambiguous/nonexistent wall-clock time. Sydney's transitions
    run 02:00-03:00 local, so any sane morning floor (e.g. 08:30) is never in
    that window; a floor configured inside it would merely shift by an hour
    twice a year.
    """
    if not raw:
        return None
    try:
        hh, mm = raw.strip().split(":")
        floor = anchor.astimezone(config.EDITORIAL_TZ).replace(
            hour=int(hh), minute=int(mm), second=0, microsecond=0
        )
    except (ValueError, TypeError):
        logger.warning("Invalid %s %r (want HH:MM) — ignoring", name, raw)
        return None
    return floor.astimezone(timezone.utc)


def _review_deadline(
    anchor: datetime,
    *,
    has_reply: bool = True,
    last_reply_at: datetime | None = None,
    grace_may_extend: bool = True,
) -> datetime:
    """When finalize may send: the email-anchored window, raised to the floor(s).

    The base deadline is ``anchor + REVIEW_WINDOW_MINUTES`` (the reviewer's
    guaranteed reply time from the moment the preview email could be in their
    inbox). When ``REVIEW_DEADLINE_LOCAL_TIME`` is set ("HH:MM", editorial
    timezone) the deadline is additionally floored to that wall-clock time on
    the anchor's editorial date — the preview pipeline starts early, and
    without the floor an 07:00 email would show (and enforce) an ~08:00
    deadline, ahead of the reviewer's morning. A late preview is unaffected:
    its email-anchored deadline is already past the floor.

    With ``has_reply=False`` and ``REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME`` set,
    that later floor applies TOO (both floors, max wins — the no-reply deadline
    can never land before the replied one): a silent morning holds the
    unreviewed digest until e.g. 09:30, while a recorded reply still sends at
    the earlier floor.

    A recorded reply SETS the deadline: with ``last_reply_at`` set (and
    ``REVIEW_REPLY_GRACE_MINUTES`` >= 0) the deadline is last reply + grace.
    Before the floor that ACCELERATES it: the window and floors protect the
    reviewer's time, and an explicit reply waives them. After the floor it
    waits the grace out (2026-12-05, the maintainer's yes to the 12-04
    retro): until then a reply after 08:30 started the revise on the next
    one-minute tick, and on 11-28 his second email, sent 60 s after the
    first, was stored and never applied. A silent morning
    (``last_reply_at=None``) is untouched.

    ``grace_may_extend=False`` keeps the pre-2026-12-05 rule, min(the
    window/floor deadline, last reply + grace), so the grace only ever
    lowers the deadline. The 10:00 primary finalize and a manual finalize
    pass it: the primary is the sent-by heartbeat check, and a reply at
    09:59 must not turn it into a "did NOT send" alarm for a send the next
    tick makes; an operator who runs a finalize by hand wants it now.
    An extended deadline is capped at the day's last catch-up tick
    (``_LAST_CATCHUP_TICK_LOCAL``), so a reply in that tick's grace still
    sends the same day, as it did under the min rule.
    """
    deadline = anchor + timedelta(minutes=config.REVIEW_WINDOW_MINUTES)
    floors = [
        _local_floor(anchor, config.REVIEW_DEADLINE_LOCAL_TIME,
                     name="REVIEW_DEADLINE_LOCAL_TIME"),
    ]
    if not has_reply:
        floors.append(
            _local_floor(anchor, config.REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME,
                         name="REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME")
        )
    deadline = max([deadline, *[f for f in floors if f is not None]])
    if last_reply_at is not None and config.REVIEW_REPLY_GRACE_MINUTES >= 0:
        after_reply = last_reply_at + timedelta(
            minutes=config.REVIEW_REPLY_GRACE_MINUTES
        )
        kept = min(deadline, after_reply)
        if not grace_may_extend:
            deadline = kept
        else:
            # Past the floor the grace may push the deadline out, but never
            # beyond the day's last catch-up tick: a reply at 15:54 would
            # otherwise get a 15:56 deadline that no tick reaches, and the
            # edition would wait for the next morning's sweep. The last tick
            # is read on the REPLY's editorial date, so a reply to a held
            # edition a day later still gets its grace.
            last_tick = _local_floor(
                last_reply_at, _LAST_CATCHUP_TICK_LOCAL,
                name="_LAST_CATCHUP_TICK_LOCAL",
            )
            if last_tick is not None and after_reply > last_tick:
                deadline = max(kept, last_tick)
            else:
                deadline = after_reply
    return deadline


def review_window_elapsed(
    issue: Issue,
    *,
    now: datetime | None = None,
    has_reply: bool = True,
    last_reply_at: datetime | None = None,
    grace_may_extend: bool = True,
) -> bool:
    """True once the review deadline has passed.

    The anchor (``review_sent_at``) is stamped when the preview email goes out —
    so the reviewer always gets the full window from the moment they could see
    the email, and never sooner than the ``REVIEW_DEADLINE_LOCAL_TIME`` floor
    (see ``_review_deadline``; with ``has_reply=False`` the later
    ``REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME`` floor applies too, and with
    ``last_reply_at`` set the reply-grace acceleration applies). On a replied
    morning the next catch-up tick after reply + grace sends; a silent morning
    holds until the no-reply floor (prod 09:30) and that minute's tick sends;
    after a slow pipeline the catch-up finalize timer sends within minutes
    of the window clearing instead.
    """
    anchor = _as_aware(issue.review_sent_at)
    if anchor is None:
        return True
    now = now or _utcnow()
    return now >= _review_deadline(
        anchor, has_reply=has_reply, last_reply_at=last_reply_at,
        grace_may_extend=grace_may_extend,
    )


async def _active_subscriber_count(session: AsyncSession) -> int:
    # Digest list only — this feeds the preview banner's "will go to N
    # subscribers", and the finalize send is scoped the same way.
    return (
        await session.execute(
            select(func.count())
            .select_from(Subscriber)
            .where(
                Subscriber.status == SubscriberStatus.ACTIVE,
                Subscriber.list_key == SubscriberList.DIGEST,
            )
        )
    ).scalar_one()


# --- Preview rendering ------------------------------------------------------


def _local_clock(dt: datetime) -> str:
    # Editorial (Sydney) wall clock the reviewer thinks in, not UTC — the
    # timers are anchored to that zone too. lstrip("0") drops the leading hour
    # zero portably (%-I is glibc-only); lowercase only the am/pm, keep the %Z
    # abbreviation (AEST/AEDT, DST-aware) upper-cased -> e.g. "8:50am AEST".
    local = dt.astimezone(config.EDITORIAL_TZ)
    return local.strftime("%I:%M%p").lstrip("0").lower() + " " + local.strftime("%Z")


def _ops_entries(issue: Issue) -> list[dict]:
    return [n for n in issue.ops_notes or [] if isinstance(n, dict)]


def _count(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _edition_shape_line(issue: Issue, items: list[Item]) -> str:
    """The edition in one line: "5 stories · 2 releases · 3 cards · check-in · Vibes".

    Cards, the check-in and Vibes are in a normal edition, so a missing one is
    named ("NO Vibes") unless its config switch is off; releases, ICYMI and
    funding lines are occasional, so they are listed only when present.
    """
    parts = [_count(len(items), "story", "stories") if items else "NO stories"]
    releases, cards, icymi = (
        len(_issue_releases(issue)), len(_issue_quick_takes(issue)), len(_issue_icymi(issue))
    )
    checkins = len(_issue_checkins(issue))
    if releases:
        parts.append(_count(releases, "release"))
    grants = len(_issue_funding(issue))
    if grants:
        parts.append(_count(grants, "funding line"))
    if cards:
        parts.append(_count(cards, "card"))
    elif config.QUICK_TAKES_MAX:
        parts.append("NO cards")
    if icymi:
        parts.append(f"{icymi} ICYMI")
    if checkins:
        parts.append("check-in" if checkins == 1 else f"{checkins} check-ins")
    elif config.CHECKIN_ENABLED:
        parts.append("NO check-in")
    if (issue.vibes or "").strip():
        parts.append("Vibes")
    elif config.VIBES_ENABLED:
        parts.append("NO Vibes")
    return " · ".join(parts)


# How many earlier SENT editions the preview compares today's notes with, and
# how many mornings a note must have shown on before it is "still failing".
_OPS_MEMORY_EDITIONS = 7
_STILL_FAILING_MORNINGS = 3


async def _recent_ops_notes(session: AsyncSession, issue: Issue) -> list:
    """The ``ops_notes`` of the last SENT editions before ``issue``, newest
    first: what the preview compares today's notes with."""
    return list((
        await session.execute(
            select(Issue.ops_notes)
            .where(Issue.status == IssueStatus.SENT, Issue.run_date < issue.run_date)
            .order_by(Issue.run_date.desc(), Issue.sent_at.desc())
            .limit(_OPS_MEMORY_EDITIONS)
        )
    ).scalars().all())


def _run_health_line(issue: Issue, history: list | None = None) -> str:
    """The run in one line: "Run: clean" or how many notes, from which stages
    (and, when some repeat earlier mornings, how many are new today)."""
    entries = _ops_entries(issue)
    if not entries:
        return "Run: clean (no operational notes)."
    stages: dict[str, int] = {}
    for n in entries:
        stage = str(n.get("stage", "?"))
        stages[stage] = stages.get(stage, 0) + 1
    tally = ", ".join(s if c == 1 else f"{s} x{c}" for s, c in stages.items())
    degraded = sum(1 for n in entries if is_degraded(n))
    repeats = repeat_mornings(entries, history or [])
    fresh = sum(1 for n in entries if note_key(n) not in repeats)
    return (
        f"Run: {_count(len(entries), 'note')} ({tally})"
        + (f", {degraded} degrading the edition" if degraded else "")
        + (f", {fresh} new today" if repeats else "")
        + ", see OPERATIONAL NOTES below the edition."
    )


def _at_a_glance(
    issue: Issue, items: list[Item], history: list | None = None,
) -> tuple[str, str]:
    """(lead, glance) for the preview banner: what must be read before anything else.

    ``glance`` is the two lines that sit directly under the banner's first:
    the edition's shape and the run's health. ``lead`` is empty on a normal
    day; when a note says the edition itself is degraded
    (``anomalies.is_degraded``) it names each one ABOVE the banner, because a
    silent morning ships that edition as it stands, unless the stub fallback
    assembled it, which a silent morning holds (``anomalies.stub_assembled``):
    the lead says which of the two silence will do.
    """
    degraded = [n for n in _ops_entries(issue) if is_degraded(n)]
    lead = ""
    if degraded:
        lead = "\n".join([
            "DEGRADED EDITION (no editor wrote it: it is HELD, not sent, unless you reply):"
            if stub_assembled(issue.ops_notes) else
            "DEGRADED EDITION (it still sends as it stands if you don't reply):",
            *[f"- {n.get('message', '')}" for n in degraded],
        ]) + "\n"
    return lead, f"{_edition_shape_line(issue, items)}\n{_run_health_line(issue, history)}\n"


def _preview_banner_text(
    deadline: datetime,
    subscriber_count: int,
    no_reply_deadline: datetime | None = None,
    *,
    lead: str = "",
    glance: str = "",
    holds_on_silence: bool = False,
) -> str:
    # With reply-grace acceleration on (the default), "reply by X and it ships
    # at X" is no longer the truth — a reply ships ~grace + one catch-up tick
    # later, whenever it arrives. The banner promises what finalize enforces.
    accel = config.REVIEW_REPLY_GRACE_MINUTES >= 0
    if holds_on_silence:
        # A stub-assembled edition: finalize_issue holds it at the no-reply
        # deadline instead of sending it, so no line here may promise a send.
        silent_at = max(deadline, no_reply_deadline or deadline)
        timing = (
            f"This goes to {subscriber_count} subscriber(s) only once you "
            "reply: the automatic fallback assembled it, not the editor. A "
            "reply (one email with all your edits) ships "
            + ("within minutes" if accel else f"at ~{_local_clock(deadline)}")
            + f"; with no reply by ~{_local_clock(silent_at)} it is held, not "
            "sent, and you get one alert.\n"
        )
    elif no_reply_deadline is not None and no_reply_deadline > deadline:
        if accel:
            timing = (
                f"This goes to {subscriber_count} subscriber(s): reply (one email "
                f"with all your edits) and they ship within minutes; with no "
                f"reply it sends as-is at ~{_local_clock(no_reply_deadline)}.\n"
            )
        else:
            timing = (
                f"This goes to {subscriber_count} subscriber(s): reply by "
                f"~{_local_clock(deadline)} and "
                f"your edits ship then; with no reply it sends as-is at "
                f"~{_local_clock(no_reply_deadline)}.\n"
            )
    elif accel:
        timing = (
            f"This goes to {subscriber_count} subscriber(s) at "
            f"~{_local_clock(deadline)} unless you reply — a reply (one email "
            "with all your edits) ships them within minutes.\n"
        )
    else:
        timing = (
            f"This goes to {subscriber_count} subscriber(s) at "
            f"~{_local_clock(deadline)} unless you reply.\n"
        )
    return (
        lead
        + "REVIEW PREVIEW — not yet sent.\n"
        + glance
        + timing +
        "Reply in plain English with any changes — drop/reorder/reword items, fix "
        "the subject, pull in one of the REJECTED STORIES listed below, "
        "or ask for a story that isn't here at "
        "all (I'll web-search for a source). I'll use my judgement, only add items "
        "I can find a real source for, and send the result. "
        + ("Reply just 'looks good' to send it as it stands, with no editor pass."
           if holds_on_silence else
           "Reply just 'looks good' to send as-is with no editor pass, or stay silent.")
    )


def _render_ops_notes_section(issue: Issue, history: list | None = None) -> str:
    """The reviewer-only pipeline-health block: the run's recorded anomalies.

    ``issue.ops_notes`` is the drained anomaly ledger (``ai_news/anomalies.py``
    — X API failures, fetch failures, batch fallbacks, …). First among the
    appendices because it *explains* the day's oddities: an unfetchable tweet,
    a thin source, a degraded assembly. Reviewer-only; never a subscriber or
    public surface (the 2026-08-05 X-credit outage was diagnosed by the
    maintainer after the send — this puts the evidence in the preview).

    ``history`` (:func:`_recent_ops_notes`) gives the block a memory: a note
    earlier editions also carried says for how many mornings, and one on its
    third morning or later moves to a short "Still failing" group at the top,
    so a new note is not buried among old ones (a source down for 11 days read
    the same on day 11 as on day 1, 2026-10-30..11-09). Rendering only: the
    annotation is never written to ``Issue.ops_notes``.
    """
    entries = _ops_entries(issue)
    if not entries:
        return ""  # a header over nothing would read as a rendering bug
    lines = [
        "─" * 60,
        "OPERATIONAL NOTES (reviewer-only — pipeline anomalies this run)",
        "These may explain odd behaviour today (missing tweets, thin sources).",
        "",
    ]
    repeats = repeat_mornings(entries, history or [], lookback=_OPS_MEMORY_EDITIONS)

    def line(n: dict, *, stamp: bool) -> str:
        count = f" (x{n['count']})" if n.get("count", 1) > 1 else ""
        at = f"[{n.get('at')}] " if stamp and n.get("at") else ""
        mark = "DEGRADED " if is_degraded(n) else ""
        again = f" ({repeats[note_key(n)][1]})" if note_key(n) in repeats else ""
        return f"- {mark}{at}{n.get('stage', '?')}: {n.get('message', '')}{count}{again}"

    # A note that degrades the edition itself leads its group, marked (the
    # banner names it too); the rest keep their arrival order.
    ordered = sorted(entries, key=lambda n: not is_degraded(n))
    chronic = [
        n for n in ordered
        if repeats.get(note_key(n), (0, ""))[0] >= _STILL_FAILING_MORNINGS
    ]
    if not chronic:
        return "\n".join(lines + [line(n, stamp=True) for n in ordered])
    lines.append(f"Still failing ({_STILL_FAILING_MORNINGS} or more recent mornings):")
    lines += [line(n, stamp=False) for n in chronic]
    rest = [n for n in ordered if n not in chronic]
    if rest:
        lines += ["", "New or recent:", *[line(n, stamp=True) for n in rest]]
    return "\n".join(lines)


_COVERED_TAKE_TAG = " · take on a story we already ran"


def _issue_covered_take_keys(issue: Issue) -> set[str]:
    """Dedup keys of the take-shaped posts an edition's editor listed as
    already covered and assembly kept in the pool
    (``draft_snapshot["covered_takes"]``, 2026-09-17)."""
    draft = issue.draft_snapshot if isinstance(issue.draft_snapshot, dict) else {}
    urls = draft.get("covered_takes")
    if not isinstance(urls, list):
        return set()
    return {quick_take_dedup_key(u) for u in urls if isinstance(u, str) and u}


async def _covered_take_keys(session: AsyncSession, issue: Issue) -> set[str]:
    """:func:`_issue_covered_take_keys` for today's edition unioned with the
    SENT editions of the candidate window. Both appendices tag these: since
    the same-piece rule (2026-09-08) a spared take sits in REJECTED STORIES
    and QUICK TAKE CANDIDATES for the WHOLE 2-day window, indistinguishable
    from a story the editor never weighed — and yesterday's call must not
    depend on today's editor happening to list the post again. The tag shows
    the editor's call, and that the post is still pull-able as a card or
    story by replying."""
    keys = _issue_covered_take_keys(issue)
    rows = (
        await session.execute(
            select(Issue)
            .where(Issue.status == IssueStatus.SENT, Issue.draft_snapshot.isnot(None))
            .order_by(Issue.run_date.desc())
            .limit(config.CANDIDATE_WINDOW_DAYS)
        )
    ).scalars().all()
    for prev in rows:
        keys |= _issue_covered_take_keys(prev)
    return keys


_LISTED_RELEASE_TAG = " · listed under Notable AI Releases"


def _issue_release_keys(issue: Issue) -> set[str]:
    """The identities (announcement + thread) of today's release lines — a
    pool row behind one IS in the email as a register line, so both
    appendices tag it rather than hide it: a release stays promotable to a
    story or a card by reply. The pool filter's own keys for the edition's
    release lines (``assemble.snapshot_keys``)."""
    return snapshot_keys(issue, (RELEASE,))[1]


def _release_tag(issue_keys: AbstractSet[str], url: str | None) -> str:
    u = (url or "").strip()
    if not u or not issue_keys:
        return ""
    return (_LISTED_RELEASE_TAG
            if coverage_key(u) in issue_keys or quick_take_dedup_key(u) in issue_keys
            else "")


def _short_title(title: str | None, limit: int = 60) -> str:
    t = " ".join((title or "").split())
    return t if len(t) <= limit else t[: limit - 1].rstrip() + "…"


# assemble.Appearance kinds → how the preview's tag reads them.
_APPEARANCE_PHRASES = {
    "story": "ran as a story",
    "story_link": "linked inside a story",
    "checkin_link": "linked in the check-ins",
    "icymi_link": "linked in In Case You Missed It",
    "vibes_link": "linked in Claude's Vibes",
}


async def _appearance_tags(
    session: AsyncSession, issue: Issue, items: list[Item]
) -> dict[str, Appearance]:
    """Where a reader already met each page — today's draft first, then the
    recent SENT editions (:func:`assemble.appearance_index`). Both appendices
    tag a candidate from it; a tag, never a filter: a page cited in passing
    can still deserve its own story."""
    return await appearance_index(session, (issue, items))


def _appearance_tag(tags: dict[str, Appearance], url: str | None) -> str:
    a = appearance_of(tags, url)
    if a is None:
        return ""
    when = "today" if a.run_date is None else f"on {a.run_date.day} {a.run_date:%b}"
    title = f' ("{_short_title(a.title)}")' if a.title else ""
    return f" · {_APPEARANCE_PHRASES.get(a.kind, 'shown')} {when}{title}"


def _render_rejected_section(
    items: list[Item], covered: AbstractSet[str] = frozenset(),
    listed: AbstractSet[str] = frozenset(),
    seen: dict[str, Appearance] | None = None,
    reasons: dict[str, str] | None = None,
) -> str:
    """The reviewer-only appendix: today's scored-but-not-selected candidates.

    Shown ONLY in the preview (never in the subscriber digest) so the maintainer
    can see what was left on the cutting-room floor and reply to pull any back in.
    ``covered`` — :func:`_covered_take_keys` — tags the posts the editor
    judged to be takes on a story we already ran; ``seen`` —
    :func:`_appearance_tags` — the pages an edition already showed readers;
    ``reasons`` — the editor's ``passed_over`` (item id → a few words) — adds
    an "Editor:" line under the top-scored entries. ``items`` arrive score
    order; past ``REVIEW_REJECTED_LIST_MAX`` they fold into a count line,
    except a tip or an entry with a reason.
    """
    seen = seen or {}
    reasons = reasons or {}
    items, folded = _fold_past_cap(
        items, config.REVIEW_REJECTED_LIST_MAX,
        lambda it: it.maintainer_pick or str(it.id) in reasons)
    lines = [
        "─" * 60,
        "REJECTED STORIES (reviewer-only — not in the email above)",
        "Scored as relevant today but not selected. Reply to pull any back in —",
        "or ask for a story that isn't listed and I'll web-search for a source.",
        "\"ran as\" / \"linked\" tags are checked against our editions; an",
        "\"Editor:\" line is the editor's own reason for leaving a story out.",
        "",
    ]
    for i, it in enumerate(items, 1):
        src = it.effective_source_name or "web"
        score = f" · relevance {it.relevance_score}" if it.relevance_score is not None else ""
        # Surface a rejected maintainer tip loudly — the one rejection the
        # reviewer will most want to overrule with a reply.
        pick = " · YOUR TIP" if it.maintainer_pick else ""
        # Advisory routing: an above-threshold flagged item sits in BOTH
        # reviewer pools — say so, or the double listing reads as a duplicate.
        # A reply can run it as a story (from here) or a card (from there).
        both = " · also a Quick Take candidate" if it.quick_take else ""
        judged = _COVERED_TAKE_TAG if quick_take_dedup_key(it.url or "") in covered else ""
        # A release-register row is in the email (as its one line) — say so.
        rel = _release_tag(listed, it.url)
        lines.append(f"{i}. {it.title}")
        lines.append(f"   {it.url}")
        lines.append(f"   [{src}{score}{pick}{both}{judged}{rel}"
                     f"{_appearance_tag(seen, it.url)}]")
        why = reasons.get(str(it.id))
        if why:
            lines.append(f"   Editor: {why}")
        lines.append("")
    if folded:
        lines.append(_folded_line(folded, "name a story or paste its URL to pull "
                                          "it in."))
    return "\n".join(lines).rstrip()


def _fold_past_cap(
    items: list[Item], cap: int, always: Callable[[Item], object]
) -> tuple[list[Item], list[Item]]:
    """Split a score-ordered appendix pool into (listed, folded): the first
    ``cap`` entries, plus any later one ``always`` keeps, are listed; the
    rest fold into :func:`_folded_line`. ``cap`` 0 lists everything. The
    listed entries are renumbered from 1, and the revise editor resolves a
    reply's "#N" against the preview text it is given, so a fold never
    shifts what a number means."""
    listed: list[Item] = []
    folded: list[Item] = []
    for i, it in enumerate(items):
        (listed if not cap or i < cap or always(it) else folded).append(it)
    return listed, folded


def _folded_line(folded: list[Item], ask: str) -> str:
    """The count line a capped appendix ends with. The revise editor still
    gets the whole pool, so ``ask`` says how a reply reaches a folded one."""
    scores = [it.relevance_score or 0 for it in folded]
    return (f"…and {len(folded)} more, scored {min(scores)}–{max(scores)}, not "
            f"listed. The editor still has every one: {ask}")


def _render_retired_section(items: list[Item]) -> str:
    """The reviewer-only retired-stories audit: today's already-covered drops.

    Assembly retires candidates the editor matched to already-SENT coverage
    (they leave the pool and the REJECTED appendix for good), which removes
    the surface where a wrong "we already ran this" call would have been
    visible — so this compact block keeps the day's dedup judgement
    auditable at a glance. One line each, no blurbs: the point is "did the
    editor bin anything real?", and a reply with the URL pulls it back
    (the revise add-by-URL path re-activates a DROPPED row).
    """
    lines = [
        "─" * 60,
        "RETIRED AS ALREADY COVERED (reviewer-only)",
        "The editor matched these to stories we already ran; they won't be",
        "considered again. Reply with the URL to pull one back in.",
        "",
    ]
    for it in items:
        # A retired tip is the retirement the reviewer will most want to
        # audit — the same YOUR TIP marker as the REJECTED appendix.
        pick = " · YOUR TIP" if it.maintainer_pick else ""
        lines.append(f"- {it.title}{pick}")
        lines.append(f"  {it.url}")
    return "\n".join(lines)


def _render_quiet_checkins_section(issue: Issue) -> str:
    """The reviewer-only check-in audit: notes for the "no significant update"
    stories (or "" when no story was demoted).

    Readers see those stories as bare linked headlines in the email body
    above, so the note that justified each demotion is otherwise invisible in
    the preview — this block keeps the writer's "nothing happened" calls
    auditable the same morning; a reply can surface a story in full or fix
    its note.
    """
    blocks: list[str] = []
    for c in _issue_checkins(issue):
        significant, quiet = _split_checkin_items(c)
        if not quiet:
            continue
        blocks.append(f"{_checkin_label(c)}:")
        # Numbered as the email body numbers them (continuing from the
        # significant list), so a reply's positional "story 4" and this
        # appendix agree on which story that is.
        for i, ci in enumerate(quiet, len(significant) + 1):
            blocks.append(f"{i}. {_checkin_story_title(ci)}")
            note = (ci.get("update") or "").strip()
            # A flag-only story (the writer demoted it without prose) still
            # lists — an unexplained absence would defeat the audit.
            blocks.append(f"  {note}" if note else "  (the writer left no note)")
        blocks.append("")
    if not blocks:
        return ""
    lines = [
        "─" * 60,
        "QUIET CHECK-IN STORIES (reviewer-only — headline-only in the email above)",
        "The check-in writer found no significant update for these; readers see",
        "just the linked headline. Its note for each, in case you disagree —",
        "reply to surface a story in full or rewrite a note (a rewritten note",
        "surfaces the story unless you say to keep it tucked away).",
        "",
    ]
    return "\n".join(lines + blocks).rstrip()


def _render_release_updates_section(issue: Issue) -> str:
    """The reviewer's view of this edition's updates to past releases
    (``Issue.release_updates``), or "" when it has none. They reach readers
    only on /releases, under the past edition's line, once this edition is
    sent; the email above doesn't carry them, so this is the one place the
    reviewer sees them before they go public."""
    updates = [u for u in issue.release_updates or [] if isinstance(u, dict)]
    if not updates:
        return ""
    lines = [
        "─" * 60,
        "RELEASE UPDATES (for /releases only — not in the email above)",
        "Each is added under the release's line from a past edition once this",
        "edition is sent; that edition itself never changes. Reply to drop one",
        "or to correct it.",
        "",
    ]
    for i, u in enumerate(updates, 1):
        facts = [f"{label}: {u[key]}" for label, key in
                 (("Score", "aa_score"), ("Price", "cost"), ("Kind", "kind")) if u.get(key)]
        lines += [
            f"{i}. {u.get('name')} (listed {u.get('listed_on')})",
            f"   What changed: {u.get('note')}",
            *([f"   {' · '.join(facts)}"] if facts else []),
            f"   Read on: {u.get('source_url')}",
            "",
        ]
    return "\n".join(lines).rstrip()


def _render_funding_check_section(issue: Issue) -> str:
    """The reviewer-only funding audit: each "Funding and Fellowships" line
    with its opportunity id and the page's own sentence (or "" when the
    edition lists none). Numbered as the email lists them (first listings,
    then the closing reminders).

    A date here was found by our own code, written out in the sentence shown,
    on the linked page as our fetch received it; whether that sentence means
    the deadline is the model's reading, narrowed by a closing-word rule
    (``funding.deadline_sentence``), and the costly mistake is a wrong
    deadline in an email, so the reviewer sees the sentence it came from. A
    reply may remove a line, have its words reworded, or have a page read
    again or a new one read (revise's ``funding`` patch); what a removal
    reaches is ``funding.remove_lines``'s, and a date or a fact changes only
    through a read (docs/funding.md, "The editor's changes"). The numbers here are the
    ones the editor's prompt and the revise ack use
    (``prompts.funding_editor_lines``)."""
    numbered = funding_numbered(_issue_funding(issue))
    if not numbered:
        return ""
    lines = [
        "─" * 60,
        "FUNDING AND FELLOWSHIPS CHECK (reviewer-only — ids and sources for the",
        "lines above)",
        "Each date, size, length and place was found on the linked page, in the",
        "sentence shown. Reply to remove a line (by its number, name or id):",
        "removing it takes it out of this edition and any other unsent one, off",
        "/grants, and the opportunity is never listed again; an edition already",
        "sent keeps its line unless you send a Correction: on that edition. Or",
        "ask for a line's name or note to be reworded, for its page to be read",
        "again (a date that moved), or for another opportunity's page to be read",
        "and listed: the editor writes the words, and our code reads the date and",
        "the facts from the page.",
        "",
    ]
    for i, e in numbered:
        why = "closing reminder" if e["why"] == "closing" else "first listing"
        quote = " ".join(e["deadline_quote"].split())
        lines += [
            f"{i}. {e['name']} ({why})",
            f"   {funding_when(e['deadline'], e['rolling'])}",
            f"   id: {e['opportunity_id']}",
            f'   page says: "{quote}"' if quote else
            "   page says: (no sentence — the page gave no date we could check)",
            *(f'   {fact}: {e[fact]} (page says: '
              + " / ".join(f'"{" ".join(q.split())}"' for q in e["fact_quotes"].get(fact, []))
              + ")" for fact in ("size", "length", "place") if e[fact]),
            f"   {e['url']}",
            "",
        ]
    return "\n".join(lines).rstrip()


def _render_quick_take_candidates_section(
    issue: Issue, items: list[Item], covered: AbstractSet[str] = frozenset(),
    listed: AbstractSet[str] = frozenset(), seen: dict[str, Appearance] | None = None,
) -> str:
    """The reviewer-only Quick-Takes appendix: today's flagged shortform pool.

    Makes the section reviewable like the news list: the chosen cards already
    render in the email body above, so this section shows the flagged pool
    (chosen ones marked) for a reply to reshuffle — and an empty pool
    says WHY there are no quick takes today instead of leaving the absence
    unexplained. Past ``REVIEW_QUICK_TAKE_LIST_MAX`` entries (score order)
    the rest fold into a count line, as REJECTED STORIES does; a CHOSEN
    card or a maintainer tip always lists.

    Unquotable candidates are marked too (the misquote guard's verdict,
    recomputed here from the same rule): a pick the guard dropped at assembly
    would otherwise just silently vanish — the mark tells the reviewer why a
    card is missing and that a "pull in #3" reply can't quote that item
    either. Safe to read ``it.source`` here: the pool query selectinloads it.
    """
    lines = [
        "─" * 60,
        "QUICK TAKE CANDIDATES (reviewer-only — shortform quotables the scorer flagged)",
    ]
    chosen_urls = {qt.get("url") for qt in _issue_quick_takes(issue)}
    # Folded before the UNQUOTABLE legend is decided, so the legend never
    # explains a mark no listed entry carries.
    items, folded = _fold_past_cap(
        items, config.REVIEW_QUICK_TAKE_LIST_MAX,
        lambda it: it.url in chosen_urls or it.maintainer_pick)
    unquotable_urls = {
        it.url for it in items
        if not is_verbatim_quotable(it, it.source.type if it.source else None)
    }
    if chosen_urls:
        lines.append(
            "Today's picks render as quote cards above (marked CHOSEN below). "
            "Reply to reorder, swap, or drop them."
        )
    elif items:
        lines.append("None was chosen for today's edition — reply to pull some in.")
    else:
        lines.append(
            "No Quick Takes today: the scorer flagged no shortform candidates."
        )
        return "\n".join(lines)
    if unquotable_urls:
        lines.append(
            "UNQUOTABLE = we couldn't verify the post's own text (only a "
            "description), so it can't ship as a quote card — a pick of one "
            "gets dropped rather than shipped with an unverified quote."
        )
    lines.append("")
    for i, it in enumerate(items, 1):
        src = _fmt_source(it) or it.effective_source_name or "web"
        mark = " · CHOSEN" if it.url in chosen_urls else ""
        if it.url in unquotable_urls:
            mark += " · UNQUOTABLE"
        mark += _release_tag(listed, it.url)
        # A tipped tweet routes to this pool (tips.py flags X-status tips
        # quick_take), which takes it OUT of the REJECTED STORIES appendix —
        # so its YOUR TIP tag must follow it here, or the maintainer's own
        # tip becomes an anonymous line when the editor doesn't card it.
        if it.maintainer_pick:
            mark += " · YOUR TIP"
        if quick_take_dedup_key(it.url or "") in covered:
            mark += _COVERED_TAKE_TAG
        mark += _appearance_tag(seen or {}, it.url)
        lines.append(f"{i}. {it.title}")
        lines.append(f"   {it.url}")
        lines.append(f"   [{src}{mark}]")
        lines.append("")
    if folded:
        lines.append(_folded_line(folded, "name a post or paste its URL to card "
                                          "it."))
    return "\n".join(lines).rstrip()


def render_preview(
    issue: Issue,
    items: list[Item],
    *,
    deadline: datetime,
    subscriber_count: int,
    token: str,
    rejected: list[Item] | None = None,
    quick: list[Item] | None = None,
    retired: list[Item] | None = None,
    no_reply_deadline: datetime | None = None,
    covered: set[str] | None = None,
    seen: dict[str, Appearance] | None = None,
    history: list | None = None,
) -> tuple[str, str]:
    """Return (subject, text) for the maintainer's review preview.

    The same content subscribers will receive (plus a banner), with
    reviewer-only appendices the real digest never carries: "OPERATIONAL
    NOTES" (``issue.ops_notes`` — the run's anomaly ledger), "REJECTED STORIES"
    (``rejected``), "RETIRED AS ALREADY COVERED" (``retired`` — the audit
    trail for assembly's already-covered drops), "QUIET CHECK-IN STORIES"
    (self-derived from ``issue.checkins`` — the writer's notes for stories
    demoted to headline-only), "FUNDING AND FELLOWSHIPS CHECK" (self-derived
    from ``issue.funding`` — each line's id and its page's own sentence), and
    "QUICK TAKE CANDIDATES" (``quick``) — for
    the latter, pass a list, possibly empty, to include the section; ``None``
    omits it entirely. ``covered`` — :func:`_covered_take_keys` — tags the
    editor-spared takes in both appendices (defaults to today's edition's own);
    ``seen`` — :func:`_appearance_tags` — tags the pages an edition already
    showed readers, in both; the editor's ``passed_over`` reasons come from
    the issue's own draft snapshot. ``history`` — :func:`_recent_ops_notes` —
    lets OPERATIONAL NOTES say for how many mornings a note has repeated.
    Deliberately plain text with NO HTML part — clients prefer the HTML part
    when present, which would hide the banner and the appendices and make the
    preview look like the already-sent digest.
    """
    base_subject = issue.subject or "AI News digest"
    lead, glance = _at_a_glance(issue, items, history)
    # The token marker survives a "Re:" reply so the webhook can match it back.
    # A degraded edition says so in the inbox list, before the mail is opened.
    subject = (
        f"[AI News review] {'DEGRADED: ' if lead else ''}{base_subject} "
        f"[ai-news#{token}]"
    )
    text = render_issue_text(
        issue, items, None,
        banner=_preview_banner_text(
            deadline, subscriber_count, no_reply_deadline, lead=lead, glance=glance,
            holds_on_silence=stub_assembled(issue.ops_notes),
        ),
    )
    ops_section = _render_ops_notes_section(issue, history)
    if ops_section:
        text += "\n\n" + ops_section
    if covered is None:
        covered = _issue_covered_take_keys(issue)
    listed = _issue_release_keys(issue)
    draft = issue.draft_snapshot if isinstance(issue.draft_snapshot, dict) else {}
    reasons = draft.get("passed_over")
    if rejected:
        text += "\n\n" + _render_rejected_section(
            rejected, covered, listed, seen,
            reasons if isinstance(reasons, dict) else None)
    if retired:
        text += "\n\n" + _render_retired_section(retired)
    quiet_section = _render_quiet_checkins_section(issue)
    if quiet_section:
        text += "\n\n" + quiet_section
    funding_section = _render_funding_check_section(issue)
    if funding_section:
        text += "\n\n" + funding_section
    updates_section = _render_release_updates_section(issue)
    if updates_section:
        text += "\n\n" + updates_section
    if quick is not None:
        text += "\n\n" + _render_quick_take_candidates_section(issue, quick, covered,
                                                               listed, seen)
    return subject, text


# --- Step 1: preview --------------------------------------------------------


async def send_preview(
    session: AsyncSession,
    issue: Issue,
    *,
    client=None,
    subscriber_count: int | None = None,
) -> bool:
    """Email the issue to the maintainer and mark it IN_REVIEW.

    Returns True if the issue was put into review. With no REVIEW_EMAIL set we
    log a warning and still mark it IN_REVIEW (finalize will send after the
    window) so the pipeline degrades gracefully rather than stalling. Raises
    ``digest.DuplicateEditionError``, having emailed nothing, when the day
    already has a live edition (``ux_issues_live_run_date``).

    The review window is anchored **here, at preview-email time** — the reviewer
    gets the full ``REVIEW_WINDOW_MINUTES`` from when the email can actually be in
    their inbox, however long ingest + (batched) scoring + assembly took. A
    pipeline overrun therefore shifts the send later (the finalize catch-up timer
    picks it up once the window elapses) instead of eating the reply time. This
    was once anchored to the run *start* so the single 08:45 finalize firing
    couldn't be outrun — but a multi-hour overrun (2026-07-02: a ~2¾ h preview)
    then zeroes the reply window AND still slips the send a day; the catch-up
    timer is what makes email-time anchoring safe.
    """
    from integuide.email import MailgunClient

    from ai_news.digest import duplicate_edition_error, refuse_if_day_is_live

    token = issue.review_token or _review_token()

    # The review window's anchor (≈ email-send time) — defined once up here
    # because review_sent_at is set below regardless of whether a preview email
    # actually goes out.
    anchor = _utcnow()
    subject = text = None
    if config.REVIEW_EMAIL:
        items = await _ordered_items(session, issue)
        # Today's scored-but-not-selected candidates → the reviewer-only
        # appendix. Both pools are cut at ``anchor`` — the instant stamped onto
        # review_sent_at below — because the revise pass anchors ITS pools at
        # review_sent_at to see a superset of what the preview showed (see
        # apply_feedback); a later now() here would make that hold only by the
        # microseconds between two clock reads.
        rejected = _uncarded(issue, await _candidate_items(session, as_of=anchor))
        # ...and the flagged Quick-Take pool, so that section is reviewable too
        # (an empty list still renders, explaining why the section is absent
        # today).
        quick = await _quick_take_candidate_items(session, as_of=anchor)
        # ...and the already-covered retirements, so a wrong "we already ran
        # this" call is visible the same morning instead of silently gone.
        retired = await _retired_items(session)
        if subscriber_count is None:
            # Snapshot at preview time — the banner figure is indicative; signups
            # during the review window aren't reflected (the actual send counts live).
            subscriber_count = await _active_subscriber_count(session)
        deadline = _review_deadline(anchor)
        # The later no-reply deadline (None when the floor isn't configured or
        # doesn't move anything) — the banner shows both times when they differ.
        no_reply_deadline = _review_deadline(anchor, has_reply=False)
        subject, text = render_preview(
            issue, items, deadline=deadline,
            subscriber_count=subscriber_count, token=token,
            rejected=rejected, quick=quick, retired=retired,
            no_reply_deadline=no_reply_deadline,
            covered=await _covered_take_keys(session, issue),
            seen=await _appearance_tags(session, issue, items),
            history=await _recent_ops_notes(session, issue),
        )

    # Open the review in the DB BEFORE the email (2026-11-07 audit, ISSUE-9):
    # ux_issues_live_run_date allows one live edition per day, and refusing
    # before the send means a duplicate never mails the reviewer a token the
    # DB doesn't hold. The check names the live row; a concurrent preview that
    # gets past it meets the index at the flush (the caller rolls back).
    await refuse_if_day_is_live(session, issue, "the review preview")
    issue.review_token = token
    issue.status = IssueStatus.IN_REVIEW
    # Anchor the review window at email-send time — see the docstring and
    # review_window_elapsed.
    issue.review_sent_at = anchor
    if text is not None:
        # Snapshot the preview exactly as the reviewer will read it — the reply
        # is written against THIS text, so the revise pass reads it back
        # (apply_feedback → ReviseInput.preview_email) instead of guessing what
        # a positional reference or quoted line pointed at. The reply token is
        # scrubbed: it's the review channel's credential and has no editorial
        # meaning.
        issue.preview_email = text.replace(token, "<review-token>")
    try:
        await session.flush()
    except IntegrityError:
        raise duplicate_edition_error(issue, "the review preview") from None

    if text is not None:
        client = client or MailgunClient()
        # send_checked never raises and reads MailgunClient's None-on-API-error
        # signal — a failed preview send must neither lose the issue (it is
        # already IN_REVIEW above) nor log a false "sent".
        if await send_checked(
            client, to=config.REVIEW_EMAIL, subject=subject, text=text,
            what=f"review preview for {issue.run_date}",
        ):
            logger.info("Review preview for %s sent to %s", issue.run_date, mask_email(config.REVIEW_EMAIL))
    else:
        logger.warning(
            "No REVIEW_EMAIL configured — issue %s marked IN_REVIEW with no preview "
            "sent; it will send after the review window.", issue.run_date,
        )
    return True


# --- Step 2: record an inbound reply ----------------------------------------


def _sender_is_reviewer(sender: str | None) -> bool:
    """Does the From address match the configured reviewer?

    From is spoofable, so this is never the *primary* credential — the
    unguessable ``review_token`` is. It gates the tokenless fallback (below)
    and flags anomalies on the token path.
    """
    from email.utils import parseaddr

    if not (sender and config.REVIEW_EMAIL):
        return False
    _, addr = parseaddr(sender)
    return addr.lower() == config.REVIEW_EMAIL.strip().lower()


async def _issue_for_reply(
    session: AsyncSession, token: str | None, sender: str | None = None,
    *, allow_fallback: bool = True,
) -> Issue | None:
    """Match an inbound reply to its issue.

    ``allow_fallback=False`` disables the tokenless "latest IN_REVIEW issue"
    rescue below — for the retro channel, whose whole identity IS the token in
    the subject: a reply bearing an unknown one is not a retro reply for
    whatever happens to be in review today, it is unmatched mail, and guessing
    would file the maintainer's feedback against the wrong edition.
    """
    if token:
        issue = (
            await session.execute(select(Issue).where(Issue.review_token == token))
        ).scalars().first()
        if issue is not None:
            if not _sender_is_reviewer(sender):
                # The token is the real gate (and From is spoofable anyway),
                # so accept — but a token-bearing reply from an unexpected
                # address is a strong anomaly worth surfacing.
                logger.warning(
                    "Review reply for issue %s carries a valid token but came "
                    "from unexpected sender %r — accepted on the token",
                    issue.run_date, mask_email(sender),
                )
            return issue
    # Tokenless fallback (a mail client mangled the subject): only for mail
    # From the configured reviewer. The reply is the deliberately-unfenced,
    # trusted instruction channel into the revise LLM — with a catch-all
    # inbound route (DEPLOY.md blesses one) and Reply-To on every digest, an
    # ungated fallback would let any subscriber reply during the review window
    # inject editorial instructions into today's digest. From alone is
    # spoofable, so the webhook additionally refuses a tokenless reply whose
    # Mailgun SPF verdict isn't a pass before this is ever reached.
    if not allow_fallback or not _sender_is_reviewer(sender):
        return None
    return (
        await session.execute(
            select(Issue)
            .where(Issue.status == IssueStatus.IN_REVIEW)
            .order_by(Issue.review_sent_at.desc())
        )
    ).scalars().first()


async def record_reply(
    session: AsyncSession, *, token: str | None, sender: str | None, body: str,
    kind: str = ReviewCommentKind.REVIEW, allow_fallback: bool = True,
    message_id: str | None = None,
) -> ReviewComment | None:
    """Store a maintainer reply against its in-review issue.

    ``allow_fallback=False`` refuses the tokenless "latest IN_REVIEW issue"
    rescue (see ``_issue_for_reply``): the webhook passes it when Mailgun's SPF
    verdict is a failure, because the rescue authenticates on From alone. It
    must key on "no token MATCHED", not "no token in the subject" — an
    unmatched ``ai-news#…`` token used to skip the SPF gate and then fall into
    the same From-only rescue (2026-11-07 state-machine audit, ISSUE-11).

    ``kind=RETRO`` is the post-send channel (a reply to the editor's note): the
    issue it names has already shipped, so the comment is stored for the weekly
    retro and stamped ``processed`` immediately — it must never read as a pending
    edit, and the late-reply notice below would be actively wrong on a channel
    that is post-send by construction. That path is token-only (the webhook
    identifies it BY the token in the subject), so the tokenless fallback's
    "latest IN_REVIEW issue" can never catch a retro reply and turn a note about
    yesterday into edits to tomorrow.

    Returns the stored comment, or None if no in-review issue could be matched
    — no valid token and the sender isn't the reviewer — (the caller stores
    those as a plain contact message instead, so nothing is lost).

    A token-bearing reply can also match an issue that already LEFT review —
    typically SENT, and with the reply-accelerated deadline the digest ships
    minutes after the LATEST reply (``finalize_issue`` anchors the grace on
    ``max(ReviewComment.created_at)``), so a follow-up email landing after the
    send is the expected shape of that. finalize never touches a
    non-IN_REVIEW issue, so such a comment will never be applied; it is
    still stored (it feeds the cross-day feedback distiller). Telling the
    reviewer is NOT done here: the webhook runs ``notify_if_reply_unapplied``
    after its commit, which also catches the reply that read IN_REVIEW here
    and committed after the issue went SENT (ISSUE-5).

    ``message_id`` is the inbound mail's Message-Id, stored as the redelivery
    key (unique among non-null values; the webhook skips a known one before
    calling this — ISSUE-10).

    A reply on EITHER channel whose body begins "Correction:" and whose issue
    is SENT is stored as ``kind=CORRECTION`` instead (``pipeline/
    corrections.py``): the one reply that changes a sent edition's archive
    copy. Same gates as any reply here; it only changes what the stored row is.
    """
    issue = await _issue_for_reply(
        session, token, sender,
        allow_fallback=allow_fallback and kind != ReviewCommentKind.RETRO,
    )
    if issue is None:
        return None
    from ai_news.pipeline import corrections

    if issue.status == IssueStatus.SENT and corrections.is_correction_request(body):
        # On either thread: the reply asks to correct an edition that is out.
        # Its own kind, left unprocessed for the next corrections pass; never
        # a late reply (no notice) and never a retro item.
        kind = ReviewCommentKind.CORRECTION
    comment = ReviewComment(
        issue_id=issue.id, sender=sender, body=(body or "")[:10000], kind=str(kind),
        message_id=message_id,
    )
    session.add(comment)
    if kind == ReviewCommentKind.CORRECTION:
        await session.flush()
        logger.info(
            "Recorded a CORRECTION request for the sent issue %s (from %s); the "
            "next corrections pass applies it", issue.run_date, mask_email(sender),
        )
        return comment
    if kind == ReviewCommentKind.RETRO:
        comment.processed = True
        await session.flush()
        logger.info(
            "Recorded RETRO reply on issue %s (from %s) — kept for the weekly "
            "retro, not applied to any edition", issue.run_date, mask_email(sender),
        )
        return comment
    if issue.status != IssueStatus.IN_REVIEW:
        await session.flush()
        logger.warning(
            "Review reply for issue %s arrived after it left review (status=%s) — "
            "stored for the feedback distiller, NOT applied",
            issue.run_date, issue.status,
        )
        return comment
    # A fresh reply is eligible for a fresh hold-alert if it too can't be applied
    # (clears the once-per-held-state guard set in finalize_issue).
    issue.revise_alert_sent_at = None
    await session.flush()
    logger.info("Recorded review reply for issue %s (from %s)", issue.run_date, mask_email(sender))
    return comment


async def notify_if_reply_unapplied(
    session: AsyncSession, comment_id, *, client=None,
) -> bool:
    """Tell the reviewer about a stored review reply that no finalize will apply.

    Call it AFTER the reply's insert has committed (the webhook runs it as a
    BackgroundTask). It reads the comment and its issue fresh: an unprocessed
    review reply on an issue that is no longer IN_REVIEW will never be
    applied, so the reviewer gets ``_notify_late_reply``. An issue still
    IN_REVIEW needs nothing: finalize either applies the reply or, if it
    missed the comments snapshot, notices it in its own post-send count. A
    retro reply (the ack's thread) is answered only when it mentions a
    correction without being one (``_notify_unconfirmed_correction``).

    The two checks overlap on purpose. A reply whose webhook read IN_REVIEW
    but committed after finalize's SENT commit AND its count was swallowed
    before this existed (2026-11-07 audit, ISSUE-5); now the later reader
    always sees the other's write. The cost: a reply that commits in the
    milliseconds between finalize's SENT commit and its count is notified by
    both. Returns whether a notice was attempted.
    """
    row = (
        await session.execute(
            select(ReviewComment.processed, ReviewComment.kind, ReviewComment.body, Issue)
            .join(Issue, Issue.id == ReviewComment.issue_id)
            .where(ReviewComment.id == comment_id)
        )
    ).first()
    if row is None:
        return False
    processed, kind, body, issue = row
    if kind == str(ReviewCommentKind.RETRO):
        # The retro thread answers nothing (its replies are feedback for the
        # weekly retro), except one that talks about a correction without
        # asking for one: it is told nothing changed and how to confirm.
        from ai_news.pipeline import corrections

        if issue.status == IssueStatus.SENT and corrections.mentions_correction(body):
            await _notify_unconfirmed_correction(
                issue, [(body or "").strip()], client=client, retro=True,
            )
            return True
        return False
    if processed or kind != str(ReviewCommentKind.REVIEW) or issue.status == IssueStatus.IN_REVIEW:
        return False
    logger.warning(
        "Review reply on issue %s will not be applied (status=%s); notifying the reviewer",
        issue.run_date, issue.status,
    )
    await _notify_late_reply(issue, client=client, replies=[body or ""])
    return True


def _reply_token_marker(issue: Issue) -> str:
    """The preview's ``[ai-news#…]`` marker, for the subject of a notice
    about that edition, so a reply to the notice routes as a reply to the
    preview does: to THIS edition, "Correction:" included. Without it a reply
    fell to the tokenless rescue (``_issue_for_reply``), which matches only an
    edition in review: until 2026-11-22 a "Correction:" sent the way the
    notice asked was refused, and one sent during the next morning's review
    would have been filed as an edit to that morning's edition."""
    return f" [ai-news#{issue.review_token}]" if issue.review_token else ""


def _correction_how_to() -> str:
    """The one thing that does change a sent edition (corrections.py), and
    when: the ticks' hours, and the panel button for any other hour. Said by
    every notice that answers a reply to a sent edition."""
    from ai_news.pipeline import corrections

    return (
        "To correct the archive copy (the edition's web page, the feed, the "
        "API and what AI assistants are given), reply to this email with "
        "\"Correction:\" as the first word, then what is wrong and what is "
        "right. It is applied on the next send tick that has no edition "
        f"waiting to go out (ticks run {_CATCHUP_TICKS_LOCAL}); at any other "
        "hour, or to skip that wait, "
        f"\"{corrections.PANEL_LABEL}\" at {config.APP_BASE_URL}/admin applies "
        "it straight away (needs the admin token). Readers see a dated "
        "correction note, nothing is re-sent, and you get an email saying "
        "what changed."
    )


async def _notify_unconfirmed_correction(
    issue: Issue, quoted: list[str], *, client=None, retro: bool = False,
) -> None:
    """Answer a reply to a SENT edition that mentions a correction without
    asking for one (``corrections.mentions_correction``): nothing changed,
    and how to confirm.

    The maintainer's direction (2026-11-22): a reply with the word in it
    "should be read and considered". It is read and answered, never applied,
    because the test case is his own: "Correction / Frick!" above his quoted
    earlier note, sent meaning a correction and not wanted three minutes
    later. Handing such a reply to the correction editor would have reworded
    or cut a sent edition, with a dated note readers see, on words he had
    not settled; the explicit "Correction:" prefix stays the only trigger.
    Replaces the plain late notice for a late reply, and is the retro
    thread's one answer. Best-effort, like ``_notify_late_reply``.
    """
    from integuide.email import MailgunClient

    if not config.REVIEW_EMAIL:
        return
    many = len(quoted) > 1
    subject = (
        f"[AI News review] Your {'replies (one mentions' if many else 'reply mentions'} "
        f"a correction{')' if many else ''} — NOT applied to the {issue.run_date} "
        f"digest{_reply_token_marker(issue)}"
    )
    # Every sentence a fact: a retro reply is post-send by construction; a
    # review reply here arrived after the send (the late notice it replaces).
    if retro:
        opening = (
            f"Your reply to the {issue.run_date} editor's note mentions a "
            "correction, but it does not start with \"Correction:\", so nothing "
            "has been changed"
        )
    else:
        opening = (
            f"Your {'replies' if many else 'reply'} arrived after the "
            f"{issue.run_date} digest had already been sent, so "
            f"{'they were' if many else 'it was'} NOT applied to that edition. "
            f"{'One mentions' if many else 'It mentions'} a correction, but "
            f"{'none starts' if many else 'it does not start'} with "
            "\"Correction:\", so nothing has been changed"
        )
    parts = [
        opening + ": not the edition's web page, the feed or the API, and "
        "nothing is re-sent. "
        + ("It still goes to the weekly editorial retro." if retro else
           "It is kept on record, where the weekly editorial retro reads it."),
        _correction_how_to(),
    ]
    if quoted:
        parts.append(
            f"The {'replies' if many else 'reply'} this is about, as received:\n\n"
            + "\n\n---\n\n".join(quoted)
        )
    client = client or MailgunClient()
    if await send_checked(
        client, to=config.REVIEW_EMAIL, subject=subject, text="\n\n".join(parts),
        what=f"unconfirmed-correction notice for {issue.run_date}",
    ):
        logger.info("Told reviewer (%s) that a reply mentioning a correction to %s "
                    "was not applied", mask_email(config.REVIEW_EMAIL), issue.run_date)


async def _notify_late_reply(
    issue: Issue, *, client=None, replies: list[str] | None = None,
    sent_from_panel: bool = False,
) -> None:
    """Tell the reviewer a reply of theirs shipped unapplied, and quote it.

    The reply-accelerated deadline makes this the sharp edge of "any reply
    commits the send": a follow-up email a few minutes behind the first can
    arrive at an already-SENT issue. ``sent_from_panel`` is the other way a
    reply goes unapplied: the ops panel's send_all broadcast the edition while
    the reply was still queued, so "arrived after" would be false there.

    Every sentence is a fact about the code: a late reply is not applied to
    anything (the notice used to point at an admin-panel fix that did not
    exist) and stays a ``ReviewComment``, which ``/admin/api/retro`` exports
    and the standing-memo distiller reads; what DOES change a sent edition is
    a reply beginning "Correction:" (``pipeline/corrections.py``), applied on
    a finalize tick or by the panel button the notice names. Best-effort, mirroring
    ``_alert_revise_failure`` — a failed notification is logged, never raised
    (it must not fail the inbound webhook).
    """
    from integuide.email import MailgunClient

    if not config.REVIEW_EMAIL:
        return
    from ai_news.pipeline import corrections

    quoted = [r.strip() for r in replies or [] if r and r.strip()]
    many = len(quoted) > 1
    if issue.status == IssueStatus.EXPIRED:
        await _notify_reply_to_expired(issue, quoted, client=client)
        return
    if (not sent_from_panel and issue.status == IssueStatus.SENT
            and any(corrections.mentions_correction(r) for r in quoted)):
        await _notify_unconfirmed_correction(issue, quoted, client=client)
        return
    if sent_from_panel:
        subject = (
            f"[AI News review] {issue.run_date} digest sent from the ops panel — "
            f"your queued {'replies were' if many else 'reply was'} NOT applied"
            f"{_reply_token_marker(issue)}"
        )
        opening = (
            f"The {issue.run_date} digest was sent from the ops panel "
            f"(\"{_PANEL_SEND_ALL_LABEL}\") without applying your queued "
            f"{'replies' if many else 'reply'}: that send ships the edition "
            "as it stood."
        )
    else:
        status = "already been sent" if issue.status == IssueStatus.SENT else (
            f"left review (status: {issue.status})"
        )
        subject = (
            f"[AI News review] Reply arrived after the {issue.run_date} digest "
            f"was finalized — NOT applied{_reply_token_marker(issue)}"
        )
        opening = (
            f"Your reply arrived after the {issue.run_date} digest had {status}, "
            "so it was NOT applied to that edition."
        )
    parts = [
        opening,
        "What subscribers received cannot be changed, and this reply is not "
        "applied to the archive copy either. It is kept on record, where the "
        "weekly editorial retro reads it and it informs the standing "
        "editorial memo for future editions.",
        _correction_how_to(),
    ]
    if quoted:
        parts.append(
            f"The {'replies' if many else 'reply'} this is about, as received:\n\n"
            + "\n\n---\n\n".join(quoted)
        )
    if not sent_from_panel:
        parts.append(
            "Tip: a reply commits the send a few minutes later — send all your "
            "edits in one email (or wait to reply until you're done)."
        )
    body = "\n\n".join(parts)
    client = client or MailgunClient()
    if await send_checked(
        client, to=config.REVIEW_EMAIL, subject=subject, text=body,
        what=f"late-reply notice for {issue.run_date}",
    ):
        logger.info("Notified reviewer (%s) that their reply to %s was not applied",
                    mask_email(config.REVIEW_EMAIL), issue.run_date)


async def _notify_reply_to_expired(issue: Issue, quoted: list[str], *, client=None) -> None:
    """The late-reply notice for an edition that EXPIRED (a hold nobody
    answered, ended when a newer edition went out: ``expire_superseded_hold``).

    Its own wording because nothing in the sent-edition notice is true of it:
    no subscriber received it, it has no archive copy, and a "Correction:"
    reply cannot reach it (``record_reply`` makes one only on a SENT issue).
    What is true: its stories were returned to the pool, a link in a reply to
    a live preview reaches that morning's editor with the reviewer's request
    (``_reply_urls``), and the reply stays a ``ReviewComment`` that
    ``/admin/api/retro`` exports. Best-effort, as ``_notify_late_reply`` is.
    """
    from integuide.email import MailgunClient

    many = len(quoted) > 1
    subject = (
        f"[AI News review] Reply arrived after the {issue.run_date} digest "
        f"expired — NOT applied{_reply_token_marker(issue)}"
    )
    parts = [
        f"Your reply arrived after the {issue.run_date} digest had expired, so "
        "it was NOT applied. That edition was held, nothing released it, and "
        "a newer edition went out first: it was never sent and no longer "
        "can be.",
        "Its stories went back to the candidate pool when it expired. To get "
        "one into an upcoming edition, reply to that morning's preview with "
        "the story's link (a reply to this email stays with the expired "
        "edition). This reply is kept on record, where the weekly editorial "
        "retro reads it.",
    ]
    if quoted:
        parts.append(
            f"The {'replies' if many else 'reply'} this is about, as received:\n\n"
            + "\n\n---\n\n".join(quoted)
        )
    client = client or MailgunClient()
    if await send_checked(
        client, to=config.REVIEW_EMAIL, subject=subject, text="\n\n".join(parts),
        what=f"late-reply notice for the expired {issue.run_date} edition",
    ):
        logger.info("Notified reviewer (%s) that their reply to the expired %s "
                    "edition was not applied", mask_email(config.REVIEW_EMAIL), issue.run_date)


# --- Step 3: apply feedback + finalize --------------------------------------


async def _candidate_items(
    session: AsyncSession, *, as_of: datetime | None = None
) -> list[Item]:
    """Scored items not in any issue and still fresh — re-includable on review.

    The news pool as assembly builds it (score >= threshold, flagged or not):
    the REJECTED STORIES appendix and the revise candidates list.

    ``as_of`` anchors the freshness window at a fixed instant instead of now():
    send_preview passes the instant it stamps onto ``review_sent_at`` and
    apply_feedback passes that stored stamp back, so the revise pass sees
    every item the preview showed the reviewer, even when the finalize tick
    runs hours later (see apply_feedback for the 2026-08-11 incident).
    """
    window_start = (as_of or _utcnow()) - timedelta(days=config.CANDIDATE_WINDOW_DAYS)
    rows = (
        await session.execute(
            select(Item)
            .where(
                Item.status == ItemStatus.SCORED,
                Item.issue_id.is_(None),
                Item.relevance_score >= config.RELEVANCE_THRESHOLD,
                # No quick_take filter — assembly's routing-hint rule
                # (2026-08-05), mirrored: a flagged item that clears the news
                # threshold is a news candidate TOO (it also rides the
                # quick-take pool), while a sub-threshold flagged item stays
                # section-only via the score filter above. So everything the
                # REJECTED STORIES appendix shows is promotable to a story by
                # replying — the same pool the assembly editor chose from.
                Item.fetched_at >= window_start,
            )
            .options(selectinload(Item.source))
            .order_by(Item.relevance_score.desc())
        )
    ).scalars().all()
    return await _minus_sent_snapshots(session, rows)


async def _minus_sent_snapshots(session: AsyncSession, items: list[Item]) -> list[Item]:
    """The standing rule behind both review pools (2026-09-17): a post a
    recent SENT edition ran as a card or an ICYMI entry is not a candidate —
    mirrors assembly's eligible pool (`assemble.exclude_sent_snapshots`)."""
    return exclude_sent_snapshots(
        items, *await sent_snapshot_keys(session, config.QUICK_TAKES_DEDUP_LOOKBACK)
    )


def _uncarded(issue: Issue, items: list[Item]) -> list[Item]:
    """``items`` minus the posts assembly already CARDED on this edition.

    A card pick stays SCORED/unattached (``_attach_quick_takes`` snapshots it,
    never sets ``issue_id``), so once the news pool stopped filtering the
    quick_take flag (2026-09-02) a carded post would list under REJECTED
    STORIES ("not in the email above") while it IS in the email as a card,
    and ride the revise candidates as a not-selected story. It is still
    promotable: it sits in the QUICK TAKE CANDIDATES appendix marked CHOSEN,
    and the revise parser admits quick-take-pool ids as news items."""
    # Same for a pool item the editor ran as an In Case You Missed It entry
    # (a tipped older paper): it IS in the email, just not as a story. The
    # pool filter's own rule, asked of today's cards and entries; a release
    # line's row stays listed (and tagged) on purpose.
    return exclude_sent_snapshots(items, *snapshot_keys(issue, (CARD, ICYMI)))


async def _retired_items(session: AsyncSession) -> list[Item]:
    """Today's assembly-retired already-covered items — the preview's audit block.

    The discriminator is DROPPED **at/above the relevance threshold**: the
    scorer only DROPs sub-threshold items (and the stale-NEW age-out stamps
    score 0), while assembly's already-covered retirement flips SCORED
    (>= threshold) items to DROPPED leaving the score intact — so no
    dedicated column is needed. Window-bounded like every reviewer pool.
    """
    window_start = _utcnow() - timedelta(days=config.CANDIDATE_WINDOW_DAYS)
    return (
        await session.execute(
            select(Item)
            .where(
                Item.status == ItemStatus.DROPPED,
                Item.issue_id.is_(None),
                Item.relevance_score >= config.RELEVANCE_THRESHOLD,
                Item.fetched_at >= window_start,
            )
            .options(selectinload(Item.source))
            .order_by(Item.relevance_score.desc())
        )
    ).scalars().all()


async def _quick_take_candidate_items(
    session: AsyncSession, *, as_of: datetime | None = None
) -> list[Item]:
    """Today's flagged Quick-Take pool — still fresh, not in any issue.

    Picked items stay SCORED and unattached (assembly snapshots them rather
    than linking), so current picks appear here too — the preview section
    marks them CHOSEN by URL, and the revise pass may swap the list.
    ``as_of`` anchors the window like :func:`_candidate_items`.
    """
    window_start = (as_of or _utcnow()) - timedelta(days=config.CANDIDATE_WINDOW_DAYS)
    rows = (
        await session.execute(
            select(Item)
            .where(
                Item.status == ItemStatus.SCORED,
                Item.issue_id.is_(None),
                Item.quick_take.is_(True),
                Item.fetched_at >= window_start,
            )
            .options(selectinload(Item.source))
            .order_by(Item.relevance_score.desc())
        )
    ).scalars().all()
    return await _minus_sent_snapshots(session, rows)


async def _get_or_create_item(
    session: AsyncSession, ri: RevisedItem, provider: LLMProvider
) -> Item | None:
    """Resolve a newly-suggested (item_id-less) revised item to an Item row.

    Delegates to the shared :func:`get_or_create_item` (also used by the
    assembly editor's web-check additions) — which enforces the never-an-
    unsourced-item invariant in code, not only in the provider's JSON parsing.
    """
    return await get_or_create_item(
        session, url=ri.url, title=ri.title, summary=ri.summary,
        source_name=ri.source_name, provider=provider,
    )


# Score floor for an X post the reviewer linked in a reply — enough to rank it
# sensibly among the day's pools, deliberately below the tips floor (a reply
# link is context, not necessarily an "include this" instruction — the editor
# decides; the quick_take flag alone keeps it a candidate regardless of score).
_REPLY_LINK_SCORE = 50

# Bound on the concurrent destination-page reads for a reply's article links —
# the itemops repair path's value, for the same reason (a burst of third-party
# fetches on the morning critical path).
_REPLY_FETCH_CONCURRENCY = 5


async def _store_reply_post(
    session: AsyncSession, url: str, ctx: "x_source.StatusContext",
    provider: LLMProvider,
) -> Item | None:
    """The Item for one looked-up X post (created, or the row we hold),
    carrying the author's verbatim words — None when it already belongs to
    an issue (never-steal) or the URL is unusable."""
    item = await get_or_create_item(
        session, url=url, title=ctx.headline or url,
        summary=ctx.own_text(), source_name="X", provider=provider,
        score=False,
    )
    if item is None:
        return None
    if item.issue_id is not None:
        # Already placed in an issue (this one or a past edition) — the
        # never-steal rule applies; the editor sees it in the current
        # items / recent list already.
        logger.info("Reply X link already belongs to an issue — leaving it: %s", url)
        return None
    note_x_author(item, ctx)
    note_x_media(item, ctx)
    # The post publishes an X Article and the row is titled with the
    # Article's title (a row we already held keeps whatever title it had):
    # that is a real headline, and the stored text below opens with it, so
    # say so for ``assemble.needs_headline``.
    if ctx.article_title and item.title == ctx.headline:
        stamp_item(item, X_ARTICLE_TITLE_KEY)
    # Overwrite, don't just fill: an already-ingested row (scout/roundup/
    # tip) carries a model-written *description* of the post, and a
    # Quick-Take card would quote whatever sits here verbatim. We hold the
    # author's actual words right now — store them and stamp the row
    # quotable (the misquote guard in _attach_quick_takes keys on it).
    if ctx.own_text():
        item.summary = ctx.own_text()
        mark_verbatim_quote(item)
    return item


async def _materialize_reply_status_links(
    session: AsyncSession, targets: list[str], provider: LLMProvider,
    *, linked: dict[str, str] | None = None, quoted: dict[str, str] | None = None,
) -> list[Item]:
    """Turn x.com/twitter.com status links in the reviewer's reply into Items.

    The revise editor's ``web_fetch`` cannot read X (login-walled JS app), so a
    reply like "quote this: x.com/…/status/123" used to dead-end: the editor
    couldn't retrieve the post, and — the post not being in any candidate pool —
    couldn't add it as a quick-take card either without inventing an id (the
    2026-07-16 editor's note). Mirrors the tips pre-resolution
    (``provider.extract_tips``): unwrap shortener links, fetch the posts through
    the official X API, and materialise each as a ``quick_take``-flagged SCORED
    candidate whose summary is the post's own verbatim text — so it rides the
    pools the revise call sees, with a real item id the editor can pick.

    ``targets`` is the reply's links already shortener-resolved by the caller
    (:func:`_resolve_reply_targets` — resolved ONCE per reply and shared with the
    article twin; resolving per-materialiser walked every chain twice, serially,
    on the morning critical path).

    ``linked``, when given, is filled with ``{outbound url: post url}`` for
    every link the fetched posts carry (``StatusContext.links`` — the paper or
    write-up a shared research thread points at, t.co expanded), so the caller
    can make those id-addressable too: the maintainer's standing ask (retro
    2026-09-25) is that a shared post's linked paper or long write-up is
    considered as a story in its own right, and the editor could not even see
    it behind the t.co wrapper.

    ``quoted``, when given, is filled with ``{quoted post url: post url}`` for
    the post each linked post QUOTES (``StatusContext.quoted``, from the
    lookup's expansion), and that post is materialised here too, returned in
    the same list: the editor met "X pages can't be fetched" behind a linked
    post on 09-29 and 10-02 (retro 2026-10-02), and the quoted post is the
    likeliest substance a quote-post points at. A post the reply linked
    itself is never also listed as quoted.

    Best-effort end to end: no X token / API failure / no status links → ``[]``
    and revise proceeds exactly as before. Returns the materialised Items,
    NOT yet scored or activated — the caller does both once across both
    materialisers (:func:`_activate_reply_items`), because ``score_items`` is a
    Message-Batches round-trip in prod and two of them would stack minutes.
    """
    if not targets:
        return []
    # Self-guarded: no token / no status links / API failure → {}.
    # The self-thread is fetched ONLY for its links (``ctx.links``): authors
    # often put the paper in the first self-reply ("Paper: …") since X
    # down-ranks outbound links in the root (#707 review). The summary stored
    # below stays the ROOT post alone — it is what a Quick-Take card quotes
    # verbatim, and a card quotes ONE post; root + self-thread joined would
    # ship a "quote" no single post contains.
    contexts = await x_source.fetch_statuses(
        targets, max_tweets=config.TIPS_MAX_LINKS, include_threads=True
    )
    # A miss here is why an editor "couldn't find" a post the reviewer linked
    # (the 2026-08-05 X-credit outage) — record it so the revise prompt and
    # the next preview's OPERATIONAL NOTES explain it instead of the editor
    # guessing. Counts only, no URLs (the ledger renders unfenced). Count ONLY
    # what was actually asked of the API: ``targets`` holds every URL in the
    # reply (fetch_statuses silently skips non-status ones), so the miss set
    # is the actual X status links — deduped by tweet id and capped exactly
    # like the fetch — or an ordinary article link (or a quoted preview's
    # links) would report a healthy morning as an X outage.
    status_targets: list[str] = []
    seen_ids: set[str] = set()
    for t in targets:
        parsed = x_source.parse_status_url(t)
        if parsed is None or parsed[1] in seen_ids:
            continue
        seen_ids.add(parsed[1])
        status_targets.append(t)
    status_targets = status_targets[: config.TIPS_MAX_LINKS]
    fetched = sum(1 for t in status_targets if contexts.get(t) is not None)
    if fetched < len(status_targets):
        note_anomaly(
            "x-api",
            f"only {fetched} of {len(status_targets)} X status link(s) in the "
            "review reply could be fetched"
            + ("" if config.X_API_BEARER_TOKEN else " (no X API token configured)")
            + " — the editor cannot see the missing posts' text",
        )
    if not contexts:
        return []

    requested = {
        parsed[1] for t in contexts if (parsed := x_source.parse_status_url(t))
    }
    out: list[Item] = []
    for target in targets:
        ctx = contexts.get(target)
        if ctx is None:
            continue
        if linked is not None:
            for url in ctx.links:
                linked.setdefault(url, target)
        # Quote the root only.
        item = await _store_reply_post(
            session, target, dataclasses.replace(ctx, thread_texts=[]), provider
        )
        if item is None:
            continue
        out.append(item)
        q = ctx.quoted
        parsed = x_source.parse_status_url(q.url) if q is not None else None
        if quoted is None or parsed is None or parsed[1] in requested:
            continue
        requested.add(parsed[1])
        q_item = await _store_reply_post(session, q.url, q, provider)
        if q_item is not None:
            quoted[q_item.url] = target
            out.append(q_item)
    if out:
        logger.info(
            "Pre-fetched %d X post(s) linked in the reviewer's reply", len(out)
        )
    return out


def _reply_urls(feedback: str) -> list[str]:
    """Every http(s) URL in the reviewer's reply, in order, deduped."""
    urls: list[str] = []
    seen: set[str] = set()
    for url in _TIP_URL_RE.findall(feedback or ""):
        # Trackers off here, not just at get_or_create_item: the "do we hold
        # this already?" lookup below compares against STORED urls, which
        # ingest stripped the same way (2026-09-06: a Reuters link pasted
        # from X carried ?taid=…&utm_campaign=trueAnthem…).
        url = sources_base.strip_tracking_params(url.rstrip(".,;:!?"))
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _is_own_url(url: str) -> bool:
    """Ours? (an unsubscribe/archive link quoted back from the digest itself)."""
    from urllib.parse import urlparse

    try:
        host = (urlparse(url).hostname or "").lower()
        own = (urlparse(config.APP_BASE_URL).hostname or "").lower()
    except ValueError:
        return False
    return bool(own) and (host == own or host == f"www.{own}")


async def _materialize_reply_article_links(
    session: AsyncSession, targets: list[str], provider: LLMProvider,
) -> tuple[list[Item], list[Item]]:
    """Make every ordinary article link in the reply id-addressable.

    The non-X twin of :func:`_materialize_reply_status_links`, and it exists for
    the same reason one edition later. On 2026-09-03 the reply asked for a named
    essay by URL; the X link in that same reply shipped (pre-fetched here, so the
    editor held a real ``item_id``) while the essay was dropped by the revise
    parser as an "unknown item id" — the editor, holding no id, minted one rather
    than using the id-less ``{"item_id": null, "url": ...}`` addition shape. The
    note went out saying it had been added. Giving EVERY link in the reply a real
    id closes the gap at its source.

    Returns ``(created, existing)``:

    - **created** — URLs we had no row for. Page read for a real title, row
      inserted, and activated by the caller (scored, floored, windowed).
    - **existing** — URLs we already had, unattached to any issue. Announced to
      the editor with their real id and otherwise **left completely alone**.

    That split is the whole design. Announcing is cheap and reversible; mutating
    is not. Re-flooring an existing row would let a digest quoted back in a reply
    resurrect yesterday's REJECTED candidates into today's pool — but *skipping*
    such a row outright (as this did briefly) re-opens the original bug for the
    likeliest case of all: the scorer binned the story below
    ``RELEVANCE_THRESHOLD``, so it is ``DROPPED``, so it is in none of the revise
    pools, so the editor has no id for exactly the URL the maintainer took the
    trouble to type. "Our scorer binned it" is a main reason to link something in
    a reply at all. So: announce it, never touch it.

    Rows already homed in an issue are skipped entirely (never-steal). So is our
    own domain, and x.com (the API twin owns those). Both lists are capped
    independently at ``TIPS_MAX_LINKS`` so a quoted digest's URLs cannot starve
    the one link the reviewer actually typed. An unreadable page still yields a
    row titled by its URL — a candidate with a real id beats none — and the
    id-less add-by-URL path is untouched, so every degradation here is soft.
    """
    targets = [
        u for u in targets
        if x_source.parse_status_url(u) is None and not _is_own_url(u)
    ]
    if not targets:
        return [], []
    # Split before capping: a quoted digest carries ~10 of our own URLs, and if
    # they filled the cap the maintainer's own link would be starved — this
    # bug's own failure mode, re-entering by the back door.
    rows = {
        it.url: it for it in (
            await session.execute(select(Item).where(Item.url.in_(targets)))
        ).scalars().all()
    }
    unknown = [u for u in targets if u not in rows][: config.TIPS_MAX_LINKS]
    existing = [
        rows[u] for u in targets
        if u in rows and rows[u].issue_id is None
    ][: config.TIPS_MAX_LINKS]
    for u in targets:
        if u in rows and rows[u].issue_id is not None:
            logger.info(
                "Reply article link already belongs to an issue — leaving it: %s", u
            )

    # Fetched CONCURRENTLY, bounded (the itemops repair-path precedent, whose
    # concurrency limit this borrows): this sits on the morning critical path
    # inside finalize, and TIPS_MAX_LINKS sequential reads at the 20s page
    # timeout would be minutes of wall clock before the revise call even starts.
    # fetch_page_metadata never raises.
    sem = asyncio.Semaphore(_REPLY_FETCH_CONCURRENCY)

    async def _meta(url: str) -> tuple[str, str]:
        async with sem:
            return await fetch_page_metadata(url)

    fetched = dict(zip(unknown, await asyncio.gather(*(_meta(u) for u in unknown))))

    created: list[Item] = []
    for url in unknown:
        title, description = fetched.get(url, ("", ""))
        item = await get_or_create_item(
            session, url=url, title=title or url, summary=description,
            source_name=_url_source_label(url), provider=provider, score=False,
        )
        if item is None:
            continue  # not a real http(s) URL / over the column bound
        if item.issue_id is not None:
            # Only reachable via get_or_create_item's uq_items_url race reuse
            # (the select above said we had no row) — never steal it.
            continue
        if description and item.summary == description:
            # The page's own description is the same provenance
            # ensure_verbatim_quotes stamps for an HN link post: the
            # publication's text, not model prose. Without the stamp a
            # sourceless row is unquotable, so "quote this essay as a quick
            # take: <url>" reached the editor, got placed, and was then
            # dropped as a card. The summary equality guards the race reuse
            # above handing back a row whose summary is somebody else's.
            mark_verbatim_quote(item, PAGE_VERBATIM_KEY)
        created.append(item)
    if created or existing:
        logger.info(
            "Reply article links: %d new row(s), %d existing row(s) made "
            "id-addressable", len(created), len(existing),
        )
    return created, existing


def _settle_unfloored(item: Item, *, quick_take: bool) -> None:
    """Status for a reply-path row the maintainer never typed (a post's
    linked piece, or the post it quotes): the scorer's verdict stands —
    SCORED at ``RELEVANCE_THRESHOLD``, else DROPPED — and a post rides the
    Quick-Take pool. A failed scoring call sets it NEW so the ordinary
    scoring pass retries it: ``get_or_create_item`` creates rows SCORED, so
    left alone it would sit unscored in no pool for good (#744 review — the
    linked-piece path claimed this retry and never had it)."""
    if item.relevance_score is None:
        item.status = ItemStatus.NEW
        return
    if quick_take:
        item.quick_take = True
    item.status = (
        ItemStatus.SCORED
        if item.relevance_score >= config.RELEVANCE_THRESHOLD
        else ItemStatus.DROPPED
    )


def _activate_reply_items(items: list[Item], *, quick_take: bool) -> None:
    """Put freshly-created reply-link rows into today's pools.

    Runs AFTER the shared scoring call — ``_score_unscored`` only touches rows
    with no score, so flooring first would make it skip them. Only ever applied
    to rows this run created: an already-existing row is announced to the editor
    untouched (see :func:`_materialize_reply_article_links`).
    """
    for item in items:
        # An X post rides the Quick-Take pool (the natural home for a linked
        # post the reviewer may want quoted); an article does not — it is a
        # story by default, the prompt's own routing rule.
        if quick_take:
            item.quick_take = True
        item.fetched_at = _utcnow()
        item.relevance_score = max(item.relevance_score or 0, _REPLY_LINK_SCORE)
        if not item.relevance_reason:
            item.relevance_reason = "Linked by the maintainer in a review reply."
        if item.status in (ItemStatus.NEW, ItemStatus.DROPPED):
            item.status = ItemStatus.SCORED


async def _current_card_items(session: AsyncSession, cards) -> dict[str, Item]:
    """The Items behind an issue's quick-take cards, keyed by card URL.

    The card snapshot is display-only (``{title, url, quote, …}`` — no id), so
    the revise editor could re-list a kept card only when its post happened to
    sit in another pool. 2026-09-04: a one-card drop had to re-anchor a kept
    card to a different post because "its id isn't in today's pools". Attach
    copied ``item.url`` verbatim onto the card, so the URL is the join key.
    """
    urls = [qt.get("url") for qt in (cards or [])
            if isinstance(qt, dict) and qt.get("url")]
    if not urls:
        return {}
    rows = (await session.execute(select(Item).where(Item.url.in_(urls)))).scalars().all()
    return {it.url: it for it in rows}


async def _resolve_reply_targets(feedback: str) -> list[str]:
    """The reply's links, shortener-resolved — ONCE for both materialisers.

    ``resolve_short_urls`` walks each chain sequentially at a 10s timeout, and
    both materialisers were handed every URL in the reply, so resolving inside
    each one paid that walk twice, serially, before revise could start.
    """
    urls = _reply_urls(feedback)
    if not urls:
        return []
    resolved: dict[str, str] = {}
    try:
        # A reply forwarded from a tweet often carries the t.co wrapper — the
        # X API needs the real status URL underneath (same step as tips).
        resolved = await sources_base.resolve_short_urls(urls)
    except Exception:
        logger.warning(
            "reply shortlink resolution failed; continuing without it",
            exc_info=True,
        )
    # Strip AFTER resolution too: a t.co wrapper unwraps to the tagged
    # destination (the 2026-09-06 Reuters link's actual arrival shape), and an
    # unstripped target would miss the stored clean copy in the "do we hold
    # this?" lookup — re-fetching it and re-flooring a row that the contract
    # says is announced untouched.
    return list(dict.fromkeys(
        sources_base.strip_tracking_params(resolved.get(u, u)) for u in urls
    ))


def _url_source_label(url: str) -> str:
    """A publication label from the URL's host ("www." dropped) — the row's
    ``source_label`` so ``digest._fmt_source`` credits the site rather than
    falling back to "web". The editor overwrites it with the real publication
    name when it writes the item up."""
    from urllib.parse import urlparse

    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _notes_fingerprint(notes) -> dict[tuple, int]:
    """``{(stage, message): count}`` for an ops_notes list — the diff basis."""
    out: dict[tuple, int] = {}
    for n in notes or []:
        if isinstance(n, dict) and "stage" in n and "message" in n:
            out[(n["stage"], n["message"])] = n.get("count", 1)
    return out


def _new_ops_notes(before: dict[tuple, int], after) -> list[str]:
    """The anomalies THIS revise pass added, rendered one per line.

    ``apply_feedback`` merges its drains into ``Issue.ops_notes``, and
    ``merge_notes`` sums counts by ``(stage, message)`` — so an entry that is new,
    or whose count grew, was raised by this pass. Diffing is what keeps a RETRIED
    finalize from re-reporting the previous attempt's entries; a retry that hits
    the same failure again still reports it, because its count grows. (That is
    the intent: it happened again, this pass.)
    """
    lines: list[tuple[int, str]] = []
    for (stage, message), count in _notes_fingerprint(after).items():
        added = count - before.get((stage, message), 0)
        if added > 0:
            # "revise" is the stage that loses a story the reviewer asked for —
            # the one class where the editor's note and reality can flatly
            # disagree. It leads, so a dropped request is never buried under a
            # routine failover or an unfetchable tweet in a long list.
            lines.append((
                0 if stage == "revise" else 1,
                f"{stage}: {message}" + (f" (x{added})" if added > 1 else ""),
            ))
    return [text for _, text in sorted(lines, key=lambda p: p[0])]


def _is_title_echo(supplied: str, stored: str | None) -> bool:
    """True when a revise ``title`` merely echoes the stored headline.

    The revise prompt shows a stored headline through
    ``prompts._title_field`` — a hard cut at ``REVISE_TITLE_FENCE_LIMIT``
    with no marker — so an echo of a longer headline comes back truncated;
    treating that as a retitle would apply the truncation (the #629 review).
    """
    new = supplied.strip()
    old = (stored or "").strip()
    if new == old:
        return True
    return len(old) > REVISE_TITLE_FENCE_LIMIT and new == old[:REVISE_TITLE_FENCE_LIMIT].strip()


async def _release_same_day_husks(session: AsyncSession, issue: Issue) -> None:
    """Free the candidates a same-day test run has been holding since the
    preview, before the revise builds its pools (2026-11-07 audit, ISSUE-3).

    A panel or CLI run during the review window (a dry run, a "send a test to
    me") assembles from the same leftovers and parks them, INCLUDED, in an
    ASSEMBLED husk that only the next morning's assembly reclaims — so a
    reviewer asking for one of the REJECTED STORIES their preview listed got
    "not in the pool". Any DRAFT/ASSEMBLED issue for the live edition's day is
    such a husk: the preview's own assembly reclaimed every earlier one, and
    the live edition is the IN_REVIEW row. Under the pipeline lock, which also
    keeps an assembly from placing the same rows while this revise does
    (held to the post-revise commit); a run in progress keeps its issue (it
    is still writing to it) and the reviewer is told why.
    """
    from ai_news.pipeline.assemble import reclaim_stale_issues
    from ai_news.pipeline.run import try_lock_pipeline

    locked = await try_lock_pipeline(session)
    husks = (
        await session.execute(
            select(Issue).where(
                Issue.run_date == issue.run_date,
                Issue.status.in_([IssueStatus.DRAFT, IssueStatus.ASSEMBLED]),
                Issue.id != issue.id,
            )
        )
    ).scalars().all()
    if not husks:
        return
    if locked:
        await reclaim_stale_issues(session, list(husks))
        return
    logger.warning(
        "Revise of %s: a pipeline run is in progress, so %d same-day test "
        "issue(s) keep the candidates they hold", issue.run_date, len(husks),
    )
    note_anomaly(
        # Not "revise": the ack reads a revise note as a dropped story.
        "pipeline",
        "a pipeline run was in progress during this revise, so the candidates "
        "a same-day test issue holds weren't available to it",
    )


# A failed revise is run once more only when the first attempt failed inside
# this long. Above the longest real revise on record (17 minutes) and below
# the provider's per-call timeout (30), so a failure that took a timeout to
# arrive is never waited for twice, and a pass stays inside the finalize
# units' TimeoutStartSec: at most this, plus what one attempt could always
# take (tests/test_review_maintainer_loop.py pins both bounds).
_REVISE_RETRY_WITHIN_S = 20 * 60


async def _revise_with_one_retry(
    session: AsyncSession, issue: Issue, provider: LLMProvider,
    comments: list[ReviewComment], data: ReviseInput, *, toolkit,
    picture_items: list[Item] | None = None,
) -> ReviseResult:
    """The editor's revise call, run once more if it fails (2026-11-11).

    A failed revise used to hold the edition at once: an alert on the
    maintainer's phone and no send until a later tick or a new reply, when
    most failures are one bad answer (unparseable, empty, cut off) that the
    same call gets right the second time. The provider's own failover covers
    a model that is down; this covers the answer.

    Both attempts get the same ``data`` and the same toolkit, so the second
    starts exactly where the first did (each gets its own picture tool over
    ``picture_items``, since its limit counts one call's looks): a failed revise changes nothing (the
    provider returns the issue as it stood), and everything ``apply_feedback``
    did before the call (the husk reclaim, the reply's links) is done once
    and shared.

    Not retried, because a second attempt can't help or would cost the
    morning: a failure the provider marks not ``retryable`` (an account
    rejection, a request the API refused); a first attempt that ran past
    ``_REVISE_RETRY_WITHIN_S``; a newer reply recorded while it ran (the
    caller leaves the latch armed, so the next tick revises with every reply,
    where a retry now would ship without the new one).

    Files the pass's one note about it, in our own words (the exception's
    class, never its text). A hold is a ``revise`` note. A retry that worked
    is ``revise-retry``: the post-send ack shows every new note, and it reads
    a ``revise:`` line as a dropped story (``_send_revise_note``).
    """
    async def _attempt() -> ReviseResult:
        pictures = picture_toolkit(picture_items or [])
        kit = toolkit
        if pictures is not None:
            kit = (dataclasses.replace(toolkit, pictures=pictures) if toolkit is not None
                   else ClientToolkit(pictures=pictures))
        out = await provider.revise(data, toolkit=kit)
        log_picture_views(pictures, f"Revise of issue {issue.run_date}")
        if pictures is not None:
            out.pictures_seen = pictures.views.seen_posts()
        return out

    started = time.monotonic()
    result = await _attempt()
    if not result.failed:
        return result
    first = result.failure or "unknown error"
    took = time.monotonic() - started
    held = "so the reply was not applied and the edition was held"
    skip = (
        "a second attempt would fail the same way" if not result.retryable
        else f"the first attempt took {_minutes(round(took / 60))}"
        if took >= _REVISE_RETRY_WITHIN_S
        else "a newer reply arrived, so the next send tick revises with every reply"
        if await _replied_since(session, issue, comments)
        else None
    )
    if skip:
        logger.warning("Revise failed for issue %s (%s); not retried: %s",
                       issue.run_date, first, skip)
        note_anomaly(
            "revise", f"the editor pass failed ({first}) and was not retried ({skip}), {held}")
        return result
    logger.warning("Revise failed for issue %s (%s); retrying once before any hold",
                   issue.run_date, first)
    retry = await _attempt()
    retry.attempts = 2
    if not retry.failed:
        note_anomaly(
            "revise-retry",
            f"the editor pass failed on its first attempt ({first}) and was "
            "retried once; the retry succeeded",
        )
        return retry
    note_anomaly(
        "revise",
        f"the editor pass failed twice in one finalize pass ({first}, then "
        f"{retry.failure or 'unknown error'}), {held}",
    )
    # The held alert prints the note as its technical reason: both attempts'.
    retry.note = f"{retry.note} First attempt: {result.note}".strip()
    return retry


async def apply_feedback(
    session: AsyncSession,
    issue: Issue,
    provider: LLMProvider,
    comments: list[ReviewComment],
) -> ReviseResult:
    """Apply the reviewer's comments to ``issue`` via the LLM revise pass."""
    # First, before the reply links are looked up ("already in an issue")
    # and before any pool: a same-day test run's husk holds candidates.
    await _release_same_day_husks(session, issue)
    feedback = "\n\n---\n\n".join(c.body for c in comments if c.body)
    # Before the pools are queried: any X status links in the reply become
    # quick_take-flagged candidates carrying the post's actual text (the
    # editor's web_fetch can't read X), so they show up in the payloads below.
    # Shorteners resolved ONCE, then both materialisers run off the same list:
    # X status links become quick_take candidates carrying the post's actual
    # text (the editor's web_fetch can't read X), every OTHER link becomes an
    # ordinary news candidate — so an "add this essay: <url>" request reaches
    # the editor as a real item_id instead of one it has to mint (2026-09-03).
    reply_targets = await _resolve_reply_targets(feedback)
    post_links: dict[str, str] = {}
    quoted_posts: dict[str, str] = {}
    reply_items = await _materialize_reply_status_links(
        session, reply_targets, provider, linked=post_links, quoted=quoted_posts
    )
    # The pieces those posts link to ride the article path after the reply's
    # own links (which keep first claim on the TIPS_MAX_LINKS cap), each
    # announced with the post it came from.
    post_links = {u: p for u, p in post_links.items() if u not in reply_targets}
    new_articles, known_articles = await _materialize_reply_article_links(
        session, [*reply_targets, *post_links], provider
    )
    # ONE scoring call across both: score_items is a Message-Batches round-trip
    # in prod (minutes), and the 2026-09-03 reply — one X link, one article —
    # is exactly the shape that would otherwise pay for two of them, serially,
    # while the maintainer waits. Existing rows are deliberately absent: they
    # keep their own score, status and window (see the materialiser).
    created = [*reply_items, *new_articles]
    # A held article the scorer never reached (still NEW, unscored) is the
    # exception: placed as it stands it would ship unscored and without the
    # categories the trends chart reads (ITEM-6). It rides the same call;
    # _score_unscored writes score, reason and categories only, never status.
    unscored_known = [it for it in known_articles if it.relevance_score is None]
    if created or unscored_known:
        # Rows this pass scores (new ones, or still NEW) — an existing scored
        # row is announced by id below and otherwise left alone, like the
        # article materialiser's.
        fresh_quoted = [
            it for it in reply_items
            if it.url in quoted_posts
            and (it.relevance_score is None or it.status == ItemStatus.NEW)
        ]
        # The linked posts' pictures, before they are scored (only unread
        # attachments; time-boxed, never raises).
        await read_post_media(provider, reply_items, budget_s=CRITICAL_PATH_BUDGET_S)
        await _score_unscored(session, provider, [*created, *unscored_known])
        _activate_reply_items(
            [it for it in reply_items if it.url not in quoted_posts], quick_take=True
        )
        # A quoted post was never typed by the maintainer either, so no reply
        # floor — the linked-piece rule below. It is a post, so it rides the
        # Quick-Take pool when it scores in; below threshold it stays
        # placeable by its announced id (reply_links carries its text).
        for it in fresh_quoted:
            _settle_unfloored(it, quick_take=True)
        _activate_reply_items(
            [it for it in new_articles if it.url not in post_links], quick_take=False
        )
        # A post's linked piece was never typed by the maintainer, so it gets
        # no reply floor: a shared post's GitHub repo / sign-up page / video
        # would otherwise sit in tomorrow's pool and the raw feed as
        # above-threshold news (#707 review). The scorer's verdict stands —
        # being announced by id (reply_links) is what lets the editor place
        # it, exactly as for an existing DROPPED row.
        for it in new_articles:
            if it.url in post_links:
                _settle_unfloored(it, quick_take=False)
        await session.flush()
    reply_articles = [*new_articles, *known_articles]
    reply_links = [
        {"url": it.url, "item_id": str(it.id), "kind": "x",
         # A quoted post may sit in no pool (scored out, or a row we already
         # held), so its words travel with its id.
         **({"via": quoted_posts[it.url], "text": it.summary or ""}
            if it.url in quoted_posts else {})}
        for it in reply_items
    ] + [
        {"url": it.url, "item_id": str(it.id), "kind": "article",
         **({"via": post_links[it.url]} if it.url in post_links else {})}
        for it in reply_articles
    ]
    # Fold finalize-time anomalies (e.g. the reply-link fetch above failing)
    # into the issue's ledger so the revise prompt below explains today's
    # problems from evidence — and the retro export keeps them.
    finalize_notes = drain_anomalies()
    if finalize_notes:
        issue.ops_notes = merge_notes(issue.ops_notes, finalize_notes)
    current = await _ordered_items(session, issue)
    # Blurbs go to the editor in their [words](url) markdown form (the
    # check-in note precedent: the editor must SEE where each inline link is
    # anchored to preserve or move it when rewriting; a link-free blurb is
    # unchanged plain text). The revise parse splits the markup back out.
    current_payload = [
        {"item_id": str(it.id), "title": it.title, "url": it.url,
         "blurb": blurb_markdown(it), "source_name": it.effective_source_name,
         "score": it.relevance_score, "recommended": it.recommended,
         "url_titled": is_url_titled(it), "engagement": it.engagement}
        for it in current
    ]
    # The reviewer replies to what the PREVIEW showed them — so the freshness
    # windows below are anchored at the preview email's send time, not now().
    # send_preview stamps review_sent_at BEFORE querying its pools, so this
    # guarantees the revise pools are a superset of the preview's. Recomputing
    # at now() silently aged out edge items between the ~07:15 preview and the
    # 08:30+ finalize tick (2026-08-11: two tipped posts the reply asked to
    # quote were 5 minutes inside the window at preview time and 61 minutes
    # outside it at revise time — the editor had no item id to act on).
    as_of = _as_aware(issue.review_sent_at)
    candidates = _uncarded(issue, await _candidate_items(session, as_of=as_of))
    candidate_payload = [
        {"item_id": str(it.id), "title": it.title, "url": it.url,
         "summary": it.summary or "", "source_name": it.effective_source_name,
         "score": it.relevance_score, "engagement": it.engagement,
         "url_titled": is_url_titled(it), "maintainer_pick": it.maintainer_pick}
        for it in candidates
    ]
    # The flagged Quick-Take pool — a reviewer-requested change of the quote
    # cards may pick from it.
    quick_items = await _quick_take_candidate_items(session, as_of=as_of)
    # The cards already on the issue, resolved back to their items: the prompt
    # prints each card with that item_id and the quotable set below accepts
    # it, so a kept card is re-listed by its own id whether or not its post is
    # still in any pool (the 2026-09-04 re-anchored-slot shape).
    current_cards = issue.quick_takes if isinstance(issue.quick_takes, list) else []
    card_items = await _current_card_items(session, current_cards)
    cards_payload = [
        {**qt, "item_id": str(card_items[qt["url"]].id)}
        if isinstance(qt, dict) and qt.get("url") in card_items else qt
        for qt in current_cards
    ] or None
    # Explicit column select — preview_email is a deferred blob column, and
    # attribute access on a freshly-loaded row would lazy-load (async
    # SQLAlchemy raises MissingGreenlet on that; the CLAUDE.md gotcha).
    preview_email = (
        await session.execute(
            select(Issue.preview_email).where(Issue.id == issue.id)
        )
    ).scalar_one_or_none()
    quick_payload = [
        {"item_id": str(it.id), "title": it.title, "url": it.url,
         "summary": it.summary or "", "source_name": it.effective_source_name,
         # Carried so the revise prompt can tag the maintainer's own tips in
         # this pool — "include my Ngo tip as a Quick Take" needs the editor
         # to see which entry IS the tip (assembly's pool already shows it).
         "maintainer_pick": it.maintainer_pick,
         # For the post's pictures (``prompts.media_lines``); the signals
         # whitelist renders nothing else from it in this pool.
         "engagement": it.engagement}
        for it in quick_items
    ]
    recent = await _recent_issue_items(session, config.DEDUP_LOOKBACK_ISSUES)
    # Same trusted trend block assembly saw — a blurb rewrite here must not
    # silently strip the trend framing.
    trend_context = await render_trend_context(session)

    result = await _revise_with_one_retry(
        session, issue, provider, comments,
        ReviseInput(
            subject=issue.subject or "",
            current_items=current_payload,
            candidates=candidate_payload,
            recent=recent,
            feedback=feedback,
            trend_context=trend_context,
            # The same standing-preferences memo assembly used (stored on the
            # issue) — so the maintainer's standing wishes still apply while their
            # fresh reply is acted on.
            editorial_memo=issue.editorial_memo,
            # The issue's retrospective sections, so the reviewer can ask to fix
            # or drop one ("the 30-day check-in has the wrong benchmark", "cut
            # the six-month note").
            checkins=issue.checkins if isinstance(issue.checkins, list) else None,
            # The quote cards + their flagged pool, so a reply can reshuffle or
            # drop them ("cut the second quick take", "quote Karpathy instead").
            quick_takes=cards_payload,
            quick_take_candidates=quick_payload,
            # The In Case You Missed It entries as they stand, so a reply can
            # add, drop, or re-list one ("put the paper I sent in ICYMI").
            icymi=issue.icymi if isinstance(issue.icymi, list) else None,
            # The release register as it stands, so a reply can add, drop, or
            # correct a line ("add Model X to the releases", "the cost is wrong").
            releases=issue.releases if isinstance(issue.releases, list) else None,
            # Its updates to past releases, so a reply can drop or correct one.
            release_updates=(issue.release_updates
                             if isinstance(issue.release_updates, list) else None),
            # The funding lines with their ids, so a reply can remove one,
            # reword one, or have its page read again ("the date on the second
            # funding line is wrong").
            funding=_issue_funding(issue) or None,
            # The vibes column as written, so the editor can rewrite it when
            # its own edits (a lead swap, a dropped story) make it stale — the
            # column is otherwise carried verbatim and can't be fixed later.
            # Its inline links written back as [words](url), so a rewrite can
            # keep them where they sit.
            vibes=vibes_markdown(issue) if issue.vibes else None,
            # X posts from the reply, pre-fetched + materialised above — the
            # prompt tells the editor these already exist as candidates.
            reply_links=reply_links or None,
            # The run's operational anomalies (assembly-time + the finalize-time
            # ones folded in above) — trusted pipeline telemetry, so the editor
            # explains problems in its note instead of guessing around them.
            ops_notes=issue.ops_notes if isinstance(issue.ops_notes, list) else None,
            # The preview email as sent (token scrubbed) — the text the reply
            # was written against, so the editor resolves positional and
            # quoted references instead of guessing.
            preview_email=preview_email,
        ),
        # Same editor freedom as assembly: the archive toolkit + the
        # spawn-a-researcher tool (stub ignores it).
        toolkit=archive_toolkit(session, include_feedback=True),
        # The X posts whose pictures the editor may look at itself: every
        # post in front of it (the edition's stories, which carry their media
        # blocks, its cards, both pools, and the reply's posts, a quoted one
        # in no pool included).
        picture_items=[*current, *card_items.values(), *candidates,
                       *quick_items, *reply_items],
    )

    # Second sweep: anomalies from the revise call itself (an editorial-model
    # failover/refusal, a batch fallback) — arguably the most interesting
    # finalize anomalies. Finalize is one process per invocation, so "the
    # next drain" would discard them; fold them in even when the revise
    # failed (the held-issue alert morning is exactly when they matter).
    revise_notes = drain_anomalies()
    if revise_notes:
        issue.ops_notes = merge_notes(issue.ops_notes, revise_notes)

    if result.failed:
        # The revise pass couldn't apply the reply (e.g. an unparseable
        # web_search response), retry included. Leave the issue and the comments untouched — the
        # caller holds the send and alerts the maintainer, and a later finalize
        # can retry — rather than silently shipping the un-revised digest.
        logger.warning("Revise failed for issue %s; leaving it unmodified", issue.run_date)
        return result

    current_by_id = {str(it.id): it for it in current}
    # Every unattached row the revise call saw is id-addressable as a NEWS
    # item: today's news candidates, the flagged quick-take pool (a reviewer
    # may promote a QUICK TAKE CANDIDATES entry to a story — the flag is a
    # routing hint, not a wall, and the parser admits the pool's ids; a
    # sub-threshold flagged item only ever lands here on that explicit ask),
    # and the reply's materialised X posts (a subset of the quick pool by
    # construction — listed for robustness; in-issue ones were skipped at
    # materialise time, so all of these are guaranteed unattached).
    cand_by_id = {
        str(it.id): it
        for it in (*candidates, *quick_items, *reply_items, *reply_articles)
    }
    # ...and the items behind the issue's own cards (2026-09-04): the editor
    # sees each card's item_id and may promote the card to a story ("run the
    # second quick take as a full story") — for the post in NO pool that the
    # card id exists for, the parser now admits it (#602 review), so the
    # apply step must resolve it too, or the id dies here instead. Cards are
    # display snapshots of SCORED, unattached rows, so this is a no-steal
    # set by construction; the guard is the belt for a card whose URL has
    # since been placed in another edition.
    cand_by_id.update({
        str(it.id): it for it in card_items.values() if it.issue_id is None
    })

    keep: set[str] = set()
    placed_urls: set[str] = set()
    position = 0
    # The pre-revise lead pair, so a swapped/dropped top story that the model
    # didn't reflect in the subject can be caught below.
    old_lead_ids = [str(it.id) for it in
                    sorted(current, key=lambda it: it.position or 0)[:2]]
    old_subject = issue.subject or ""
    placed_titles: list[str] = []
    new_lead_ids: list[str] = []
    # A story lost from one of the editor's first two slots — seeded from the
    # parser's own lead-slot drops (the assembly twin's shape), extended by
    # skips in the loop below.
    lead_dropped = result.lead_dropped
    for ri in result.items:
        if ri.item_id:
            # Only items from this issue or today's candidate pool are eligible —
            # an id outside that set is skipped (never steal one from a past
            # issue). The live parser already rejects such ids with an anomaly
            # note; this is the belt for a provider that bypasses it, so the
            # skip is at least never silent.
            item = current_by_id.get(ri.item_id) or cand_by_id.get(ri.item_id)
            if item is None:
                logger.warning(
                    "Revise: item id %r is neither on the issue nor in today's "
                    "pools — skipped", ri.item_id[:60],
                )
                # The parser's twin drop notes the ledger; this one must too,
                # or a story lost HERE is a WARNING nobody reads while the
                # editor's note reports it as shipped (the 2026-09-03 shape,
                # one street later). Our own composed text — never the id.
                note_anomaly(
                    "revise",
                    "editor-listed story dropped: item id is neither on the "
                    "issue nor in today's candidate pools",
                )
        else:
            item = await _get_or_create_item(session, ri, provider)
            if item is None:
                # No usable http(s) URL (or one past the column bound). The
                # parser rejects most of these upstream with its own note; this
                # is the belt, and the third member of the same family as the
                # two skips around it — a story the editor listed, gone, and
                # the note about to claim otherwise.
                logger.warning(
                    "Revise: addition without a usable source URL — skipped"
                )
                note_anomaly(
                    "revise",
                    "editor-listed story dropped: the addition carried no "
                    "usable source URL",
                )
            elif item.issue_id is not None and item.issue_id != issue.id:
                # The URL resolved to an item already published in another issue
                # — re-homing it would silently rewrite that issue's archive page
                # (the same never-steal rule as the item_id path; covers the
                # uq_items_url race reuse inside get_or_create_item too). URLs
                # are globally unique, so no duplicate row is created either.
                logger.warning(
                    "Revise suggested %s, which already belongs to another issue "
                    "— skipping the addition", item.url,
                )
                note_anomaly(
                    "revise",
                    "editor-listed story skipped: its URL already ran in an "
                    "earlier edition (re-homing it would rewrite that archive "
                    "page)",
                )
                item = None
        if item is None:
            if len(new_lead_ids) < 2:
                lead_dropped = True
            continue
        # Dedupe: a model that lists the same item (or URL) twice must not create
        # a duplicate row or a gap in positions.
        if str(item.id) in keep:
            continue
        item.issue_id = issue.id
        item.position = position
        placed_urls.add(item.url)
        if ri.title and ri.title.strip() and not _is_title_echo(ri.title, item.title):
            # The editor may headline a row whose page we couldn't read (its
            # stored title is the raw URL — the reply-link fallback), and —
            # since 2026-09-11 — re-headline a kept item when the reviewer
            # asked ("rewrite the summary and the title", "drop 'Sep 9, 2026
            # Alignment' from the heading": both requests were applied by the
            # editor and silently dropped here; the prompt supplies "title"
            # only on request). The gate is no longer structural — the prompt
            # is what stands between the editor and a publication's own
            # headline, which is permanent in the archive — so an unasked
            # rewrite must be visible: the ledger note reaches the ack above
            # the reply echo (the #629 review). Our own composed text only.
            # BEFORE the placed_titles append: a regenerated subject is built
            # from that list, and would otherwise name the story by its URL.
            if is_url_titled(item):
                logger.info("Revise: editor supplied a headline for the URL-titled item %s",
                            item.id)
            else:
                logger.info("Revise: editor re-headlined item %s (%r -> %r)",
                            item.id, (item.title or "")[:80], ri.title.strip()[:80])
                note_anomaly(
                    "revise",
                    "the editor re-headlined a placed story (a reviewer-requested "
                    "retitle — check the reply asked for it)",
                )
            item.title = ri.title.strip()[:2000]
        placed_titles.append(item.title or "")
        if len(new_lead_ids) < 2:
            new_lead_ids.append(str(item.id))
        item.blurb = ri.blurb or item.blurb or item.relevance_reason
        # Spans travel with the text: a replacement blurb brings its own spans
        # (possibly none — a rewrite that dropped the markup drops the links);
        # an empty ri.blurb kept the stored blurb, so the stored spans stay.
        if ri.blurb:
            item.blurb_spans = ri.blurb_spans or None
        # None = preserve the item's current flag (model/stub said nothing).
        if ri.recommended is not None:
            item.recommended = ri.recommended
        item.status = ItemStatus.INCLUDED
        keep.add(str(item.id))
        position += 1

    # Detach any previously-included item the revise pass dropped: back to the
    # candidate pool (we keep history; it can return another day).
    for it in current:
        if str(it.id) not in keep:
            it.issue_id = None
            it.position = None
            it.status = ItemStatus.SCORED
            it.blurb = None
            it.blurb_spans = None
            it.recommended = False

    new_subject = _ensure_digest_prefix(result.subject or issue.subject)
    # Two ways the subject can name a story readers won't find in the lead
    # slots — both regenerate from what was actually placed (plainer, never
    # wrong) and say so in OPERATIONAL NOTES:
    # - a lead-slot story the editor listed was never placed (the parser's
    #   ReviseResult.lead_dropped, or a skip in the loop above while fewer
    #   than two items had been kept) — the assembly-side 2026-08-28 shape;
    # - the lead pair changed but the subject came back verbatim (the model
    #   rewrote the list, not the line). Known trade-off there: a reply of
    #   "swap the top two but leave the subject alone" is indistinguishable
    #   from an unreflected swap (the tell IS the unchanged subject), so the
    #   reviewer's explicit keep is overridden — accepted, since the
    #   regenerated line is at worst plain, never wrong.
    subject_stale = (
        new_lead_ids != old_lead_ids
        and new_subject.strip() == _ensure_digest_prefix(old_subject).strip()
    )
    if placed_titles and (lead_dropped or subject_stale):
        new_subject = grounded_subject(placed_titles)
        reason = (
            "a lead-slot story the editor listed was not placed"
            if lead_dropped else
            "lead stories changed but the subject was not rewritten"
        )
        logger.warning("Revise: %s — subject regenerated: %r", reason, new_subject)
        note_anomaly("revise", f"{reason}; subject regenerated from the placed items")
    issue.subject = new_subject
    # Check-in patches (tri-state: None = the model had no opinion → every
    # section preserved verbatim, like an untouched recommended flag).
    if result.checkins:
        issue.checkins = apply_checkin_patches(issue.checkins, result.checkins)
    # Quick-Takes patch (same tri-state): drop the section, or rebuild the
    # snapshot list via assembly's attach helper (no recent-URL veto — the
    # reviewer's explicit choice wins — but the URLs placed in the news list
    # above ARE vetoed: news wins a double appearance, as at assembly, so a
    # post promoted to a story can't also ride as its own card). Quotable ids
    # span everything the revise
    # call saw — the flagged pool PLUS today's candidates and the issue's own
    # items — because a reviewer may ask to quote a post the scorer never
    # flagged shortform (matching _parse_revise_quick_takes' validation).
    if result.quick_takes is not None:
        if result.quick_takes.get("drop"):
            issue.quick_takes = None
        else:
            quotable = {
                str(it.id): it
                for it in (*quick_items, *candidates, *current, *card_items.values(),
                           *reply_items, *reply_articles)
            }
            entries = result.quick_takes.get("items", [])
            # The reviewer may quote items outside the flagged pool (a news
            # candidate, a current item) — those carry scout/roundup/tip
            # descriptions, so fetch the real post text before the attach
            # guard sees them (assembly only materialized the flagged pool).
            unquotable = await ensure_verbatim_quotes(
                session,
                [quotable[e["item_id"]] for e in entries if e.get("item_id") in quotable],
            )
            previous = issue.quick_takes
            # A re-listed card keeps the framing note it already carries when
            # the entry says nothing about it (blurb absent/null → None from
            # the parser); "" is the explicit clear. Re-listing by id is the
            # standard way to keep a card through a one-card drop
            # (2026-09-04), and attach rebuilds every card from the Item +
            # the entry's blurb — so without this, a kept card's note vanished
            # unless the editor re-typed it (#602 review). Keyed on the card's
            # dedup key, like the double-appearance sweep below.
            previous_notes = {
                quick_take_dedup_key(qt.get("url") or ""): qt.get("blurb")
                for qt in (previous or []) if isinstance(qt, dict) and qt.get("blurb")
            }

            def _entry_blurb(e: dict) -> str:
                if e.get("blurb") is not None:
                    return e["blurb"]
                item = quotable.get(e.get("item_id"))
                if item is None:
                    return ""
                return previous_notes.get(quick_take_dedup_key(item.url or ""), "") or ""

            # The excerpt is tri-state the same way: an entry without one keeps
            # a re-listed card's current cut (its quote, which starts or ends
            # in "…" when cut — attach re-derives the same cut from it, or the
            # whole post when the quote was whole); "" restores the whole post.
            previous_quotes = {
                quick_take_dedup_key(qt.get("url") or ""): qt.get("quote")
                for qt in (previous or [])
                if isinstance(qt, dict)
                and ((qt.get("quote") or "").endswith("…")
                     or (qt.get("quote") or "").startswith("…"))
            }

            def _entry_excerpt(e: dict) -> str | None:
                if "excerpt" in e:
                    return e["excerpt"] or None
                item = quotable.get(e.get("item_id"))
                if item is None:
                    return None
                return previous_quotes.get(quick_take_dedup_key(item.url or ""))

            # The picture's words too: an entry without them keeps the card's
            # (attach reads them from here); "" takes them off; new words are
            # held to the pictures THIS call was shown.
            previous_image_texts = {
                quick_take_dedup_key(qt.get("url") or ""): qt["image_text"]
                for qt in (previous or [])
                if isinstance(qt, dict) and isinstance(qt.get("image_text"), str)
            }

            issue.quick_takes = None  # replace, not append (attach skips None)
            _attach_quick_takes(
                issue,
                [
                    AssembledItem(item_id=e.get("item_id"), blurb=_entry_blurb(e),
                                  excerpt=_entry_excerpt(e),
                                  image_text=e.get("image_text"))
                    for e in entries
                ],
                quotable,
                placed_urls,
                unquotable=unquotable,
                seen_pictures=result.pictures_seen,
                kept_image_texts=previous_image_texts,
            )
            if issue.quick_takes is None and previous:
                # Every replacement entry died at attach (the misquote guard,
                # the intra-list dedup, or an id outside the quotable set). The
                # parser's "a replacement validating to zero entries is
                # no-opinion, never a silent wipe" invariant applies here
                # too: keep the verified cards assembly attached rather than
                # shipping no section the reviewer never asked to empty
                # (that's what drop is for).
                logger.warning(
                    "Revise quick-takes replacement lost every card (misquote "
                    "guard, dedup, or unknown ids) — keeping the previous %d "
                    "card(s)", len(previous),
                )
                issue.quick_takes = previous
    # News wins a double appearance (the assembly rule), on every path: a card
    # whose post now runs as a story — a QUICK TAKE CANDIDATES entry the
    # reviewer promoted, or a rejected story that was also carded — leaves the
    # cards list whether the editor rebuilt it (vetoed above), left it verbatim
    # (no patch), or a lost replacement restored the previous cards.
    if issue.quick_takes and placed_urls:
        placed_keys = {quick_take_dedup_key(u) for u in placed_urls}
        cards = [
            qt for qt in issue.quick_takes
            if not (isinstance(qt, dict)
                    and quick_take_dedup_key(qt.get("url") or "") in placed_keys)
        ]
        if len(cards) != len(issue.quick_takes):
            n_dropped = len(issue.quick_takes) - len(cards)
            # WARNING + anomaly, not INFO: this can override an explicit "card it
            # AND keep the story" ask, and the editor's note already says
            # "applied" — the reviewer must see the card went (2026-09-02 review).
            logger.warning(
                "Revise: %d quick-take card(s) dropped — the post now runs as a "
                "story (news wins a double appearance)", n_dropped,
            )
            note_anomaly(
                "revise",
                f"{n_dropped} quick-take card(s) dropped because the post now runs "
                "as a story (news wins a double appearance)",
            )
            issue.quick_takes = cards or None
    # In Case You Missed It patch (same tri-state): drop the section, or
    # rebuild the snapshot list via assembly's attach helper. Ids span
    # everything the revise call saw (the flagged pool, today's candidates,
    # the issue's own items and cards, and every reply link — including a
    # row we already held but the scorer had binned, which is in no pool
    # and is the section's likeliest input: "put the older paper I sent in
    # ICYMI"); a current entry is re-listed by url and keeps its note
    # unless the entry gives a new one. A piece a past edition ran is kept
    # here too (allowed since 2026-10-25, over a higher bar), with the
    # edition named in a reviewer-visible anomaly.
    # The apply-side pool both snapshot sections resolve ids against: everything
    # the revise call saw.
    snapshot_pool = {
        str(it.id): it
        for it in (*quick_items, *candidates, *current, *card_items.values(),
                   *reply_items, *reply_articles)
    }
    if result.icymi is not None:
        if result.icymi.get("drop"):
            issue.icymi = None
        else:
            pool = snapshot_pool
            previous = issue.icymi if isinstance(issue.icymi, list) else None
            used = placed_urls | {
                (qt.get("url") or "") for qt in _issue_quick_takes(issue)
            }
            _attach_icymi(
                issue, result.icymi.get("items", []), pool,
                await covered_urls(session), used,
                stage="revise", previous=previous,
            )
            if issue.icymi is None and previous:
                # Every replacement entry died at attach (no note, a
                # double appearance, an id outside the pool) — the quick-takes
                # rule: a replacement validating to nothing is no opinion,
                # never a silent wipe (that's what drop is for).
                logger.warning(
                    "Revise in-case-you-missed-it replacement lost every entry — "
                    "keeping the previous %d", len(previous),
                )
                issue.icymi = previous
    # One appearance per piece, on every path: an entry whose piece now runs
    # as a story or a card (the reviewer promoted it, or the editor rebuilt
    # the cards around it) leaves the section.
    if issue.icymi:
        taken = {coverage_key(u) for u in placed_urls} | {
            coverage_key(qt.get("url")) for qt in _issue_quick_takes(issue)
        }
        kept_entries = [
            e for e in issue.icymi
            if not (isinstance(e, dict) and coverage_key(e.get("url")) in taken)
        ]
        if len(kept_entries) != len(issue.icymi):
            n_dropped = len(issue.icymi) - len(kept_entries)
            logger.warning(
                "Revise: %d in-case-you-missed-it entr%s dropped — the piece now "
                "runs as a story or card", n_dropped, "y" if n_dropped == 1 else "ies",
            )
            note_anomaly(
                "revise",
                f"{n_dropped} in-case-you-missed-it entr"
                f"{'y' if n_dropped == 1 else 'ies'} dropped because the piece now "
                "runs as a story or quote card (one appearance per piece)",
            )
            issue.icymi = kept_entries or None
    # Notable AI Releases patch (same tri-state): drop the section, or rebuild
    # the register via assembly's attach helper — ids span everything the call
    # saw, a current line is re-listed by url + name and keeps every field it omits,
    # and a release a past edition listed is refused with the edition named.
    # The list carries the updates to past releases too (an entry marked
    # "update"), so a replacement that leaves one out drops it, and says so.
    if result.releases is not None:
        def _update_keys() -> set[str]:
            return {release_update_key(u) for u in issue.release_updates or []
                    if isinstance(u, dict)}

        had_updates = _update_keys()
        if result.releases.get("drop"):
            issue.releases = None
            issue.release_updates = None
        else:
            previous = issue.releases if isinstance(issue.releases, list) else None
            picks = result.releases.get("items", [])
            _attach_releases(
                issue, picks, snapshot_pool,
                await listed_release_keys(session),
                stage="revise", previous=previous,
                targets=(await release_update_targets(session)
                         if any(p.update for p in picks) else None),
            )
            if issue.releases is None and previous:
                logger.warning(
                    "Revise notable-releases replacement lost every line — "
                    "keeping the previous %d", len(previous),
                )
                issue.releases = previous
        gone = len(had_updates - _update_keys())
        if gone:
            note_anomaly("revise", f"{gone} release update{'s' if gone > 1 else ''} this "
                                   "edition had for /releases "
                                   f"{'are' if gone > 1 else 'is'} not in the revised "
                                   "list (left out, or refused as noted), so /releases "
                                   f"will not show {'them' if gone > 1 else 'it'}")
    # Funding and Fellowships patch (docs/funding.md, "The editor's changes"),
    # in this revise's own commit, each part filing the note the ack shows
    # beside the editor's account (ours: numbers, ids, outcomes and dates).
    # Removals first: the named lines leave this edition and every other
    # unsent one, and their rows are dismissed for good
    # (corrections.remove_funding_lines, the step a correction takes too).
    # Then the pages to read, through the daily step's own read, so a line's
    # date, facts and link still come only from its page; what the reads
    # leave decides this edition's lines. Then the rewordings of a row's
    # name, funder, kind or note, which /grants and this edition's line show.
    if result.funding is not None:
        from ai_news.pipeline import corrections
        from ai_news.pipeline import funding as funding_step

        if result.funding.get("remove"):
            await corrections.remove_funding_lines(
                session, issue, result.funding["remove"], who="revise")
        if not config.FUNDING_ENABLED and (result.funding.get("read")
                                           or result.funding.get("edit")):
            # The section's switch (AI_FUNDING_ENABLED) is off: no page is
            # read and no row changes, whoever asks.
            note_anomaly("funding", "the revise editor's funding reads and rewordings were "
                                    "not made: Funding and Fellowships is switched off")
        elif result.funding.get("read") or result.funding.get("edit"):
            if result.funding.get("read"):
                await funding_step.read_for_editor(
                    session, provider, issue, result.funding["read"])
            if result.funding.get("edit"):
                await funding.edit_rows(session, issue, result.funding["edit"])
    # Vibes patch (same tri-state): None preserves the column (text AND links)
    # verbatim; {"drop": True} removes it (None, matching the vibes stage's
    # own empty→None normalisation); {"text": ..., "spans": ...} replaces both
    # (the parse guarantees a non-empty text, so a careless empty patch can't
    # blank it).
    if result.vibes is not None:
        if result.vibes.get("drop"):
            issue.vibes = None
            issue.vibes_spans = None
        elif result.vibes.get("text"):
            issue.vibes = result.vibes["text"]
            issue.vibes_spans = result.vibes.get("spans") or None
    issue.item_count = position
    _mark_replies_applied(issue, comments)
    if result.note:
        logger.info("Review note for issue %s: %s", issue.run_date, result.note)
    # Persist the editor's note (it's also emailed to the reviewer after the
    # send) so the weekly retro can mine recurring blockers — "couldn't
    # retrieve the post", "no real source" — instead of the reason a request
    # didn't work living only in one morning's inbox. The latest applied
    # revise is authoritative (a retried reply overwrites).
    issue.revise_note = (result.note or "").strip() or None
    # Third sweep: anomalies raised while APPLYING the revise result — the
    # quick-take attach guard's dropped-card note (the 2026-08-04/05 cards
    # this drain exists for: requested twice, dropped here, revise note said
    # "applied"), or an X fetch failure inside ensure_verbatim_quotes above.
    # Finalize is one process per invocation, so without this drain those
    # notes die with it — or worse, leak into the NEXT issue's pre-revise
    # drain when finalize_due_reviews works through a multi-issue catch-up.
    apply_notes = drain_anomalies()
    if apply_notes:
        issue.ops_notes = merge_notes(issue.ops_notes, apply_notes)
    await session.flush()
    logger.info("Applied review to issue %s: %d items after revision", issue.run_date, position)
    return result


def _mark_replies_applied(issue: Issue, comments: list[ReviewComment]) -> None:
    """Accept review replies: stamp them ``processed`` and release the held
    latch. The ONE writer of that flag on a review comment (a retro reply is
    born processed, in ``record_reply``).

    Two callers, both of which commit before the broadcast: ``apply_feedback``
    after a successful revise, and ``finalize_issue``'s approval fast path.
    ``finalize_issue`` relies on that (invariant 0 of the ReviewComment
    machine, docs/state-machines.md): a processed review comment on an
    IN_REVIEW issue means an earlier pass accepted the replies and committed,
    then didn't send, so the pass that ships the issue owes their ack.

    The latch goes with the stamp so "IN_REVIEW, revised" is never also
    "held". A held edition whose retry revised and then failed its send (0/N)
    used to keep ``revise_alert_sent_at``: the catch-up ticks went on skipping
    an edition that needed only a send, until the next 10:00 primary, and the
    panel said the reply could not be applied. Cleared, the next tick treats
    it as any morning's failed send: nothing is pending, so it sends the
    revised edition as it stands and no editor pass runs. A reply that lands
    later re-arms the latch through ``record_reply`` as always.
    """
    for c in comments:
        c.processed = True
    issue.revise_alert_sent_at = None


# The replies that mean "send it as it stands" and nothing else. The banner
# offers "Reply 'looks good' … to send as-is"; until 2026-11-11 that reply ran
# the full editorial revise (about 4 minutes and $5 on the editorial tier, and
# a failure held the edition). Whole-body match only, on purpose: one more
# word, a link, a signature, and the reply goes to the editor as before, which
# is the safe direction (an edit is never skipped; at worst an approval costs
# a revise).
_APPROVALS = frozenset({
    "looks good", "looks good to send", "looks good to send as-is",
    "looks good to send as is", "lgtm", "send", "send it", "ship it",
    "good to go", "approved", "\N{THUMBS UP SIGN}",
})
# Skin-tone modifiers and the emoji variation selector a phone adds to a thumbs-up.
_EMOJI_MODIFIERS_RE = re.compile("[\U0001F3FB-\U0001F3FF\uFE0F]")
_APPROVAL_NOTE = "Sent as assembled on your approval; no editor pass ran."


def _is_bare_approval(body: str | None) -> bool:
    """Is this reply, in its entirety, one of ``_APPROVALS``?

    ``body`` is the stored reply, which the inbound webhook already cut down
    with ``_strip_quoted_history`` (the quoted preview under a phone reply is
    gone before it is stored). Ignored here: case, surrounding and repeated
    whitespace, trailing ``.``/``!``/``,``, and emoji modifiers.
    """
    text = _EMOJI_MODIFIERS_RE.sub("", " ".join((body or "").split())).casefold()
    return text.rstrip(".!, ") in _APPROVALS


async def finalize_issue(
    session: AsyncSession,
    issue: Issue,
    *,
    provider: LLMProvider | None = None,
    client=None,
    dry_run: bool = False,
    force: bool = False,
    catchup: bool = False,
    may_hold: bool = True,
) -> int:
    """Apply any pending replies and send ``issue`` to subscribers.

    Returns the recipient count, 0 if there was nothing to do, -1 if the review
    window hasn't elapsed yet (and ``force`` wasn't set), or -2 if the send is
    held and the maintainer alerted: a reviewer reply couldn't be applied, or
    the stub fallback assembled the edition and nobody replied to its preview.

    ``catchup`` marks a tick of the dense catch-up timer, for which a
    not-yet-elapsed window is the expected outcome: it is logged at INFO, not
    WARNING, and since 2026-12-05 a reply's grace may push the deadline past
    the floor (``_review_deadline``'s ``grace_may_extend``). Every other caller
    keeps the min, so the 10:00 primary never waits on a reply.

    ``may_hold`` False means never the send hold (the panel's finalize).
    """
    if issue.status == IssueStatus.SENT:
        logger.info("Issue %s already sent; nothing to finalize", issue.run_date)
        return 0
    if issue.status != IssueStatus.IN_REVIEW:
        logger.info("Issue %s not in review (status=%s); skipping", issue.run_date, issue.status)
        return 0
    from ai_news.digest import refresh_issue_columns, try_lock_issue_for_send

    if not await try_lock_issue_for_send(session, issue):
        logger.warning(
            "Issue %s: another finalize or send holds it — skipping this pass "
            "(the next tick retries)", issue.run_date,
        )
        return 0
    # Re-read under the lock: the run that held it may have just revised or
    # sent this issue since our caller loaded it (flush first: a refresh
    # would otherwise drop a caller's unflushed change).
    await session.flush()
    await refresh_issue_columns(session, issue)
    if issue.status != IssueStatus.IN_REVIEW:
        logger.info("Issue %s left review while we waited (status=%s); skipping",
                    issue.run_date, issue.status)
        return 0
    comments = (
        await session.execute(
            select(ReviewComment)
            .where(
                ReviewComment.issue_id == issue.id,
                ReviewComment.processed.is_(False),
                # Belt for the stamp in record_reply: the retro channel is
                # feedback ABOUT a sent edition, never edits to one.
                ReviewComment.kind == str(ReviewCommentKind.REVIEW),
            )
            .order_by(ReviewComment.created_at)
        )
    ).scalars().all()
    # "Has the maintainer responded at all?" — any comment counts, processed
    # included (a processed comment with the issue still IN_REVIEW is the
    # revise-succeeded-send-crashed edge). A silent morning gets the later
    # REVIEW_NO_REPLY_DEADLINE floor; a reply keeps the earlier floor and sets
    # the deadline to the latest reply + REVIEW_REPLY_GRACE_MINUTES (an
    # explicit reply waives the reviewer-protection window, and the grace
    # keeps a quick follow-up email in the same revise pass): on a catch-up
    # tick even past the floor, elsewhere min'd with it. The max is over ALL
    # comments so a follow-up reply pushes the grace out from the latest one.
    last_reply_at = _as_aware(
        (
            await session.execute(
                select(func.max(ReviewComment.created_at))
                .where(ReviewComment.issue_id == issue.id)
            )
        ).scalar()
    )
    has_reply = last_reply_at is not None
    if not force and not review_window_elapsed(
        issue, has_reply=has_reply, last_reply_at=last_reply_at,
        # Only a catch-up tick waits out the grace after the floor: the
        # primary is the heartbeat's sent-by check (_review_deadline).
        grace_may_extend=catchup,
    ):
        # Not sendable yet. With the window anchored at preview-email time this
        # is the *expected* state for every catch-up tick between the preview and
        # the deadline (the next tick after the deadline clears sends — a
        # recorded reply pulls that deadline to reply + grace), for ticks on a
        # morning the pipeline ran slow, and for every tick
        # before the no-reply floor on a silent morning. It only means a
        # digest is late-or-lost when no later tick remains — the primary
        # finalize's today-edition-sent heartbeat check covers that. A blocked
        # *manual* finalize can be re-run with `--finalize --force`.
        #
        # Log level follows who is asking: a catch-up tick fires every minute
        # through the window, so for it this is the routine idle state — as a
        # WARNING it was ~235 identical lines in 14 days of the production
        # journal, over 80% of the pipeline's warnings (2026-09-11 log
        # check), burying the ones that matter. The primary and a manual
        # finalize keep the WARNING: there it is one line a morning and
        # precedes the "did NOT send" ERROR + the fail heartbeat.
        (logger.info if catchup else logger.warning)(
            "Review window not yet elapsed for issue %s (reply recorded: %s); "
            "skipping send (a later timer tick retries; --finalize --force "
            "sends now)", issue.run_date, has_reply,
        )
        return -1

    # Silence ships what the editor assembled, never what the stub fallback
    # did: with the deadline passed and no reply at all, an edition no editor
    # chose or wrote is held for the maintainer instead of going to every
    # subscriber (2026-11-11). Any reply releases it the ordinary way (it is
    # no longer a silent morning: an approval sends as assembled, an edit
    # goes to the editor); so do the operator's explicit sends, ``force`` here
    # and the panel's send_all, which never reaches this function. Without a
    # REVIEW_EMAIL there is nobody to hold it for, so it sends after the
    # window as send_preview said it would.
    if (not has_reply and not force and config.REVIEW_EMAIL
            and stub_assembled(issue.ops_notes)):
        return await _hold_unreviewed_stub(session, issue, client=client, dry_run=dry_run)

    # Every pending reply is a bare "looks good": send as assembled, with no
    # editor pass (see _APPROVALS). One reply that says anything more and
    # they all go to the editor together, as before.
    approved = bool(comments) and all(_is_bare_approval(c.body) for c in comments)

    if comments and not dry_run and not approved:
        # One placer of items at a time: a pipeline run (a panel preview or
        # test run, a manual CLI run) reads its candidate pool long before it
        # writes, so a revise placing a story meanwhile could have that
        # story re-pointed at the run's husk and ship without it. Wait the
        # run out — the next tick retries; the 10:00 primary reports a miss
        # if it is still going (2026-11-07 review of ITEM-3).
        from ai_news.pipeline.run import try_lock_pipeline

        if not await try_lock_pipeline(session):
            logger.warning(
                "A pipeline run is in progress; the revise of issue %s waits for "
                "it (a later tick retries)", issue.run_date,
            )
            return -1

    provider = provider or get_provider()
    revise_note: str | None = None
    revise_warnings: list[str] = []
    ack_comments = comments  # the replies the post-send ack answers
    if comments and dry_run:
        # A dry run must not spend the (web_search-using) revise call, and must
        # not consume the reply — the comments stay pending so the real finalize
        # applies them. The dry-run send below renders the issue as it stands.
        logger.info(
            "[dry-run] %d pending comment(s) for issue %s would be applied by the "
            "revise pass; sending the as-is issue in dry-run",
            len(comments), issue.run_date,
        )
    elif approved:
        logger.info(
            "Finalizing issue %s: %d bare approval reply/replies — sending as "
            "assembled, no revise", issue.run_date, len(comments),
        )
        # A revise an earlier pass applied and committed but never sent (a
        # 0/N) ships now too, and its note and replies still lead the ack.
        earlier = await _applied_review_comments(session, issue)
        _mark_replies_applied(issue, comments)
        if earlier:
            ack_comments = [*earlier, *comments]
            revise_note = issue.revise_note
        else:
            # Recorded on the issue like an editor's note: the retro export
            # shows the edition went out on an approval, unedited.
            issue.revise_note = revise_note = _APPROVAL_NOTE
        await session.flush()
    elif comments:
        logger.info("Finalizing issue %s with %d review comment(s)", issue.run_date, len(comments))
        # Fingerprint the ledger BEFORE the pass so the note email can report
        # what this revise actually did — see _send_revise_note's reconciliation.
        notes_before = _notes_fingerprint(issue.ops_notes)
        result = await apply_feedback(session, issue, provider, comments)
        # Cost ledger: the revise pass (and any researchers it spawned) spent
        # tokens whether or not it could be applied — record them either way.
        # (A successful revise is committed below, rows included; a failed one
        # is held and committed by the caller.)
        from ai_news.llm.usage import flush_llm_usage

        await flush_llm_usage(session, provider)
        if result.failed:
            # Don't silently ship the un-revised digest — that would lose the
            # reviewer's edits. Hold the send (issue stays IN_REVIEW, comments
            # stay pending so a re-run retries) and alert the maintainer — but
            # only ONCE per held state, so a deterministically-failing reply
            # doesn't email on every scheduled finalize (record_reply clears the
            # marker, so a fresh reply gets a fresh alert).
            if issue.revise_alert_sent_at is None:
                # A reply recorded while this revise ran isn't in its
                # snapshot, and record_reply's latch reset landed BEFORE this
                # set, so setting it would hold that reply unread until the
                # next 10:00 primary (2026-11-07 audit, ISSUE-4). Leave the
                # latch armed then: the next tick retries with every reply
                # (at worst one more alert, if that fails too). Read before
                # the alert, which tells the reviewer which of the two it is.
                retries_itself = not dry_run and await _replied_since(session, issue, comments)
                await _alert_revise_failure(
                    issue, result, client=client, dry_run=dry_run,
                    retries_itself=retries_itself,
                )
                if not dry_run and not retries_itself:
                    issue.revise_alert_sent_at = _utcnow()
                    await session.flush()
                logger.warning(
                    "Held issue %s: couldn't apply the reviewer's reply; maintainer "
                    "alerted (re-run --finalize to retry)", issue.run_date,
                )
            else:
                logger.warning(
                    "Held issue %s again: still can't apply the reply (alerted %s); "
                    "not re-alerting", issue.run_date, issue.revise_alert_sent_at,
                )
            return -2
        revise_note = (result.note or "").strip() or None
        revise_warnings = _new_ops_notes(notes_before, issue.ops_notes)
    else:
        # Processed review comments on an IN_REVIEW issue mean an earlier pass
        # revised and committed, then didn't send (a 0/N, a crash, or another
        # finalize that took the lock between its commit and its broadcast).
        # This pass ships that revise, so it owes the reviewer that pass's ack.
        ack_comments = await _applied_review_comments(session, issue)
        if ack_comments:
            revise_note = issue.revise_note
            logger.info(
                "Finalizing issue %s: sending the revise an earlier pass applied "
                "(%d reply/replies)", issue.run_date, len(ack_comments),
            )
        else:
            logger.info("Finalizing issue %s with no review comments — sending as assembled", issue.run_date)

    # The send hold (audio/hold.py; docs/audio.md "The send hold"): with
    # AUDIO_SEND_HOLD_MINUTES set, the broadcast waits, at most that long, for
    # the audio tick to build this edition's episode, so the email and the
    # episode come out together (the maintainer's ask, 2026-11-23). The edition
    # is final here: replies applied, nothing left but the broadcast. Never
    # for a forced finalize or a dry run; and a fault anywhere in it is no
    # hold, never a stopped send.
    holding = may_hold and not (dry_run or force) and _hold_wanted(issue)

    if (comments or holding) and not dry_run:
        # Commit the accepted replies (an applied revise, or an approval's
        # stamps) BEFORE the broadcast (2026-11-07 audit, ISSUE-2): a 0/N send
        # raises, and rolling back with it used
        # to undo the revise and its llm_usage rows, so every catch-up tick
        # re-ran the ~11-min editorial call until Mailgun recovered — and
        # none of that spend was recorded. Committed, the comments are
        # processed and the retry sends the revised edition as it stands.
        # A hold commits too: its wait must not keep a transaction, and the
        # send lock with it, open for minutes.
        await session.commit()
        # Begun (or resumed) only now, so the edition the audio builds is
        # the committed one. None means send now (audio_hold.start says why).
        hold = audio_hold.start(issue.id) if holding else None
        if hold:
            why = await audio_hold.wait(hold)
            logger.info("Send hold for issue %s ended (%s); sending", issue.run_date, why)
        # The commit released the send lock; take it again for the
        # broadcast. A finalize that got in between will send this
        # edition, ack included (the branch above), so leave it.
        if not await try_lock_issue_for_send(session, issue):
            logger.warning(
                "Issue %s: another finalize took the send lock and will send it",
                issue.run_date,
            )
            return 0
        if hold:
            # Re-read under the lock: a hold makes the gap minutes long, and
            # in it the panel's send_all or another finalize may have sent or
            # revised this edition. send_issue's compare-and-set already stops
            # a second broadcast; this also sends what is in the row now.
            await refresh_issue_columns(session, issue)
            if issue.status != IssueStatus.IN_REVIEW:
                logger.info("Issue %s left review while its send waited (status=%s); "
                            "not sending", issue.run_date, issue.status)
                return 0
            if issue.revise_alert_sent_at is not None:
                # Latched as held by another pass while this one waited (a
                # reply its revise couldn't apply: the maintainer has been
                # told "held"). The latch is clear when a pass reaches its hold
                # (its revise or approval cleared it; with no replies none was
                # set), so a set one is another's, and not ours to send.
                logger.info("Issue %s was held by another pass while its send waited; "
                            "not sending", issue.run_date)
                return 0

    if not dry_run:
        # Whoever sends acks every reply applied to this edition, read here,
        # under the send lock, just before the broadcast (as send_owed_ack does
        # for send_all): a revise another pass applied and never sent (a 0/N,
        # a kill, a lock lost to another finalize) is answered by whichever
        # pass broadcasts it, never by a snapshot of who applied what.
        ack_comments = await _applied_review_comments(session, issue)
        revise_note = issue.revise_note
    sent = await send_issue(session, issue, client=client, dry_run=dry_run)
    if not dry_run and issue.status == IssueStatus.SENT:
        # The emails are out: make SENT durable NOW, before the late-reply
        # check, author notes (an LLM call), the ack email and the anomaly
        # drain (2026-11-07 audit, ISSUE-5). Each of those is best-effort, but
        # a crash or a failed commit after them used to roll the SENT stamp
        # back, and the next tick re-broadcast to everyone. This also releases
        # the row lock send_issue's claim took, so a concurrent claimant stops
        # waiting and finds the issue SENT.
        await session.commit()
    # A reply recorded DURING this finalize (the revise pass + send run for
    # minutes) missed the comments snapshot above and, with the issue now
    # SENT, will never be applied by any later tick — the same silent-swallow
    # as a post-send reply, one street earlier. Tell the reviewer, as the
    # webhook's post-commit check (notify_if_reply_unapplied) does for a reply
    # that arrives after the send. Best-effort;
    # the digest already shipped. (A dry run is excluded: it deliberately
    # leaves ALL comments pending for the real finalize, not just late ones.)
    if sent > 0 and not dry_run:
        await notify_unapplied_replies(session, issue, client=client, when="mid-finalize")
    # Author thank-you notes: draft + ask for approval only after the digest
    # is genuinely out (never about an edition a reviewer might still change).
    # SAVEPOINT-guarded and best-effort like every post-send extra — the
    # digest already shipped, so a failure here can only ever cost the notes.
    if sent > 0 and not dry_run and config.author_notes_enabled():
        try:
            async with session.begin_nested():
                from ai_news.pipeline.author_notes import propose_author_notes

                await propose_author_notes(session, issue, provider, client=client)
            # The discovery call ran after this function's earlier ledger
            # flush, and finalize is one process per invocation — flush again
            # or its spend dies with the process.
            from ai_news.llm.usage import flush_llm_usage

            await flush_llm_usage(session, provider)
        except Exception:
            logger.exception(
                "Author-notes step failed for issue %s; digest already sent",
                issue.run_date,
            )
    # comments ⊇ revise_note here: the note only exists when comments did.
    if sent > 0 and ack_comments and not dry_run:
        # Forward the revise pass's message to the reviewer ("couldn't source
        # X", "Y already ran on <date>"). It used to go only to the logs — the
        # 2026-07-12 review: two asked-for stories were skipped and the
        # maintainer only found out by diffing the sent digest against their
        # reply. The ack also echoes the reply AS THE EDITOR RECEIVED it:
        # inbound-mail quote-stripping can silently eat instructions
        # (2026-07-22 — two of seven requests lost upstream of the model), and
        # the echo makes that visible the same morning. Best-effort, and only
        # after a real send (a held/failed send already has its own alert).
        await _send_revise_note(
            issue, revise_note, comments=[c.body or "" for c in ack_comments],
            warnings=revise_warnings, client=client,
        )
    # Fourth sweep: anomalies noted by the send path itself — the card-row
    # sweep failing under its SAVEPOINT in send_issue, a mid-finalize
    # late-reply or author-notes failure. The last drain above is inside
    # apply_feedback, BEFORE the send, and run.py's post-send sweep has no
    # counterpart here: on the finalize path (how the morning edition
    # actually ships) such a note died with the process, or was picked up
    # by the NEXT issue's pre-revise drain in a multi-issue catch-up and
    # attributed to the wrong edition (#647 review). Drained on a dry run
    # too, so a rehearsal's noise never leaks into the next run's ledger.
    send_notes = drain_anomalies()
    if send_notes:
        issue.ops_notes = merge_notes(issue.ops_notes, send_notes)
        await session.flush()
    return sent


def _hold_wanted(issue: Issue) -> bool:
    """Might this edition's send be held for its episode? Only with the
    setting above 0 (at 0 the send is exactly as it was), only today's
    edition (an older one still in review, a held one sent late, never: it
    may already have waited behind today's hold, and it is late enough), and
    never one with nothing to read aloud, which gets no episode. Writes
    nothing; ``audio_hold.start`` decides the rest. Never raises."""
    try:
        return (config.AUDIO_SEND_HOLD_MINUTES > 0
                and issue.run_date == config.editorial_today()
                and bool(issue.item_count or _issue_quick_takes(issue)))
    except Exception:  # noqa: BLE001: the email never waits on a fault here
        logger.exception("Send hold for issue %s: none (its check failed)", issue.run_date)
        return False


async def _replied_since(
    session: AsyncSession, issue: Issue, snapshot: list[ReviewComment]
) -> bool:
    """Is there a pending review reply that ``snapshot`` (a finalize pass's
    comments, read before its revise) didn't include?"""
    seen = [c.id for c in snapshot]
    stmt = select(func.count()).select_from(ReviewComment).where(
        ReviewComment.issue_id == issue.id,
        ReviewComment.processed.is_(False),
        ReviewComment.kind == str(ReviewCommentKind.REVIEW),
    )
    if seen:
        stmt = stmt.where(ReviewComment.id.not_in(seen))
    return (await session.execute(stmt)).scalar_one() > 0


async def _applied_review_comments(session: AsyncSession, issue: Issue) -> list[ReviewComment]:
    """The review replies an earlier pass applied (``processed``), oldest first.

    On an issue still IN_REVIEW they mean that pass revised and committed but
    didn't broadcast, so whoever ships the issue owes its ack (invariant 0 of
    the ReviewComment machine: ``_mark_replies_applied`` is their only writer).
    """
    return (
        await session.execute(
            select(ReviewComment)
            .where(
                ReviewComment.issue_id == issue.id,
                ReviewComment.processed.is_(True),
                ReviewComment.kind == str(ReviewCommentKind.REVIEW),
            )
            .order_by(ReviewComment.created_at)
        )
    ).scalars().all()


async def notify_unapplied_replies(
    session: AsyncSession, issue: Issue, *, client=None, when: str,
) -> None:
    """After a broadcast: tell the reviewer if any review reply on ``issue``
    is still unprocessed, i.e. it shipped without being applied.

    Finalize calls it for a reply recorded mid-pass (it missed the comments
    snapshot); the panel's ``send_all`` for replies pending when it sent (the
    manual rescue ships them unapplied) or recorded during its broadcast —
    with the issue now SENT no later tick applies them, and the webhook's own
    post-commit check read IN_REVIEW. ``when="send_all"`` (the panel) gets the
    sent-from-the-panel wording; anything else the arrived-late one. The
    notice quotes the replies. Best-effort: the digest already shipped.
    """
    try:
        missed = (
            await session.execute(
                select(ReviewComment.body)
                .where(
                    ReviewComment.issue_id == issue.id,
                    ReviewComment.processed.is_(False),
                    ReviewComment.kind == str(ReviewCommentKind.REVIEW),
                )
                .order_by(ReviewComment.created_at)
            )
        ).scalars().all()
        if missed:
            logger.warning(
                "%d reply/replies to issue %s were NOT applied (%s); notifying "
                "the reviewer", len(missed), issue.run_date, when,
            )
            await _notify_late_reply(
                issue, client=client, replies=[b or "" for b in missed],
                # The panel's rescue ships whatever was queued: those replies
                # did not arrive late, and the notice must not say they did.
                sent_from_panel=when == "send_all",
            )
    except Exception:
        logger.exception(
            "Unapplied-reply check (%s) failed for issue %s; digest already sent",
            when, issue.run_date,
        )


async def send_owed_ack(session: AsyncSession, issue: Issue, *, client=None) -> bool:
    """Send the ack for a revise an earlier pass applied, after a broadcast
    that shipped it from outside ``finalize_issue`` — the panel's send_all,
    which can win the send lock between a finalize's post-revise commit and
    its re-take (2026-11-07 audit, ISSUE-2 residual: that send shipped the
    revise with no ack). Call it only for a broadcast that moved the issue
    from IN_REVIEW to SENT: every such transition happens once (the claim),
    so the ack does too. Best-effort, like the finalize ack. True if sent.
    """
    comments = await _applied_review_comments(session, issue)
    if not comments:
        return False
    await _send_revise_note(
        issue, issue.revise_note, comments=[c.body or "" for c in comments],
        client=client,
    )
    return True


async def _send_revise_note(
    issue: Issue, note: str | None, *, comments: list[str] | None = None,
    warnings: list[str] | None = None, client=None
) -> None:
    """Email the revise pass's reviewer-facing note after the digest ships,
    plus the reply text exactly as the editor received it.

    The echo is the tripwire for upstream mangling: on 2026-07-22 Mailgun's
    quote-stripping deleted two of seven reply requests before they reached the
    pipeline, and the editor's honest "all five applied" note read as the model
    ignoring the other two. With the received text in the ack, a truncated
    reply is visible the morning it happens.

    ``warnings`` is the second tripwire, for mangling on the way OUT — the
    anomalies this revise pass raised (``_new_ops_notes``). The note is the
    model's own account, written into the same JSON blob BEFORE Python validates
    and places anything, so on 2026-09-03 it read "Dean Ball's essay added as a
    story" for a story the parser had dropped as an unknown item id: the ledger
    knew, but its only surfaces were this issue's preview (sent hours earlier)
    and the revise prompt. Carrying the ledger's version of events alongside the
    editor's means the note can never be the only account the reviewer gets.

    Best-effort: a failed note email is logged, never raised (the digest is
    already out; this is transparency, not delivery-critical).
    """
    from integuide.email import MailgunClient

    if not config.REVIEW_EMAIL:
        logger.info("Revise note for %s (no REVIEW_EMAIL configured): %s",
                    issue.run_date, note)
        return
    client = client or MailgunClient()
    approved = note == _APPROVAL_NOTE
    note_block = (
        "A note from the editor pass about your requests:\n\n" + note
        if note else
        "The editor pass left no note about your requests."
    )
    parts = [
        # An approval (finalize_issue's fast path) changed nothing, and no
        # editor read it: say that, not "applied".
        f"Your approval of the {issue.run_date} digest was received and the "
        "digest has been sent as assembled: no editor pass ran, so nothing "
        "was changed."
        if approved else
        f"Your reply to the {issue.run_date} digest was applied and the "
        f"digest has been sent. {note_block}",
    ]
    flagged = [w.strip() for w in (warnings or []) if w.strip()]
    if flagged:
        # Deliberately ABOVE the reply echo and worded as a contradiction check:
        # the reviewer must not have to diff the sent digest against their own
        # email to discover that a request didn't land (the 2026-07-12 review,
        # re-learned on 2026-09-03 when the note claimed a dropped story shipped).
        parts.append(
            "⚠ What the pipeline recorded while applying your reply — the note "
            "above is the editor's own account, this is the machinery's. Where "
            "they disagree, trust this list:\n\n"
            + "\n".join(f"- {w}" for w in flagged)
            # The "a story is missing" sentence ONLY when a story actually went
            # missing. _new_ops_notes reports every anomaly the pass raised — a
            # model failover, an unfetchable tweet — and telling the reviewer a
            # story was dropped on a morning when none was is the same class of
            # false claim this block exists to stop.
            + ("\n\nA dropped story is NOT in today's edition, whatever the "
               "note says." if any(w.startswith("revise:") for w in flagged) else "")
            # Only promise the retro channel when the marker below will actually
            # carry it — an issue that never previewed has no token, and this
            # block must not be one more thing telling the reviewer something
            # happened that didn't.
            + ("\n\nReply to this email and it goes to the weekly retro."
               if issue.review_token else "")
        )
    received = [c.strip() for c in (comments or []) if c.strip()]
    if received:
        parts.append(
            (
                "For the record, your reply as it reached the pipeline, where "
                "it read as an approval and nothing more (if you also asked "
                "for a change and it isn't shown here, it was lost on the way "
                "in — email quote-stripping can truncate replies):\n\n"
                if approved else
                "For the record, your reply as it reached the editor (if "
                "something you asked for isn't addressed above, check whether it "
                "survived to here — email quote-stripping can truncate replies):\n\n"
            )
            + "\n\n---\n\n".join(received)
        )
    retro_open = bool(issue.review_token)
    if not retro_open:
        # A hand-run finalize on an issue that never previewed: no token, so
        # no retro marker to promise. Keep the old closing line rather than
        # ending the ack abruptly.
        parts.append(
            "(Informational only — nothing is held. Reply to tomorrow morning's "
            "preview email for a change to tomorrow's edition.)"
        )
    if retro_open:
        parts.append(
        "Reply to THIS email with any thoughts on how the edition turned out — "
        "what the editor got wrong, a section that keeps missing, a source we "
        "should be reading. Replies here change nothing today (this edition has "
        "shipped): they are collected and read by the weekly editorial retro, "
        "which turns recurring feedback into permanent prompt, source and config "
        "changes via a PR. For a change to TOMORROW's edition, reply to tomorrow "
        "morning's preview email instead. One exception: a reply here that "
        "begins \"Correction:\" corrects THIS edition's archive copy (the web "
        "page, the feed and what AI assistants are given; nothing is re-sent)."
        )
    body = "\n\n".join(parts)
    if await send_checked(
        client, to=config.REVIEW_EMAIL,
        # The ai-retro# marker is what routes a reply to the retro channel
        # (server/review_routes._RETRO_TOKEN_RE) — a DIFFERENT prefix from the
        # preview's ai-news#, so a reply here can never be mistaken for pending
        # edits to an edition. Same per-issue token: it is the channel's
        # credential, and it already reaches this address on the preview.
        # (No token — a hand-run finalize on an issue that never previewed —
        # simply means no retro marker: the note still goes out, a reply to it
        # just lands as an ordinary contact message.)
        subject=(
            f"[AI News review] Editor's note on the {issue.run_date} digest"
            + (f" [ai-retro#{issue.review_token}]" if issue.review_token else "")
        ),
        text=body,
        what=f"revise note for {issue.run_date}",
    ):
        logger.info("Forwarded revise note for %s to %s", issue.run_date,
                    mask_email(config.REVIEW_EMAIL))


# What the held-revise alert quotes from outside this module. Each is pinned to
# its source by tests/test_review_maintainer_loop.py: the primary finalize
# timer and the catch-up ticks (deploy/systemd/ainews-finalize*.timer) and the
# ops panel's broadcast button (server/static/admin.html).
_PRIMARY_FINALIZE_LOCAL = "10:00"
_CATCHUP_TICKS_LOCAL = "every minute from 07:00 to 10:00 Sydney, then every 5 minutes to 15:55"
# The catch-up timer's last tick of the day (10..15:00/5 ends at 15:55):
# _review_deadline never extends a reply's grace past it.
_LAST_CATCHUP_TICK_LOCAL = "15:55"
_PANEL_SEND_ALL_LABEL = "Send latest to ALL subscribers"


# How a hold nobody answers ends, in the words both hold alerts use
# (``expire_superseded_hold``).
_EXPIRY_SENTENCE = (
    "The hold ends by itself when a later edition goes out: this one then "
    "expires unsent, its stories go back to the candidate pool for the "
    "editions after it, and you get one email saying so."
)


def _minutes(n: int) -> str:
    return f"{n} minute{'' if n == 1 else 's'}"


def _reply_due() -> str:
    """When a reply to a held edition makes its next pass due (the pass then
    runs on the first send tick at or after that): ``_review_deadline``."""
    grace = config.REVIEW_REPLY_GRACE_MINUTES
    return (
        f"within {_minutes(grace)} of your reply" if grace > 0
        else "as soon as your reply arrives" if grace == 0
        else "once the review deadline has passed"
    )


def _panel_send_all_steps(issue: Issue) -> str:
    """How to broadcast ``issue`` as it stands from the ops panel, with the
    caution that the button sends the NEWEST edition day's edition."""
    return (
        f"{config.APP_BASE_URL}/admin, then \"{_PANEL_SEND_ALL_LABEL}\" (needs "
        "the admin token). That button sends the newest edition, which is "
        "this one only until a newer day's edition has been assembled. Its "
        f"confirm names the date it will send: go ahead only if it says "
        f"{issue.run_date}; any other date is a different edition, so cancel."
    )


async def _alert_revise_failure(
    issue: Issue, result: ReviseResult, *, client=None, dry_run: bool = False,
    retries_itself: bool = False,
) -> None:
    """Email the maintainer that their reply couldn't be applied (the digest is held).

    The reviewer's edits are at stake, so a parse failure must be SURFACED, not
    swallowed by sending the unchanged issue. Best-effort: a failed alert is
    logged, never raised (it must not crash the finalize run).

    Read on a phone, so the body is decision-first and every recovery is one
    he can do from there; it used to offer a shell command and a bare
    ``/admin`` path. Each sentence states a code path:

    1. *Reply again*: ``record_reply`` clears ``revise_alert_sent_at``, so the
       ticks stop skipping the issue, and ``_review_deadline`` makes the retry
       DUE no later than that reply + ``REVIEW_REPLY_GRACE_MINUTES``. Due is
       not run: the retry runs on the first tick at or after that instant,
       up to a minute later before 10:00 and up to five after. The sentence
       promises the due time and names the tick; until 2026-11-11 it promised
       the retry itself "at most N minutes after your reply".
    2. *Do nothing*: ``finalize_due_reviews`` skips a held issue on every
       catch-up tick; only the primary (non-catch-up) finalize retries, and a
       second failure finds the latch set and sends no alert.
       ``retries_itself`` is the other case (a reply landed while the failing
       revise ran, so the latch was left armed and the next tick retries).
    3. *Send without the edits*: the panel's ``send_all`` broadcasts the live
       review as it stands and then mails the unapplied-reply notice. Its
       target is the NEWEST edition day's edition (``admin._broadcast_candidate``),
       which is the held one only until a newer day's edition is assembled,
       so the sentence says that and points at the date the button's confirm
       names (``sendAllConfirm`` in admin.html). Until 2026-11-11 it said the
       button sends "it": followed after the next morning's preview, that
       shipped the next edition early and left this one held.
    """
    from integuide.email import MailgunClient

    if not config.REVIEW_EMAIL:
        logger.warning(
            "Revise failed for issue %s and no REVIEW_EMAIL configured — digest held, "
            "no alert could be sent", issue.run_date,
        )
        return
    # The edition's token, so a reply to this alert lands on THIS edition: by
    # the tokenless fallback it would land on the newest one in review, which
    # is another day's once a later preview has gone out.
    subject = (f"[AI News review] Couldn't apply your reply — {issue.run_date} digest "
               f"HELD{_reply_token_marker(issue)}")
    where = "this email or the preview" if issue.review_token else "the preview email"
    due = _reply_due()
    ticks = f"(send ticks run {_CATCHUP_TICKS_LOCAL})"
    panel_send = _panel_send_all_steps(issue)
    if retries_itself:
        waiting = (
            " A send of this edition was already waiting for its podcast "
            "episode, though, so it may go out first without these replies: "
            "if it does, you'll be told they weren't applied."
        ) if audio_hold.begun(issue.id) else ""
        steps = [
            "A newer reply of yours arrived while this attempt was running, so "
            f"it retries by itself on the next send tick, with every queued "
            f"reply {ticks}. You don't need to do anything. If that attempt "
            f"fails too you get one more alert like this one.{waiting}",
            f"To send it WITHOUT your edits instead: {panel_send} Your queued "
            "replies are kept on record but not applied.",
        ]
    else:
        steps = [
            f"1. To retry now: reply again, to {where} (any text). The "
            f"retry is due {due} and runs on the next send tick after that, "
            f"with every queued reply together {ticks}. It takes as long as "
            "a normal edit does before the send.",
            "2. If you do nothing: nothing more is tried until the next "
            f"{_PRIMARY_FINALIZE_LOCAL} Sydney finalize, which retries once a "
            "day. If that fails too the digest stays held, and no second alert "
            f"is sent. {_EXPIRY_SENTENCE}",
            f"3. To send it WITHOUT your edits: {panel_send} Your queued reply "
            "is kept on record but not applied.",
        ]
    failed = (
        "the editor pass failed twice: it was retried once straight away"
        if result.attempts > 1 else "the editor pass failed"
    )
    body = "\n\n".join([
        f"HELD: the {issue.run_date} digest has NOT been sent. Your reply "
        f"couldn't be applied ({failed}); your edits are still queued.",
        *steps,
        f"Technical reason: {result.note or 'the revision step failed'}",
    ])
    if dry_run:
        logger.info("[dry-run] would alert %s that revise failed for %s",
                    mask_email(config.REVIEW_EMAIL), issue.run_date)
        return
    client = client or MailgunClient()
    # The hold already happened; the alert must not crash finalize, and must
    # not log a false "alerted" on a Mailgun API error (None return).
    if await send_checked(
        client, to=config.REVIEW_EMAIL, subject=subject, text=body,
        what=f"revise-failure alert for {issue.run_date}",
    ):
        logger.info("Alerted maintainer (%s) that revise failed for %s",
                    mask_email(config.REVIEW_EMAIL), issue.run_date)


async def _hold_unreviewed_stub(
    session: AsyncSession, issue: Issue, *, client=None, dry_run: bool = False,
) -> int:
    """Hold a stub-assembled edition nobody replied to; alert once. Returns
    -2 (held), or -1 when a reply landed as the hold was being decided.

    The latch is the held revise's, ``revise_alert_sent_at``, so everything
    that reads it treats the two holds alike: the catch-up ticks skip the
    issue (no alert and no work per tick), the primary finalize re-reads it
    once a day and its -2 fails the heartbeat, ``record_reply`` re-arms it and
    ``_mark_replies_applied`` clears it. What tells the holds apart is the
    queue: a failed revise always has its reply pending, and this hold never
    has one, because a reply clears the latch as it is recorded and from then
    on the morning is not silent (the Today card and the panel's finalize
    read it that way: docs/state-machines.md, "Held-revise latch").
    """
    if issue.revise_alert_sent_at is not None:
        logger.warning(
            "Held issue %s again: assembled by the fallback and still no reply "
            "(alerted %s); not re-alerting", issue.run_date, issue.revise_alert_sent_at,
        )
        return -2
    if not dry_run and await _replied_since(session, issue, []):
        # Recorded since this pass read "no reply" (ISSUE-4's shape): a latch
        # set now would hide it from every tick until the next primary.
        logger.info("Issue %s: a reply just arrived; the next tick takes it", issue.run_date)
        return -1
    await _alert_stub_hold(issue, client=client, dry_run=dry_run)
    if not dry_run:
        issue.revise_alert_sent_at = _utcnow()
        note_anomaly(
            "review",
            "assembled by the fallback and no reply arrived by the no-reply "
            "deadline, so the edition was held instead of sent (one alert sent)",
        )
        issue.ops_notes = merge_notes(issue.ops_notes, drain_anomalies())
        await session.flush()
    logger.warning(
        "Held issue %s: assembled by the deterministic fallback and no reply "
        "arrived; not sent on silence (a reply or the panel's send-to-all "
        "releases it)", issue.run_date,
    )
    return -2


async def _alert_stub_hold(issue: Issue, *, client=None, dry_run: bool = False) -> None:
    """Email the maintainer that a stub-assembled edition was held, not sent.

    The held-revise alert's twin (``_alert_revise_failure``): read on a phone,
    decision first, every recovery one he can do from there, and each
    sentence a code path. A reply to THIS email works too: its subject carries
    the preview's ``ai-news#`` token, so the reply lands on this edition (a
    tokenless reply falls back to the newest edition in review, which is the
    wrong one once a later preview is out). ``record_reply`` clears the latch;
    the next tick finds a reply, so the morning is no longer silent: a bare
    approval (``_APPROVALS``) sends as assembled, anything more goes to the
    editor. Best-effort: a failed alert is logged, never raised.
    """
    from integuide.email import MailgunClient

    if dry_run:
        logger.info("[dry-run] would alert %s that the stub-assembled %s edition is held",
                    mask_email(config.REVIEW_EMAIL), issue.run_date)
        return
    token = f" [ai-news#{issue.review_token}]" if issue.review_token else ""
    subject = (
        f"[AI News review] HELD: no editor wrote the {issue.run_date} digest "
        f"— reply to send it{token}"
    )
    where = "this email or the preview" if token else "the preview email"
    body = "\n\n".join([
        f"HELD: the {issue.run_date} digest has NOT been sent. The editor's "
        "assembly call failed this morning, so the automatic fallback put the "
        "edition together (the top-scoring candidates with their feed "
        "summaries as blurbs: no editor chose, ordered or wrote them), and no "
        "reply to its preview arrived. An edition like that is no longer sent "
        "on silence.",
        f"1. To send it as it stands: reply \"send it\" to {where}. The send "
        f"is due {_reply_due()} and goes out on the next send tick after "
        f"that, with no editor pass (send ticks run {_CATCHUP_TICKS_LOCAL}).",
        "2. To have it edited first: reply with what to change. The editor "
        "applies your reply and the result is sent, as on any morning.",
        f"3. From the ops panel: {_panel_send_all_steps(issue)} It goes out "
        "as it stands.",
        "4. If you do nothing: it stays held and is not sent. This is the "
        f"only alert. The {_PRIMARY_FINALIZE_LOCAL} Sydney finalize reports it "
        "unsent to the monitor, today and every day it stays held. Later "
        f"editions are assembled and sent as usual. {_EXPIRY_SENTENCE}",
    ])
    client = client or MailgunClient()
    if await send_checked(
        client, to=config.REVIEW_EMAIL, subject=subject, text=body,
        what=f"stub-hold alert for {issue.run_date}",
    ):
        logger.info("Alerted maintainer (%s) that the stub-assembled %s edition is held",
                    mask_email(config.REVIEW_EMAIL), issue.run_date)


@dataclasses.dataclass(frozen=True)
class ExpiredHold:
    """What ``expire_superseded_hold`` did, for the notice sent after its commit."""

    superseded_by: date     # the first later edition that was SENT
    titles: list[str]       # the stories it gave back to the pool, in order
    replies: list[str]      # review replies still queued on it, never applied


async def expire_superseded_hold(
    session: AsyncSession, issue: Issue, *, dry_run: bool = False,
) -> ExpiredHold | None:
    """End a hold nobody answered, once a newer edition has been SENT. Returns
    what it did, or None when the edition is not expired by this call.

    Until 2026-11-16 nothing ended a hold but a send (ISSUE-14 in
    docs/state-machines.md): a stub-assembled edition held while the
    maintainer was away stayed IN_REVIEW for good, every 10:00 primary
    re-read it and fail-pinged the heartbeat, and its stories stayed attached
    to it, out of every pool. The maintainer's decision: expire it once a
    later day's edition has gone out. That is the point at which the hold
    stops being a question for him. Sending it now would put an older edition
    in inboxes behind a newer one, and ``send_all`` already no longer targets
    it. While nothing newer is SENT the hold stands and the primary keeps
    reporting it: that red check is what tells him he owes an answer.

    Both holds on the latch expire alike (a failed revise with its reply
    queued, and the unreviewed stub): each is HELD and each is past sending.

    **The edition** becomes EXPIRED: terminal, never public, never sendable
    (``send_issue``'s claim refuses it). The row is kept, not deleted as a
    husk is: its ``review_token`` must keep routing a late reply to THIS
    edition (an unmatched token falls back to the newest edition in review,
    where "send it" would approve a different day), and its ``ops_notes`` and
    ``draft_snapshot`` are the record the panel and the retro export read.

    **Its stories** go back to the candidate pool with a fresh candidate
    window (``assemble.release_items(renew_window=True)``). The window is two
    days and the hold has used at least one of them, so freed on their old
    stamp they would be too old for the next assembly and lost without any
    editor seeing them, which for a stub edition means the top-scoring stories
    of a day that was never published. Freed this way the next editions'
    editor judges each one, and the usual rules decide: a piece since covered
    is retired as ``already_covered``, a dated one is passed over. Its cards,
    releases and ICYMI entries need nothing: their rows were never attached
    (only a SEND marks them), so they stayed candidates through the hold.

    **Its queued replies** (a failed revise's) stay unprocessed: the "late"
    state every unapplied reply ends in, exported to the retro.

    Race-safe against the three other writers of a held edition. A finalize
    or ``send_all`` in hand holds the per-issue send lock: skip, the next
    pass looks again. A reply re-arms the latch in its own transaction, so
    the status change is a compare-and-set on "still IN_REVIEW and still
    held": a reply that commits first leaves nothing to expire (the retry it
    asked for runs instead), and one that commits after finds the edition
    EXPIRED and is answered by the webhook's late-reply notice.

    The caller commits and then sends ``notify_hold_expired``: an email must
    never announce an expiry a failed commit rolled back
    (``finalize_due_reviews`` commits it on any session, as ``finalize_issue``
    commits a send).
    """
    if issue.status != IssueStatus.IN_REVIEW or issue.revise_alert_sent_at is None:
        return None
    newer = (
        await session.execute(
            select(func.min(Issue.run_date)).where(
                Issue.status == IssueStatus.SENT, Issue.run_date > issue.run_date,
            )
        )
    ).scalar()
    if newer is None:
        return None
    if dry_run:
        logger.info(
            "[dry-run] held issue %s would expire unsent: the %s edition has "
            "been sent since", issue.run_date, newer,
        )
        return None
    from ai_news.digest import refresh_issue_columns, try_lock_issue_for_send

    if not await try_lock_issue_for_send(session, issue):
        logger.info(
            "Held issue %s is superseded by %s, but another finalize or send "
            "has it in hand; the next pass looks again", issue.run_date, newer,
        )
        return None
    await session.flush()
    claim = await session.execute(
        update(Issue)
        .where(
            Issue.id == issue.id,
            Issue.status == IssueStatus.IN_REVIEW,
            Issue.revise_alert_sent_at.isnot(None),
        )
        .values(status=IssueStatus.EXPIRED)
        .execution_options(synchronize_session=False)
    )
    await refresh_issue_columns(session, issue)
    if claim.rowcount != 1:
        logger.info(
            "Held issue %s was released or sent as its expiry was decided "
            "(status=%s); left alone", issue.run_date, issue.status,
        )
        return None
    items = await release_items(session, issue, renew_window=True)
    replies = (
        await session.execute(
            select(ReviewComment.body)
            .where(
                ReviewComment.issue_id == issue.id,
                ReviewComment.processed.is_(False),
                ReviewComment.kind == str(ReviewCommentKind.REVIEW),
            )
            .order_by(ReviewComment.created_at)
        )
    ).scalars().all()
    unapplied = (
        f"; {len(replies)} queued {'reply was' if len(replies) == 1 else 'replies were'} "
        "not applied" if replies else ""
    )
    # Straight onto this edition, not through the run-scoped ledger: a drain
    # here would also file every note still pending for ANOTHER edition of
    # this pass on the expired row.
    issue.ops_notes = merge_notes(issue.ops_notes, [make_note(
        "review",
        f"held and not released; expired unsent once the {newer} edition had "
        f"gone out, and its {len(items)} stor{'y' if len(items) == 1 else 'ies'} "
        f"went back to the candidate pool with a fresh window{unapplied}",
    )])
    await session.flush()
    logger.warning(
        "Expired held issue %s unsent: the %s edition has been sent since. "
        "%d item(s) returned to the candidate pool, %d queued reply/replies "
        "not applied", issue.run_date, newer, len(items), len(replies),
    )
    return ExpiredHold(
        superseded_by=newer,
        titles=[(it.title or it.url or "").strip() for it in items],
        replies=[b or "" for b in replies],
    )


async def notify_hold_expired(issue: Issue, expired: ExpiredHold, *, client=None) -> None:
    """Email the maintainer that a held edition expired unsent: the one trace
    in his inbox, closing the thread its HELD alert opened.

    Sent after the expiry's commit. Read on a phone, coming back from being
    away: what happened and that nothing is owed first, then what became of
    the stories (by headline, so one he cares about can be sent back in),
    then any reply of his that went unapplied. Each sentence is a code path:
    ``release_items(renew_window=True)`` and ``CANDIDATE_WINDOW_DAYS``; a
    link in a reply to a live preview reaches that morning's editor
    (``_reply_urls``); the retro export carries the replies; the primary's
    heartbeat reads only IN_REVIEW editions. The subject carries the
    edition's ``ai-news#`` token so a reply to THIS email lands on the expired
    edition and gets the not-applied notice, instead of falling back to the
    newest edition in review as an edit to a different day. Best-effort: a
    failed notice is logged, never raised (the expiry is committed, and the
    edition's ``ops_notes`` and the panel still say it happened).
    """
    from integuide.email import MailgunClient

    if not config.REVIEW_EMAIL:
        logger.warning(
            "Issue %s expired unsent and no REVIEW_EMAIL is configured; no "
            "notice could be sent", issue.run_date,
        )
        return
    token = f" [ai-news#{issue.review_token}]" if issue.review_token else ""
    subject = (
        f"[AI News review] EXPIRED: the {issue.run_date} digest was never sent{token}"
    )
    why = (
        "your reply to it couldn't be applied" if expired.replies
        else "the automatic fallback assembled it and no reply to its preview arrived"
    )
    parts = [
        f"EXPIRED: the {issue.run_date} digest was never sent and no longer "
        f"can be. It was held ({why}), nothing released it, and the "
        f"{expired.superseded_by} edition has now gone out, so the hold ended "
        "by itself. There is nothing you need to do.",
    ]
    n = len(expired.titles)
    if n:
        days = config.CANDIDATE_WINDOW_DAYS
        parts.append(
            f"Its {n} stor{'y is' if n == 1 else 'ies are'} back in the "
            f"candidate pool for the next {days} day{'' if days == 1 else 's'}, "
            "where the editor of each coming edition weighs "
            f"{'it' if n == 1 else 'them'} against that day's news. To make "
            "sure one runs, reply to a preview with its link.\n\n"
            + "\n".join(f"- {t}" for t in expired.titles)
        )
    if expired.replies:
        many = len(expired.replies) > 1
        parts.append(
            f"Your queued {'replies were' if many else 'reply was'} not applied "
            f"to anything. {'They are' if many else 'It is'} kept on record, "
            f"where the weekly editorial retro reads {'them' if many else 'it'}. "
            "As received:\n\n"
            + "\n\n---\n\n".join(r.strip() for r in expired.replies)
        )
    parts.append(
        f"The {_PRIMARY_FINALIZE_LOCAL} Sydney check no longer reports this "
        "edition unsent. A reply to this email, or to that edition's preview, "
        "is not applied to anything; you would get a notice saying so."
    )
    client = client or MailgunClient()
    if await send_checked(
        client, to=config.REVIEW_EMAIL, subject=subject, text="\n\n".join(parts),
        what=f"hold-expired notice for {issue.run_date}",
    ):
        logger.info("Told the maintainer (%s) that the held %s edition expired unsent",
                    mask_email(config.REVIEW_EMAIL), issue.run_date)


async def finalize_due_reviews(
    session: AsyncSession | None = None,
    *,
    provider: LLMProvider | None = None,
    client=None,
    dry_run: bool = False,
    force: bool = False,
    catchup: bool = False,
    may_hold: bool = True,
) -> list[dict]:
    """Finalize every in-review issue whose window has elapsed (or all, if forced).

    The send hold (``audio/hold.py``) is never used when ``may_hold`` is False
    (the panel's finalize), and only ever for today's edition
    (``_hold_wanted``), so a pass waits at most once.

    ``catchup`` marks a run of the dense catch-up timer (every minute through
    the review window, every 5 min after): the same pass, except that a reply's
    grace may run past the floor (``finalize_issue``) and that an
    issue already *held* (``revise_alert_sent_at`` set, maintainer alerted: a
    revise failure with its comments pending, or a stub-assembled edition
    nobody replied to) is skipped rather than retried, so a deterministically-failing
    reply doesn't burn a web_search-using revise call on every tick. A fresh
    reply clears the marker (``record_reply``) and re-arms the retry; the daily
    primary finalize retries regardless. A tick that finds the window not yet
    elapsed logs that at INFO rather than WARNING (``finalize_issue``) — it is
    the tick's expected idle state, not a signal.

    A pass that found NO edition to finalize (nothing in review, or on a
    catch-up tick only held editions) ends with
    ``corrections.apply_corrections``: pending "Correction:" replies on SENT
    editions are applied to their archive copy, inside
    ``corrections.PASS_BUDGET_S``. Send work comes first: this pass runs
    under the timers' shared flock, so while an edition is in review and not
    held (every pass has it to look at, and a reply can make its send due
    within minutes) the corrections wait, and a pass that did send leaves
    them to the next tick. That and the budget are what keep a correction to
    an old edition from delaying today's send or outlasting the 10:00
    primary's 300 s wait for the flock. Its outcomes are NOT in the
    list returned here, which callers read as "did a digest go out"
    (``run_daily``'s heartbeat, the panel's finalize summary), and a failure
    in it is logged, never raised.

    **A held edition a newer one has superseded expires here**, on every
    kind of pass but a forced or dry one (``expire_superseded_hold``): before
    the pass would retry or re-hold it, and again after a pass that itself
    sent the newer edition, so the primary that sends today's edition does
    not also report yesterday's hold as unsent. An expiry is in the results
    with ``"expired"`` set and ``sent_to`` 0: not a digest that went out and
    not one that is owed, so the heartbeat reads it as neither
    (``run_daily``), and the maintainer is emailed once, after the commit.
    ``force`` skips it: an operator forcing a finalize is asking for what is
    in review to be sent.

    Transaction note: an expiry is committed on ANY session, before its
    email. ``finalize_issue`` itself commits a successful revise
    before the broadcast and the SENT stamp right after it, on ANY session —
    a delivered edition must never be rolled back into a re-send, whoever owns
    the transaction (2026-11-07 audit, ISSUE-2/ISSUE-5). The no-session (cron)
    path also commits after each issue, for the post-send extras.
    """

    async def _run(s: AsyncSession, commit: bool) -> list[dict]:
        issues = (
            await s.execute(
                select(Issue)
                .where(Issue.status == IssueStatus.IN_REVIEW)
                .order_by(Issue.run_date, Issue.created_at)
            )
        ).scalars().all()
        out: list[dict] = []
        seen_dates: set = set()

        async def _expire(issue: Issue) -> dict | None:
            """Expire ``issue`` if it is a hold a newer edition superseded:
            commit, tell the maintainer, and return its result row."""
            if force or issue.revise_alert_sent_at is None:
                return None
            # An expiry must never cost a send. This runs before today's
            # edition is reached (run_date order), so an error here used to
            # be able to abort the pass on every tick. Under a SAVEPOINT: a
            # failure undoes the half-made expiry (never EXPIRED with its
            # stories still attached), the edition stays held, the primary
            # keeps reporting it, and the next pass tries again.
            from ai_news.digest import refresh_issue_columns

            try:
                async with s.begin_nested():
                    expired = await expire_superseded_hold(s, issue, dry_run=dry_run)
            except Exception:
                logger.exception(
                    "Expiring the superseded held issue %s failed; it stays "
                    "held and the next finalize pass tries again", issue.run_date,
                )
                # The rollback expired what the attempt touched; re-read the
                # row so the rest of the pass never lazy-loads it.
                await refresh_issue_columns(s, issue)
                return None
            if expired is None:
                return None
            # Durable before the email, whoever owns the session (as
            # finalize_issue commits a send on any session): the notice must
            # never announce an expiry that is then rolled back.
            await s.commit()
            await notify_hold_expired(issue, expired, client=client)
            return {
                "issue_id": str(issue.id),
                "run_date": issue.run_date.isoformat(),
                "status": str(issue.status),
                "sent_to": 0,
                "expired": f"superseded by the {expired.superseded_by} edition",
            }

        for issue in issues:
            # Two IN_REVIEW issues for the SAME run_date would mean two
            # digests in every inbox: send the first, hold the duplicate
            # loudly. Since 2026-11-07 ux_issues_live_run_date makes the pair
            # impossible from its 2026-06-14 floor on (ISSUE-9), so this only
            # guards the pre-floor rows the index doesn't cover (none are
            # IN_REVIEW in prod) — kept rather than trusted away (ISSUE-13).
            # (Different run_dates stay legitimate — a failed finalize followed
            # by the next day's preview is the documented two-in-review case.)
            if issue.run_date in seen_dates:
                logger.error(
                    "Refusing to send duplicate IN_REVIEW issue %s for run_date %s "
                    "— a double-send; resolve it manually (admin panel or DB)",
                    issue.id, issue.run_date,
                )
                out.append({
                    "issue_id": str(issue.id),
                    "run_date": issue.run_date.isoformat(),
                    "status": str(issue.status),
                    "sent_to": 0,
                    "skipped": "duplicate run_date",
                })
                continue
            seen_dates.add(issue.run_date)
            row = await _expire(issue)
            if row is not None:
                out.append(row)
                continue
            if catchup and issue.revise_alert_sent_at is not None:
                # Held state (maintainer already alerted). Not
                # re-listed in the results either — a catch-up tick treats a
                # held issue as "awaiting human/a fresh reply", not as its own
                # failure to re-report every few minutes.
                logger.info(
                    "Catch-up finalize: skipping held issue %s (maintainer "
                    "alerted %s; awaiting a fresh reply or manual action)",
                    issue.run_date, issue.revise_alert_sent_at,
                )
                continue
            sent = await finalize_issue(
                s, issue, provider=provider, client=client, dry_run=dry_run,
                force=force, catchup=catchup, may_hold=may_hold,
            )
            out.append({
                "issue_id": str(issue.id),
                "run_date": issue.run_date.isoformat(),
                "status": str(issue.status),
                "sent_to": sent,
            })
            if commit:
                await s.commit()
        if any(r["status"] == str(IssueStatus.SENT) for r in out):
            # This pass sent an edition (to nobody counts: it is SENT), which
            # may be the newer one a hold was
            # waiting on. Looked at before it was (run_date order), that hold
            # was skipped, retried or re-held; it has now ended, so its row
            # says so instead of reporting an unsent edition nobody owes.
            for issue in issues:
                row = await _expire(issue)
                if row is None:
                    continue
                out[:] = [r for r in out if r["issue_id"] != row["issue_id"]]
                out.append(row)
        return out

    from ai_news.pipeline import corrections

    # (A pass that only expired a hold has a result row too, so it leaves
    # corrections to the next tick, which is idle.)
    async def _corrections(s: AsyncSession | None, finalized: list[dict]) -> None:
        # Corrections to SENT editions ride a finalize pass, after it and
        # outside its results: those decide the heartbeat, and a correction is
        # never a digest that did or did not go out. A dry run spends nothing.
        # Only an IDLE pass carries them (see the docstring): ``finalized``
        # lists every edition this pass looked at, sent or not.
        if dry_run or finalized:
            return
        await corrections.apply_corrections_quietly(
            s, provider=provider, client=client, budget_s=corrections.PASS_BUDGET_S)

    if session is not None:
        out = await _run(session, commit=False)
        await _corrections(session, out)
        return out
    from ai_news.db import session_scope

    async with session_scope() as own:
        try:
            out = await _run(own, commit=True)
        except BaseException:
            # A pass that raised (an account rejection mid-revise, a bug)
            # skipped finalize_issue's own ledger flush, and its spend died
            # with the process (2026-11-07 audit, OPS-6). As run.py does: roll
            # the failed pass back, then land the ledger on its own commit.
            # Best-effort; the original exception always propagates.
            from ai_news.llm.usage import flush_llm_usage

            try:
                await own.rollback()
                if await flush_llm_usage(own, provider or get_provider()):
                    await own.commit()
            except BaseException:
                logger.exception("LLM usage flush after a failed finalize failed")
            raise
    # On its own session, after the finalize pass has committed and closed.
    await _corrections(None, out)
    return out


async def today_edition_sent(session: AsyncSession | None = None) -> bool:
    """Has today's edition (``config.editorial_today()``) already been SENT?

    The scheduled primary finalize's honesty check: a finalize that finds
    nothing IN_REVIEW used to ping the heartbeat green even when the preview run
    was still grinding through a slow scoring batch and today's digest hadn't
    gone out at all — exactly the silent day-slip of 2026-07-02. The primary
    finalize now counts "today's edition isn't out" as an unsent (fail) ping;
    the catch-up ticks, whose idle state is expected, don't use this.
    """

    async def _run(s: AsyncSession) -> bool:
        return (
            await s.execute(
                select(func.count())
                .select_from(Issue)
                .where(
                    Issue.run_date == config.editorial_today(),
                    Issue.status == IssueStatus.SENT,
                )
            )
        ).scalar_one() > 0

    if session is not None:
        return await _run(session)
    from ai_news.db import session_scope

    async with session_scope() as own:
        return await _run(own)
