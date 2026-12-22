"""The raw feed — the unfiltered counterpart of the curated digest.

A daily broadcast of **every AI-related item the pipeline ingested**, sent to
the separate ``raw`` mailing list (``Subscriber.list_key``) for readers who
plug the links into their own tooling. It rides the pipeline the digest
already runs — the relevance scorer scores every ingested item before the digest
filters at ``RELEVANCE_THRESHOLD``, so "at all AI-related" is just a lower
floor (``RAW_FEED_MIN_SCORE``) on that existing score — plus the scorer's
Quick-Take flag, which keeps an item in regardless of score (the scorer kept
it alive, so the raw list carries it; see ``relatedness_clause``). No
assembly, no review loop, no extra LLM calls.

Selection is watermark-based, not calendar-based: an item ships when it is
scored, unstamped (``Item.raw_feed_sent_at IS NULL``) and fetched within
``RAW_FEED_LOOKBACK_HOURS``. Stamping on send makes re-runs idempotent (a
second same-day run can only send items ingested since the first), and the
generous lookback means an item whose scoring group failed and retried a run
later still ships once instead of falling between two sends.

Failure honesty mirrors ``digest.send_issue``: a 0/N broadcast raises (nothing
stamped, so the next run retries the same items); partial delivery stamps —
with no per-recipient send log a retry would double-send the majority.
"""

from __future__ import annotations

import logging
import quopri
import re
from datetime import date, datetime, time, timedelta, timezone
from html import escape

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import config
from ai_news.digest import (
    _BODY_STYLE,
    _LINK_STYLE,
    _MUTED,
    _fmt_source,
    _href,
    suppress_if_undeliverable,
    unsubscribe_url,
)
from ai_news.models import Item, Subscriber, SubscriberList, SubscriberStatus
from ai_news.monitoring import delivery_failed
from ai_news.private_note import without_private_note
from integuide.privacy import mask_email
from ai_news.restore_hold import refuse_while_held

logger = logging.getLogger(__name__)

# Keep a raw-feed summary to one skimmable line — the full text is one click
# away, and some source summaries run to whole article bodies.
_SUMMARY_CHARS = 240

RAW_FEED_NOTE = (
    "This is the unfiltered raw feed: every new AI-related item from our "
    "sources, with no curation. The readable, curated daily digest lives at "
)

# The unsubscribe link sits in the top note as well as the footer, in both
# parts. The list was uncapped (~250 KB of HTML on a ~470-item day, 2026-11-11)
# and Gmail clips an HTML part at about 102 KB, so the footer — until then the
# only unsubscribe link in the body — was cut off for a Gmail reader, and a
# reader who can't find the link reports spam instead. The HTML part is now
# held under that size (``_rows_that_fit``); the top link stays, because the
# budget rests on a clip size Google does not publish.
UNSUBSCRIBE_LABEL = "Unsubscribe from the raw feed"

# The web copy of a send: ``GET /raw/<editorial date>`` (server/rawfeed_routes)
# shows everything that day's raw feed carried, and ``/raw`` the latest one.
# It stays up for WEB_DAYS, the reach of the JSON API (the raw feed is the
# recent firehose; the kept history is the curated archive), and the email
# says so beside its link. Raising it only keeps old links alive longer;
# lowering it breaks links already emailed.
WEB_PATH = "/raw"
WEB_DAYS = 7

# The list's one order: most relevant first, ties newest first. ``id`` is the
# last key so the email and its web copy number the same rows the same way.
_ORDER = (Item.relevance_score.desc(), Item.fetched_at.desc(), Item.id)


def web_url(run_date: date) -> str:
    """The address of ``run_date``'s raw feed on the web."""
    return f"{config.APP_BASE_URL}{WEB_PATH}/{run_date.isoformat()}"


def relatedness_clause():
    """The raw list's "at all AI-related" floor, as a SQLAlchemy condition.

    Shared by the email selection (``eligible_items``) and the public JSON API
    (``server/rawfeed_routes``) so the two faces of the raw feed can never
    drift apart. Score ≥ ``RAW_FEED_MIN_SCORE`` — OR scorer-flagged shortform
    (``Item.quick_take``) regardless of score: the scorer deliberately keeps
    flagged items alive below the digest bar, and "everything the pipeline
    kept" is the raw feed's promise. The flag is also set outside the scorer —
    the reply-link materializer (``review._materialize_reply_status_links``)
    and the tips step (a tipped tweet defaults to a card) both flag items they
    score/floor themselves — and the explicit not-NULL guard keeps the
    excludes-NEW-items invariant even if a future path flags an unscored item.
    """
    return or_(
        Item.relevance_score >= config.RAW_FEED_MIN_SCORE,
        and_(
            Item.relevance_score.isnot(None),
            Item.quick_take.is_(True),
        ),
    )


class RawFeedDeliveryError(RuntimeError):
    """Every delivery in a raw-feed broadcast failed; nothing was stamped.

    Raised so the caller logs it loudly and the items stay unstamped — the next
    scheduled run simply retries the same selection. The pipeline hook catches
    it (the raw feed must never abort the digest run).
    """


async def eligible_items(
    session: AsyncSession, *, now: datetime | None = None
) -> list[Item]:
    """The items the next raw-feed send would carry.

    At or above the AI-relatedness floor — or scorer-flagged as Quick-Take
    material, which rides regardless of score (see ``relatedness_clause``;
    either way NEW items are excluded: their score is NULL) — never sent in a
    previous raw feed, and fetched within the lookback
    window. Includes items the digest pipeline DROPPED — below the digest bar
    but still AI-related is exactly what this list is for. Ordered
    most-relevant-first, ties newest-first.
    """
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=config.RAW_FEED_LOOKBACK_HOURS)
    return (
        await session.execute(
            select(Item)
            .where(
                relatedness_clause(),
                Item.raw_feed_sent_at.is_(None),
                Item.fetched_at >= cutoff,
            )
            .options(selectinload(Item.source))
            .order_by(*_ORDER)
        )
    ).scalars().all()


def _day_start(day: date) -> datetime:
    """The instant an editorial (Sydney) day begins, in UTC."""
    return datetime.combine(day, time.min, tzinfo=config.EDITORIAL_TZ).astimezone(timezone.utc)


def _fetched_since(day: date):
    """Nothing sent on or after ``day`` was fetched before this: a send reaches
    back ``RAW_FEED_LOOKBACK_HOURS`` at most, and a re-entry only ever moves
    ``fetched_at`` later. It bounds the two reads below on the one indexed
    column (``raw_feed_sent_at`` has no index, and this is a public page)."""
    return Item.fetched_at >= _day_start(day) - timedelta(hours=config.RAW_FEED_LOOKBACK_HOURS)


async def sent_items(session: AsyncSession, run_date: date) -> list[Item]:
    """Everything the raw feed sent on ``run_date`` (an editorial date), in the
    email's order: the web copy of that day's email.

    Selected by the watermark alone, so it is what the email carried and not
    a fresh reading of the floor: a row the email cut for size was stamped
    with the rest (the "+N more" link carried it), an item re-scored since is
    still listed, and an item not yet sent never is. A second send the same
    day follows the first, so the first one's row numbers hold.
    """
    return (
        await session.execute(
            select(Item)
            .where(
                Item.raw_feed_sent_at >= _day_start(run_date),
                Item.raw_feed_sent_at < _day_start(run_date + timedelta(days=1)),
                _fetched_since(run_date),
            )
            .options(selectinload(Item.source))
            .order_by(Item.raw_feed_sent_at, *_ORDER)
        )
    ).scalars().all()


def web_window_start(today: date | None = None) -> date:
    """The oldest editorial date whose raw feed is still on the web."""
    return (today or config.editorial_today()) - timedelta(days=WEB_DAYS)


async def latest_sent_date(session: AsyncSession) -> date | None:
    """The editorial date of the newest raw feed still on the web, or None."""
    oldest = web_window_start()
    newest = (
        await session.execute(
            select(func.max(Item.raw_feed_sent_at)).where(
                Item.raw_feed_sent_at >= _day_start(oldest), _fetched_since(oldest)
            )
        )
    ).scalar_one_or_none()
    return config.editorial_today(newest) if newest else None


# arXiv's RSS summaries open with "arXiv:2610.04083v1 Announce Type: new
# Abstract: " — 97 of a week's raw-feed items (2026-10-07) spent their one
# summary line on it.
_ARXIV_PREAMBLE_RE = re.compile(r"^arXiv:\S+\s+Announce Type:\s*\S+\s+Abstract:\s*", re.IGNORECASE)
# An X post's own t.co links: bare redirects that say nothing in a headline.
_TCO_RE = re.compile(r"https?://t\.co/\w+")
# A scraped index row's call-to-action tail ("… もっと読む", "… Read more →").
# The Japanese phrases are never part of a headline; an English one only
# counts with its arrow — "Why You Should Read More" is a real title.
_CTA_TAIL_RE = re.compile(
    r"\s*(?:(?:もっと読む|続きを読む)\s*[→›»>]*|(?:read more|learn more|continue reading)\s*[→›»>]+)\s*$",
    re.IGNORECASE,
)


def display_title(item: Item) -> str:
    """The item's title as the raw feed shows it: an X post's t.co links and a
    scraped "Read more" tail removed (display only — the stored title, which
    the URL dedup and the scorer read, is untouched). Falls back to the stored
    title when cleaning would leave nothing."""
    raw = item.title or ""
    cleaned = _CTA_TAIL_RE.sub("", " ".join(_TCO_RE.sub(" ", raw).split())).strip()
    return cleaned or raw


def _summary_snippet(item: Item) -> str:
    """One line of the item's summary (arXiv's preamble dropped),
    word-truncated with an ellipsis. A tip's private note never shows."""
    s = _ARXIV_PREAMBLE_RE.sub("", " ".join(without_private_note(item.summary).split()))
    if len(s) <= _SUMMARY_CHARS:
        return s
    return s[:_SUMMARY_CHARS].rsplit(" ", 1)[0] + "…"


# A snippet earns its line only by saying more than the headline above it. An
# X post's title is its own opening text (cut at 200 chars) and its summary is
# the whole post, so 226 of one day's 234 X posts printed the same text twice
# (2026-11-11) — about a fifth of an email already far over Gmail's clip size.
# The rule never hides text: a snippet that says nothing new is dropped, and
# one that runs on from the title (a post over 200 chars, a LessWrong take, a
# summary that opens with its own headline) prints only what the title did not
# say, after a "…". (The first cut dropped any run-on under 60 characters,
# which lost the ending of every 201-240 character post.)
def _snippet_under(item: Item, title: str) -> str:
    """The summary line to print under ``title`` in the email: "" when there
    is none or it only repeats the headline; the continuation alone when it
    opens with the headline's text; else the snippet whole. The MCP tool's
    readable text uses it too; the JSON API keeps the plain
    ``_summary_snippet``, where ``summary`` is a data field."""
    snippet = _summary_snippet(item)

    def flat(s: str) -> str:
        return " ".join(_TCO_RE.sub(" ", s).split())

    t, s = flat(title).rstrip("… "), flat(snippet)
    if not t or not s:
        return snippet
    if t.casefold().startswith(s.rstrip("… ").casefold()):
        return ""
    if s.casefold().startswith(t.casefold()):
        rest = s[len(t):].lstrip(" .,;:")
        return f"… {rest}" if rest.strip("… ") else ""
    return snippet


def _subject(run_date, count: int) -> str:
    return f"Raw feed: {run_date.isoformat()} — {count} item{'s' if count != 1 else ''}"


def render_raw_feed_text(
    items: list[Item], unsub_url: str | None = None, *, run_date: date | None = None
) -> str:
    """Plain-text part: a flat numbered list, URL on its own line (clients
    auto-linkify), one summary line when the source gave us one that says
    more than the title does. Always the whole list: the byte budget is for
    the HTML part, the one Gmail shows and clips."""
    run_date = run_date or config.editorial_today()
    lines: list[str] = [
        _subject(run_date, len(items)),
        "",
        f"{RAW_FEED_NOTE}{config.APP_BASE_URL}",
    ]
    if unsub_url:  # above the list as well as below it — see UNSUBSCRIBE_LABEL
        lines.append(f"{UNSUBSCRIBE_LABEL}: {unsub_url}")
    lines.append("")
    for i, item in enumerate(items, 1):
        src = _fmt_source(item)
        title = display_title(item)
        head = f"{title} — {src}" if src else title
        lines += [f"{i}. {head}", f"   {item.url}"]
        snippet = _snippet_under(item, title)
        if snippet:
            lines.append(f"   {snippet}")
        lines.append("")
    lines += ["—" * 3]
    if unsub_url:
        lines.append(f"{UNSUBSCRIBE_LABEL}: {unsub_url}")
    return "\n".join(lines)


def sent_size(html: str) -> int:
    """The HTML part's size in quoted-printable with CRLF line ends, the form
    a UTF-8 part with long lines usually travels in (Mailgun builds the MIME;
    which encoding it picks is not confirmed). Every ``=`` (one per attribute)
    and every non-ASCII byte triples and each 76 columns gain a soft break:
    10% over the UTF-8 size on a real week, far more on a non-Latin list. The
    budget is counted on it because it is the larger of the two readings of
    "Gmail clips at 102 KB" (source bytes or wire bytes): a part inside the
    budget here is inside it on either."""
    return len(quopri.encodestring(html.encode("utf-8")).replace(b"\n", b"\r\n"))


def _rows_that_fit(document, total: int) -> int:
    """How many leading rows the email carries: all ``total`` when the whole
    document is inside ``RAW_FEED_HTML_MAX_BYTES`` (or the budget is 0, off),
    else the most whose document still is, its "+N more" line included.
    ``document(kept)`` renders the part with the first ``kept`` rows; it only
    grows with ``kept``, so the largest fit is found by bisection."""
    budget = config.RAW_FEED_HTML_MAX_BYTES
    if budget <= 0 or sent_size(document(total)) <= budget:
        return total
    low, high = 0, total - 1  # a budget too small for one row still sends the link
    while low < high:
        mid = (low + high + 1) // 2
        if sent_size(document(mid)) <= budget:
            low = mid
        else:
            high = mid - 1
    return low


def render_raw_feed_html(
    items: list[Item], unsub_url: str | None = None, *, run_date: date | None = None,
    first_row: int = 1,
) -> str:
    """HTML part: hyperlinked headlines, same escaping + http(s)-scheme
    allowlist discipline as the digest (a stored URL is untrusted bytes).

    Held inside ``config.RAW_FEED_HTML_MAX_BYTES`` so Gmail shows it whole:
    rows are kept in the list's order (most relevant first) until the next
    would break the budget, and one line under the list links the rest to the
    day's web copy, at the first row left out ("+N more on the web"). The top
    note says the same before the reader scrolls: how many rows are below,
    and where all of them are. The heading still counts the whole feed, and
    the footer is always inside the budget.

    ``first_row`` is the number the day's web copy gives this email's first
    row: 1, unless an earlier send the same editorial day already put rows on
    that page (the page lists a day's sends in order, so the "+N more" link
    must count from where this one starts)."""
    return _html_part(_html_rows(items), unsub_url, run_date=run_date, first_row=first_row)[0]


def _html_rows(items: list[Item]) -> list[str]:
    """One ``<li>`` per item: the part of the email that is the same for every
    recipient, so a send builds it once."""
    lis: list[str] = []
    for item in items:
        shown = display_title(item)
        title = escape(shown or "(untitled)")
        href = _href(item.url)
        if href:
            head = f'<a href="{escape(href, quote=True)}" style="{_LINK_STYLE}">{title}</a>'
        else:
            head = f"<span>{title}</span>"
        src = _fmt_source(item)
        if src:
            head += f' <span style="{_MUTED}">— {escape(src)}</span>'
        snippet = _snippet_under(item, shown)
        if snippet:
            head += f'<br><span style="{_MUTED}">{escape(snippet)}</span>'
        lis.append(f'<li style="margin:0 0 10px">{head}</li>')
    return lis


def _html_part(
    lis: list[str], unsub_url: str | None, *, run_date: date | None = None,
    first_row: int = 1, kept: int | None = None,
) -> tuple[str, int]:
    """The HTML part around ``lis`` and how many rows it carries. ``kept``
    None finds the cut (a bisection of full renders); a send passes the first
    recipient's answer to the rest, since only the unsubscribe token differs
    between them and every token is the same length."""
    run_date = run_date or config.editorial_today()
    note = (
        f"{escape(RAW_FEED_NOTE)}"
        f'<a href="{escape(config.APP_BASE_URL, quote=True)}" style="{_LINK_STYLE}">'
        f"{escape(config.APP_BASE_URL)}</a>"
    )
    unsub = ""
    if unsub_url:
        unsub = (
            f'<a href="{escape(unsub_url, quote=True)}" style="{_LINK_STYLE}">'
            f"{escape(UNSUBSCRIBE_LABEL)}</a>"
        )
        note += f"<br>{unsub}"  # above the list too — see UNSUBSCRIBE_LABEL

    def document(kept: int) -> str:
        top = more = ""
        if kept < len(lis):
            page = escape(web_url(run_date), quote=True)
            top = (
                f'<br>The {kept} most relevant are below; <a href="{page}" '
                f'style="{_LINK_STYLE}">all {len(lis)} are on the web</a>.'
            )
            more = (
                f'<p style="margin:14px 0 0"><a href="{page}#n{first_row + kept}" '
                f'style="{_LINK_STYLE}">+{len(lis) - kept} more on the web</a>'
                f' <span style="{_MUTED}">— this email stops here so that Gmail '
                f"shows all of it; the full list stays online for {WEB_DAYS} days."
                "</span></p>"
            )
        parts = [
            f'<h1 style="font-size:20px;margin:0 0 12px">'
            f"{escape(_subject(run_date, len(lis)))}</h1>",
            f'<p style="font-size:13px;{_MUTED};margin:0 0 16px">{note}{top}</p>',
            f'<ol style="margin:0;padding-left:22px">{"".join(lis[:kept])}</ol>{more}',
            '<hr style="border:none;border-top:1px solid #d8dee4;margin:28px 0 12px">'
            f'<p style="font-size:13px;{_MUTED};margin:0">{unsub or "&nbsp;"}</p>',
        ]
        body = "\n".join(parts)
        return (
            '<!doctype html><html><head><meta charset="utf-8"></head>'
            '<body style="margin:0;padding:0;background:#ffffff">'
            f'<div style="{_BODY_STYLE}">{body}</div></body></html>'
        )

    if kept is None:
        kept = _rows_that_fit(document, len(lis))
    return document(kept), kept


async def send_raw_feed(
    session: AsyncSession, *, client=None, now: datetime | None = None
) -> dict:
    """Send the pending raw feed to the raw list; return a small summary dict.

    No-ops (and stamps nothing) when there is nothing new or nobody subscribed
    — so the feature costs nothing until the first raw-list signup, and the
    first subscriber's first send reaches back at most the lookback window.
    """
    from integuide.email import MailgunClient

    refuse_while_held("the raw feed")  # after a restore: ai_news/restore_hold.py
    now = now or datetime.now(timezone.utc)
    items = await eligible_items(session, now=now)
    summary = {"items": len(items), "sent_to": 0}
    if not items:
        logger.info("Raw feed: no new AI-related items to send")
        return summary

    recipients = (
        await session.execute(
            select(Subscriber).where(
                Subscriber.status == SubscriberStatus.ACTIVE,
                Subscriber.list_key == SubscriberList.RAW,
            )
        )
    ).scalars().all()
    if not recipients:
        logger.info(
            "Raw feed: %d item(s) pending but no raw-list subscribers — skipping "
            "(items stay unstamped)", len(items),
        )
        return summary

    if client is None:
        client = MailgunClient()

    # The date of the instant the items are stamped with: the subject and the
    # "+N more" link name the day the web copy files these rows under.
    run_date = config.editorial_today(now)
    subject = _subject(run_date, len(items))
    # Rows an earlier send put on today's web copy: this email's rows follow
    # them there, so its "+N more" link counts from after them.
    first_row = len(await sent_items(session, run_date)) + 1
    rows = _html_rows(items)
    kept: int | None = None  # the cut is the same for every recipient: find it once
    sent = 0
    failed = 0
    suppressed = 0
    for sub in recipients:
        unsub = unsubscribe_url(sub.unsubscribe_token)
        text = render_raw_feed_text(items, unsub, run_date=run_date)
        html_body, kept = _html_part(
            rows, unsub, run_date=run_date, first_row=first_row, kept=kept
        )
        try:
            result = await client.send(
                to=sub.email, subject=subject, text=text, html=html_body,
                reply_to=config.DIGEST_REPLY_TO or None,
                headers={
                    "List-Unsubscribe": f"<{unsub}>",
                    "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
                },
            )
        except Exception as exc:
            logger.warning("Raw-feed send failed for %s: %s", mask_email(sub.email), exc)
            failed += 1
            if await suppress_if_undeliverable(session, sub.email):
                suppressed += 1
            continue
        if delivery_failed(client, result):
            logger.warning("Raw-feed send failed for %s: Mailgun API error", mask_email(sub.email))
            failed += 1
            if await suppress_if_undeliverable(session, sub.email):
                suppressed += 1
            continue
        sent += 1

    if failed:
        logger.error(
            "Raw feed %s: delivered %d/%d recipient(s); %d send(s) failed",
            run_date, sent, len(recipients), failed,
        )
    if sent == 0:
        if suppressed == len(recipients):
            # Every recipient was a now-suppressed invalid address. Raising
            # here would roll the suppressions back with the caller's
            # SAVEPOINT (run.py wraps this send in begin_nested) — recreating
            # the daily Send-failed loop the self-heal exists to stop. Return
            # instead so the suppressions commit; items stay unstamped like
            # the no-subscribers case, and the next run sees an empty list.
            logger.warning(
                "Raw feed %s: all %d recipient(s) were undeliverable and are "
                "now suppressed; items left unstamped", run_date, len(recipients),
            )
            return summary
        # Total failure: stamp nothing so the next run retries this selection.
        raise RawFeedDeliveryError(
            f"Raw feed {run_date}: 0/{len(recipients)} deliveries succeeded; "
            "items left unstamped for retry"
        )

    for item in items:
        item.raw_feed_sent_at = now
    await session.flush()
    summary["sent_to"] = sent
    logger.info(
        "Raw feed %s: %d item(s) to %d recipient(s)", run_date, len(items), sent
    )
    return summary
