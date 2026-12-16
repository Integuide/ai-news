"""The raw feed on the web — the `rawfeed` feature: a JSON API and a page.

The machine-readable face of the raw feed (the unfiltered mailing list; see
``ai_news.raw_feed``): a read-only JSON endpoint over the same selection — every
AI-related item the pipeline ingested recently, per the shared
``raw_feed.relatedness_clause`` (the ``RAW_FEED_MIN_SCORE`` floor, plus
scorer-flagged quick_take items at any score) — so tool-builders
can pull on their own schedule instead of (or as well as) parsing the daily
email. Windowed by fetch time, NOT by the email watermark: the API is a rolling
view, independent of whether or when the broadcast went out.

The page is the other way round: the web copy of one day's EMAIL, selected by
the send's own watermark (``raw_feed.sent_items``), because the email links to
it for the rows it had no room for ("+N more on the web") and those must be
there on the click, whatever a rolling window has moved on to.

Routes:
- ``GET /api/raw?hours=24[&offset=N]``   JSON list of recent AI-related items
- ``GET /raw``                           the latest raw feed, as a page
- ``GET /raw/YYYY-MM-DD``                that (Sydney) day's raw feed, as a page
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import config, raw_feed
from ai_news.db import get_session
from ai_news.features import register_feature
from ai_news.models import Item
from ai_news.raw_feed import _summary_snippet, relatedness_clause
from server import templates
from server.schemas import RawFeedItem, RawFeedResponse

logger = logging.getLogger(__name__)

router = APIRouter()

# Widest window one request may ask for (a week). The raw feed is a firehose of
# the *recent*; the curated history lives in /archive. The page keeps the same
# week (``raw_feed.WEB_DAYS``), so the two faces go back equally far.
_MAX_HOURS = raw_feed.WEB_DAYS * 24
# Hard cap on items per response (newest kept). Bounds what one anonymous
# request to a public endpoint can pull. A week holds more than this now (537
# items in 48h on 2026-10-18), so the response carries the window's `total`
# and `offset` pages through the rest.
_MAX_ITEMS = 1000


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:  # SQLite hands back naive UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


@router.get("/api/raw", response_model=RawFeedResponse)
async def raw_items(
    hours: int = 24,
    limit: int = _MAX_ITEMS,
    offset: int = 0,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """Every AI-related item fetched in the last ``hours`` (1..168), newest
    first, at most ``limit`` (1..1000) of them starting at ``offset``;
    ``total`` is the whole window's count, so a caller knows when to page.
    Newest first means the morning's ingest pushes everything down: a caller
    paging across it sees a few rows twice (dedupe on ``url``).

    Includes items the curated digest passed over — below the digest bar but
    still AI-related is exactly what this feed is for — and the scorer's
    flagged shortform items regardless of score (the ``quick_take`` boolean
    in the payload, so consumers can filter or
    route them). ``summary`` is the same
    one-line snippet the raw-feed email carries (never a full article body —
    this is a public endpoint, and the full text lives at the link). ``url``
    values are the stored third-party links, returned verbatim as *data*:
    anything rendering them as hyperlinks must apply an http(s) scheme
    allowlist (as our own surfaces do — see CLAUDE.md).
    """
    hours = max(1, min(hours, _MAX_HOURS))
    limit = max(1, min(limit, _MAX_ITEMS))
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    window = (relatedness_clause(), Item.fetched_at >= cutoff)
    total = (await session.execute(select(func.count(Item.id)).where(*window))).scalar_one()
    # Clamped like the others, to the window: past the end is empty anyway, and
    # an unbounded int from a public query string overflows the DB's bigint (500).
    offset = max(0, min(offset, total))
    items = (
        await session.execute(
            select(Item)
            .where(*window)
            .options(selectinload(Item.source))
            # id last: OFFSET paging needs a total order or pages overlap and skip.
            .order_by(Item.fetched_at.desc(), Item.relevance_score.desc(), Item.id.desc())
            .offset(offset)
            .limit(limit)
        )
    ).scalars().all()
    return RawFeedResponse(
        window_hours=hours,
        total=total,
        offset=offset,
        count=len(items),
        items=[
            RawFeedItem(
                title=it.title,
                url=it.url,
                source=it.effective_source_name or None,
                author=(it.author or None) and it.author[:300],  # display clamp; Text column
                summary=_summary_snippet(it) or None,
                relevance_score=it.relevance_score,
                quick_take=bool(it.quick_take),
                categories=it.categories or {},
                published_at=_iso(it.published_at),
                fetched_at=_iso(it.fetched_at),
            )
            for it in items
        ],
    )


# --- The page ---------------------------------------------------------------

# Uncurated third-party text: not ours to rank in a search engine, so the page
# is noindex (a header, like the archive's search results), in no sitemap and
# linked from no page of ours — only from the email. robots.txt must not
# disallow it: a crawler that cannot fetch the page never sees the noindex.
_NOINDEX = {"X-Robots-Tag": "noindex"}


def _no_raw_feed(message: str) -> HTMLResponse:
    return HTMLResponse(templates.not_found_page(message), status_code=404, headers=_NOINDEX)


@router.get(raw_feed.WEB_PATH, response_class=HTMLResponse)
@router.get(raw_feed.WEB_PATH + "/{day}", response_class=HTMLResponse)
async def raw_page(
    day: str | None = None,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """The web copy of one day's raw-feed email: every item that send carried,
    in the email's order and with the email's row numbers, so the email's
    "+N more on the web" link (``…/raw/<date>#n<row>``) lands on the first row
    it left out. ``/raw`` alone is the latest send.

    ``day`` is the editorial (Sydney) date in the email's subject. A day with
    no send, a date outside the last ``raw_feed.WEB_DAYS`` days and anything
    that is not a date all get the site's not-found page, which says how long
    a raw feed stays up. An item ingested but not yet emailed is never shown here (the
    JSON API is the rolling view).
    """
    kept = f"A raw feed stays on the web for {raw_feed.WEB_DAYS} days."
    missing = f"There is no raw feed for that day here. {kept}"
    if day is None:
        run_date = await raw_feed.latest_sent_date(session)
        if run_date is None:
            return _no_raw_feed(f"No raw feed has gone out recently. {kept}")
    else:
        # One spelling per page: fromisoformat also reads "20261111" and ISO
        # week dates, which would be extra URLs for the same day.
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            return _no_raw_feed(missing)
        try:
            run_date = date.fromisoformat(day)
        except ValueError:
            return _no_raw_feed(missing)
        today = config.editorial_today()
        # Not after today either: a far-future date has no next day to bound.
        if not raw_feed.web_window_start(today) <= run_date <= today:
            return _no_raw_feed(missing)
    items = await raw_feed.sent_items(session, run_date)
    if not items:
        return _no_raw_feed(missing)
    return HTMLResponse(
        templates.page_shell(
            f"Raw feed, {templates._fmt_date(run_date)} · Integuide AI News",
            templates.render_raw_page(run_date, items),
            description="Every new AI-related item from our sources that day, uncurated.",
        ),
        # A day's page is hundreds of rows and one query per request; the
        # site's five-minute public cache (archive_routes._PUBLIC_CACHE) keeps
        # an anonymous reload loop off the database.
        headers={**_NOINDEX, "Cache-Control": "public, max-age=300"},
    )


register_feature("rawfeed", router)
