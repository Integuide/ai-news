"""Public web archive — the `archive` feature (component 12).

Browsable past editions, plus the trends **data** endpoint that the future
charts will render. Promoted out of the `core` routes into its own feature
module (the feature-router registry seam): the daily digest's full sent-history
is already persisted (``Issue`` + ``Item`` with the ``categories`` contract), so
this is a read-only presentation + aggregation layer over it.

Routes:
- ``GET /archive``            server-rendered list of all sent editions
- ``GET /archive/{id}``       one edition in the site shell, with prev/next nav
                              and the editions either side
                              (``/archive/YYYY-MM-DD`` redirects to that date's edition)
- ``GET /archive/search``     full-text search over every visible edition
                              (``?q=``, ``&sort=newest|oldest|relevance``,
                              ``&range=week|month|3months|year``,
                              ``&section=stories|takes|releases|checkins|vibes``, ``&page=``)
- ``GET /api/archive/search`` the same search as JSON
- ``GET /releases``           every visible edition's "Notable AI releases" register
                              as one dated list, newest first
- ``GET /grants``             every opportunity a visible edition listed under
                              "Funding and Fellowships", by closing date
- ``GET /api/archive``        JSON list of sent editions (programmatic / future JS)
- ``GET /api/archive/{id_or_date}``  one edition as JSON, by id or ``YYYY-MM-DD``
- ``GET /``                   the landing page, its "Today's Issue" filled server-side
- ``GET /api/latest``         the newest edition as plain text + the archive's HTML
                              (the same shape as ``/api/archive/{id_or_date}``)
- ``GET /sitemap.xml``        home, sources, /connect, archive index, /releases (once
                              an edition lists a release), /grants (once it lists
                              an opportunity) + every visible edition
- ``GET /feed.xml``           Atom feed of the newest editions, each in full
                              (``/rss``, ``/feed``, ``/rss.xml`` redirect to it)
- ``GET /subscribe``          redirects to the home page's signup form
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from datetime import date, datetime, time as dt_time, timedelta, timezone
from email.utils import format_datetime, parsedate_to_datetime
from html import escape as html_escape
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool
from sqlalchemy import and_, asc, desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import archive_search, config, funding, funding_filter
from ai_news.db import get_session
from ai_news.digest import (
    AI_CAVEAT,
    _issue_releases,
    _ordered_items,
    issue_corrections,
    render_issue_text,
)
from ai_news.features import register_feature
from ai_news.models import Issue, IssueStatus, Item
from ai_news.pipeline.itemops import is_url_titled
from ai_news.sources.base import to_utc
from ai_news.visibility import visible_conditions
from server import STATIC_DIR, templates
from server.routes import _client_ip, _RateLimiter
from server.schemas import (
    ArchiveResponse,
    ArchiveSearchMatch,
    ArchiveSearchResponse,
    ArchiveSearchResult,
    ArchiveSearchTerm,
    IssueSummary,
    LatestIssue,
    LatestIssueResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Bound the listing query. A daily digest reaches this only after a few years;
# well beyond that we'd paginate. Until then, "all editions" on one page.
# TODO: before this cap bites (~5.5 years of daily issues), add year-grouped
# pagination or a "showing the most recent N" footer so it can't truncate silently.
_MAX_ISSUES = 2000

# Editions change once a day (at send time), so these public reads — especially
# the data endpoints the chart layer will poll — are safe to cache briefly.
_PUBLIC_CACHE = "public, max-age=300"


def _visible_conditions() -> list:
    """WHERE conditions for a publicly-visible edition: SENT, and on/after the
    archive floor (``config.ARCHIVE_MIN_RUN_DATE``) when one is set. Applied to
    every public read so a hidden early edition is invisible to the index, the
    per-issue page, the JSON list, ``/api/latest``, and prev/next navigation."""
    return visible_conditions()


async def _sent_issues(session: AsyncSession, limit: int = _MAX_ISSUES) -> list[Issue]:
    """All publicly-visible sent issues, newest first (respecting the archive floor)."""
    return (
        await session.execute(
            select(Issue)
            .where(*_visible_conditions())
            .order_by(desc(Issue.run_date), desc(Issue.created_at))
            .limit(limit)
        )
    ).scalars().all()


async def _neighbour(session: AsyncSession, issue: Issue, *, newer: bool) -> Issue | None:
    """The adjacent visible issue: the next more-recent (newer) or older one."""
    nearest = await _neighbours(session, issue, newer=newer, limit=1)
    return nearest[0] if nearest else None


async def _neighbours(
    session: AsyncSession, issue: Issue, *, newer: bool, limit: int,
) -> list[Issue]:
    """Up to ``limit`` visible issues on one side of ``issue``, nearest first.

    Ordered by (run_date, id) for a stable total order when issues share a
    run_date. ``id`` (client-generated) is used as the tiebreak rather than
    ``created_at`` because SQLite stores the latter as second-precision TEXT,
    which compares unreliably against a microsecond-formatted bind param; the
    strict ``id`` comparison also excludes the issue itself.
    """
    if newer:
        cond = or_(
            Issue.run_date > issue.run_date,
            and_(Issue.run_date == issue.run_date, Issue.id > issue.id),
        )
        order = (asc(Issue.run_date), asc(Issue.id))
    else:
        cond = or_(
            Issue.run_date < issue.run_date,
            and_(Issue.run_date == issue.run_date, Issue.id < issue.id),
        )
        order = (desc(Issue.run_date), desc(Issue.id))
    return (
        await session.execute(
            select(Issue)
            .where(*_visible_conditions(), cond)
            .order_by(*order)
            .limit(limit)
        )
    ).scalars().all()


# --- Search corpus ----------------------------------------------------------

# The search corpus is every visible edition's reader-facing text, built from
# the same rows the archive pages load (ai_news/archive_search.py). Editions
# change once a day, so the built corpus is kept in-process and re-used until
# either the visible set changes (count or newest send — one cheap aggregate
# query per search) or it is older than the public cache window, whichever
# comes first. The TTL is load-bearing, not belt-and-braces: the key reads the
# Issue rows only, so an Item edited in place (scripts/repair_html_titles.py
# rewrites titles; TimestampMixin.onupdate fires on the Item, not its Issue)
# moves nothing in it — only the TTL brings the edit into the corpus.
# Per-worker, like everything else in this process; we run one.
# Two concurrent misses both build (double work for a moment) — harmless.
# The CPU work (tokenising the sent history, scanning it) runs in the
# threadpool so the single worker's event loop keeps serving /health, the
# forms and the inbound webhooks meanwhile.
_CORPUS_TTL_S = 300
_corpus_cache: dict = {"key": None, "built": 0.0, "corpus": None}

# The only public GET that does real per-request CPU; keyed like the forms.
_search_limiter = _RateLimiter(max_hits=60, window_s=60)


def reset_search_cache() -> None:
    """Drop the built corpus (tests; a cache key is not DB-scoped)."""
    _corpus_cache.update(key=None, built=0.0, corpus=None)


async def _corpus_key(session: AsyncSession) -> tuple:
    row = (
        await session.execute(
            select(func.count(Issue.id), func.max(Issue.sent_at), func.max(Issue.updated_at))
            .where(*_visible_conditions())
        )
    ).one()
    return tuple(str(v) for v in row)


async def _search_corpus(session: AsyncSession) -> archive_search.Corpus:
    key = await _corpus_key(session)
    now = time.monotonic()
    if _corpus_cache["key"] == key and now - _corpus_cache["built"] < _CORPUS_TTL_S:
        return _corpus_cache["corpus"]
    issues = await _sent_issues(session)
    rows = (
        await session.execute(
            select(Item)
            .join(Issue, Item.issue_id == Issue.id)
            .where(*_visible_conditions())
            .options(selectinload(Item.source))
            .order_by(Item.position)
        )
    ).scalars().all()
    by_issue: dict = {}
    for it in rows:
        by_issue.setdefault(it.issue_id, []).append(it)
    corpus = await run_in_threadpool(archive_search.build_corpus, issues, by_issue)
    _corpus_cache.update(key=key, built=now, corpus=corpus)
    return corpus


async def _run_search(
    session: AsyncSession, query: str, sort: str = archive_search.SORTS[0],
    range_key: str = "", section: str = "", page: int = 1,
) -> archive_search.SearchResult:
    corpus = await _search_corpus(session)
    return await run_in_threadpool(
        archive_search.search, corpus, query, sort=sort, section=section,
        since=archive_search.range_start(range_key, config.editorial_today()),
        offset=(page - 1) * archive_search.PAGE_SIZE, limit=archive_search.PAGE_SIZE,
    )


def _query_param(q: str | None) -> str:
    # Clamped, never rejected: an over-long q still gets the page, not a 422.
    return (q or "").strip()[: archive_search.QUERY_MAX_CHARS]


_SEARCH_MAX_PAGE = 1000


def _search_options(
    sort: str | None, range_: str | None, section: str | None, page: str | None,
) -> tuple[str, str, str, int]:
    """``(sort, range key, section, page)`` — an unknown value falls back to
    the default rather than a 422, like ``q``."""
    try:
        n = int(page or 1)
    except ValueError:
        n = 1
    return (
        sort if sort in archive_search.SORTS else archive_search.SORTS[0],
        range_ if range_ in archive_search.RANGES else "",
        section if section in archive_search.SECTIONS else "",
        min(max(n, 1), _SEARCH_MAX_PAGE),
    )


# --- HTML pages -------------------------------------------------------------


@router.api_route("/archive", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def archive(session: AsyncSession = Depends(get_session, scope="function")):
    issues = await _sent_issues(session)
    body = templates.render_archive_index(issues)
    return HTMLResponse(
        templates.page_shell(
            "AI News Archive: Every Daily Edition, Searchable · Integuide AI News",
            body,
            description=_archive_description(issues),
            active="archive",
            canonical=f"{config.APP_BASE_URL}/archive",
        )
    )


async def _release_editions(session: AsyncSession) -> list:
    """The visible editions that list at least one release, newest first, as
    ``(id, run_date, releases)`` rows (``SimpleNamespace``, the lines copied
    with their ``updates``): the timeline needs nothing else, and an
    edition's other columns (its cards, check-ins and column) are the bulk of
    the row. A register is a JSON list, so "non-empty" is decided in Python by
    ``_issue_releases``, the rule every surface that shows a register shares.

    Each line carries, as ``updates``, what later visible editions added to
    it (``Issue.release_updates``, oldest first, each with ``updated_on``),
    on copies: the stored snapshots are never touched. An update reaches the
    page only once the edition that made it is visible, and only under the
    line it names (its ``listed_on`` date and ``assemble.release_update_key``)."""
    from ai_news.pipeline.assemble import release_update_key

    rows = (
        await session.execute(
            select(Issue.id, Issue.run_date, Issue.releases, Issue.release_updates)
            .where(*_visible_conditions())
            .order_by(desc(Issue.run_date), desc(Issue.created_at))
            .limit(_MAX_ISSUES)
        )
    ).all()
    updates: dict[tuple[str, str], list[dict]] = {}
    for row in reversed(rows):  # oldest first
        for u in row.release_updates if isinstance(row.release_updates, list) else []:
            if isinstance(u, dict) and u.get("listed_on"):
                updates.setdefault((str(u["listed_on"]), release_update_key(u)), []).append(
                    dict(u, updated_on=row.run_date))
    return [
        SimpleNamespace(id=row.id, run_date=row.run_date, releases=[
            dict(e, updates=updates.get((row.run_date.isoformat(), release_update_key(e)), []))
            for e in _issue_releases(row)
        ])
        for row in rows if _issue_releases(row)
    ]


def _releases_description(editions: list) -> str:
    """The /releases snippet: how many lines, and since when (``editions``
    newest first, each with a register)."""
    n = sum(len(_issue_releases(e)) for e in editions)
    if not n:
        return "Every AI release the Integuide AI News daily digest has listed, day by day."
    return (
        f"{n} AI release{'s' if n != 1 else ''} listed by the Integuide AI News daily digest "
        f"since {templates._fmt_date(editions[-1].run_date)}, newest first, with launch-day "
        "scores and prices where available."
    )


@router.api_route(templates.RELEASES_PATH, methods=["GET", "HEAD"], response_class=HTMLResponse)
async def releases(session: AsyncSession = Depends(get_session, scope="function")):
    """The release timeline: every visible edition's "Notable AI releases"
    register, flattened into one dated list (``templates.render_releases_page``).

    The register is the one trend dataset an edition stores already structured
    and maintainer-reviewed; until 2026-11-11 a reader could only meet it one
    day at a time. Part of the archive (its nav item is Archive)."""
    editions = await _release_editions(session)
    return HTMLResponse(
        templates.page_shell(
            "AI Releases, Day by Day · Integuide AI News",
            templates.render_releases_page(editions),
            description=_releases_description(editions),
            active="archive",
            canonical=f"{config.APP_BASE_URL}{templates.RELEASES_PATH}",
        )
    )


_GRANTS_DESCRIPTION = (
    "Open funding and fellowship opportunities in AI safety and related fields, "
    "listed by closing date."
)


@router.api_route(templates.FUNDING_PATH, methods=["GET", "HEAD"], response_class=HTMLResponse)
async def grants(
    session: AsyncSession = Depends(get_session, scope="function"),
    q: Annotated[str | None, Query()] = None,
    kind: Annotated[str | None, Query()] = None,
    sort: Annotated[str | None, Query()] = None,
):
    """Every opportunity a visible edition has listed under "Funding and
    Fellowships", open ones by closing date and closed ones underneath
    (``funding.public_rows``, which reads through ``visibility``'s rule and
    never returns a dismissed row; ``templates.render_grants_page``), or those
    that answer a search and a type, in the order asked for (``funding_filter``;
    an unknown value is the default, never a 422). Unlike an edition, this reads the table, so a
    date a later read moved shows its new value here (docs/funding.md). Part
    of the archive (its nav item is Archive)."""
    filters = funding_filter.parse(q, kind, sort)
    open_rows, closed_rows = await funding.public_rows(session)
    return HTMLResponse(
        templates.page_shell(
            "Funding and Fellowships · Integuide AI News",
            templates.render_grants_page(open_rows, closed_rows, filters),
            description=_GRANTS_DESCRIPTION,
            active="archive",
            canonical=f"{config.APP_BASE_URL}{templates.FUNDING_PATH}",
        ),
        # The whole list in its own order is the page to index, not each view of it.
        headers={"X-Robots-Tag": "noindex"} if filters else None,
    )


def _sent_stamp(issue: Issue) -> str:
    """The edition's send instant as an RFC 3339 UTC timestamp.

    The full instant, not sent_at.date(): run_date is the Sydney day, so a UTC
    date is a day early for any send before 10:00 AEST (11:00 AEDT — i.e. every
    normal send once daylight saving starts). SQLite hands sent_at back naive,
    hence to_utc. A SENT row always has sent_at; midnight UTC on the run date
    is only a well-formed stand-in (Atom requires a full date-time)."""
    if issue.sent_at:
        return to_utc(issue.sent_at).isoformat(timespec="seconds")
    return datetime.combine(issue.run_date, dt_time(0), tzinfo=timezone.utc).isoformat()


def _updated_stamp(issue: Issue) -> str:
    """When the edition's public copy last changed, as RFC 3339 UTC: the
    instant of its latest correction (``pipeline/corrections.py``), else its
    send. An unreadable stored instant falls back to the send."""
    for c in reversed(issue_corrections(issue)):
        try:
            at = datetime.fromisoformat(str(c.get("at") or ""))
        except ValueError:
            continue
        return to_utc(at).isoformat(timespec="seconds")
    return _sent_stamp(issue)


@router.api_route("/sitemap.xml", methods=["GET", "HEAD"], include_in_schema=False)
async def sitemap(session: AsyncSession = Depends(get_session, scope="function")):
    """Every indexable page: home, sources, /connect, /podcast (once public), the
    archive index, the release timeline, the funding list and each visible
    edition (same floor as the pages themselves). Listed in robots.txt.

    With no sitemap submitted, Search Console showed edition URLs earning
    impressions that Google could find only by crawling the pager."""
    issues = await _sent_issues(session)
    base = config.APP_BASE_URL
    newest = issues[0] if issues else None

    def url(loc: str, lastmod: str | None = None) -> str:
        mod = f"<lastmod>{lastmod}</lastmod>" if lastmod else ""
        return f"<url><loc>{html_escape(loc)}</loc>{mod}</url>"

    newest_stamp = _sent_stamp(newest) if newest else None
    # /releases changes when an edition adds a line, not on every send, and is
    # left out while it has nothing to show.
    newest_register = next((i for i in issues if _issue_releases(i)), None)
    # /grants likewise, but with no lastmod: it also changes when a read
    # moves a date or closes a row, which no edition's stamp records.
    grants_listed = any(await funding.public_rows(session))
    entries = [
        url(f"{base}/", newest_stamp),
        url(f"{base}/archive", newest_stamp),
        # /sources carries no lastmod: it is drawn from the seed lists, which
        # change in most weekly retro PRs, and a pinned date there would be a
        # merge conflict between them. /connect changes rarely and is pinned.
        url(f"{base}/sources"),
        url(f"{base}/connect", templates.CONNECT_UPDATED),
        *([url(f"{base}{templates.LISTEN_PATH}")] if config.AUDIO_PUBLIC else []),
        *(
            [url(f"{base}{templates.RELEASES_PATH}", _sent_stamp(newest_register))]
            if newest_register else []
        ),
        *([url(f"{base}{templates.FUNDING_PATH}")] if grants_listed else []),
        *(url(f"{base}/archive/{i.id}", _updated_stamp(i)) for i in issues),
    ]
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "\n".join(entries)
        + "\n</urlset>\n"
    )
    return Response(xml, media_type="application/xml", headers={"Cache-Control": _PUBLIC_CACHE})


# --- Atom feed --------------------------------------------------------------

# About three weeks of daily editions: a reader that checks in weekly still
# gets every edition it missed, without each poll carrying the whole archive.
_FEED_ENTRIES = 20
_FEED_SUBTITLE = (
    "Each morning: the few AI developments that matter most — frontier model "
    "releases, capability jumps, notable research and AI policy — with links to "
    "every source."
)
# XML 1.0 forbids most C0 controls even as character references. Third-party
# text (a quoted post, a scraped title) reaches the feed verbatim, and one
# stray \x0b in it would make every reader reject the whole document.
_XML_INVALID_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _absolute_links(fragment: str, base: str) -> str:
    """Resolve the site-relative hrefs ``render_issue_body`` emits (a check-in's
    heading → ``/archive/<id>``) against ``base``: a feed reader has no page to
    resolve them from. Only our own links can start with ``/`` — every
    third-party href has passed ``_safe_url``, so it starts ``http(s)://`` or
    is a dead ``#``."""
    return fragment.replace('href="/', f'href="{base}/')


def _feed_entry(issue: Issue, items: list[Item], base: str) -> str:
    stamp = _sent_stamp(issue)
    title = _headline(issue) or f"AI news, {templates._fmt_date(issue.run_date)}"
    # The whole edition, from the one web renderer, plus the caveat every
    # surface places itself.
    content = (
        _absolute_links(templates.render_issue_body(issue, items), base)
        + f"<p><em>{html_escape(AI_CAVEAT)}</em></p>"
    )
    return (
        "<entry>"
        # The issue's own UUID, not its URL: an entry id must never change, and
        # a move to a new host would otherwise re-deliver every edition as new.
        f"<id>urn:uuid:{issue.id}</id>"
        f"<title>{html_escape(title)}</title>"
        f'<link rel="alternate" type="text/html" href="{html_escape(f"{base}/archive/{issue.id}")}"/>'
        f"<published>{stamp}</published>"
        # A corrected edition is the same entry, updated: a reader that
        # honours <updated> shows the corrected body; none re-delivers it.
        f"<updated>{_updated_stamp(issue)}</updated>"
        f"<summary>{html_escape(_issue_description(issue, items))}</summary>"
        f'<content type="html">{html_escape(content)}</content>'
        "</entry>"
    )


def _feed_validators(issues: list[Issue], base: str) -> tuple[str, datetime | None]:
    """(ETag, Last-Modified) from the edition list alone, so an unchanged poll
    is answered before a single item is loaded. The list is what changes the
    feed: a new send, the archive floor moving, or a correction to a sent
    edition (``_updated_stamp``: without it a poll after a correction was
    answered 304 and readers kept the uncorrected body). An Item edited in
    place (scripts/repair_html_titles.py) moves none of them — readers don't
    re-read an entry they already hold, so nothing is lost."""
    key = base + "|" + "|".join(f"{i.id}:{_updated_stamp(i)}" for i in issues)
    etag = f'"{hashlib.sha1(key.encode()).hexdigest()[:20]}"'
    stamps = [datetime.fromisoformat(_updated_stamp(i)) for i in issues if i.sent_at]
    return etag, max(stamps) if stamps else None


def _not_modified(request: Request, etag: str, last_modified: datetime | None) -> bool:
    """RFC 9110 §13.2.2: If-None-Match wins; If-Modified-Since only without it."""
    if_none_match = request.headers.get("if-none-match")
    if if_none_match is not None:
        tags = {t.strip().removeprefix("W/") for t in if_none_match.split(",")}
        return "*" in tags or etag in tags
    if_modified_since = request.headers.get("if-modified-since")
    if not (if_modified_since and last_modified):
        return False
    try:
        since = parsedate_to_datetime(if_modified_since)
    except (TypeError, ValueError):
        return False
    return last_modified <= to_utc(since)


async def _items_by_issue(session: AsyncSession, issues: list[Issue]) -> dict:
    """Every listed edition's items in ONE query, each list in position order."""
    by_issue: dict = {i.id: [] for i in issues}
    if issues:
        rows = (
            await session.execute(
                select(Item)
                .where(Item.issue_id.in_(list(by_issue)))
                .options(selectinload(Item.source))
                .order_by(Item.position)
            )
        ).scalars().all()
        for it in rows:
            by_issue[it.issue_id].append(it)
    return by_issue


@router.api_route(templates.FEED_PATH, methods=["GET", "HEAD"], include_in_schema=False)
async def feed(request: Request, session: AsyncSession = Depends(get_session, scope="function")):
    """An Atom feed of the newest visible editions (same floor as the archive),
    each carrying the whole edition as HTML — for feed readers, and for the
    team-channel apps (Slack, Teams) that post a feed into a channel.

    Readers poll every 15-60 minutes and send back the validators they were
    given, so an unchanged feed costs one query and a 304 (``_feed_validators``).

    Served as ``application/xml`` rather than ``application/atom+xml``: every
    reader accepts either, but some browsers offer the latter as a file
    download, where the former shows a person who clicked the page's RSS link
    a URL they can copy. The autodiscovery links carry the Atom type."""
    issues = await _sent_issues(session, limit=_FEED_ENTRIES)
    base = config.APP_BASE_URL
    etag, last_modified = _feed_validators(issues, base)
    headers = {"Cache-Control": _PUBLIC_CACHE, "ETag": etag}
    if last_modified:
        headers["Last-Modified"] = format_datetime(last_modified, usegmt=True)
    if _not_modified(request, etag, last_modified):
        return Response(status_code=304, headers=headers)
    items = await _items_by_issue(session, issues)
    entries = [_feed_entry(i, items[i.id], base) for i in issues]
    updated = (
        max(_updated_stamp(i) for i in issues) if issues
        else datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<feed xmlns="http://www.w3.org/2005/Atom" xml:lang="en">\n'
        "<title>Integuide AI News</title>\n"
        f"<subtitle>{html_escape(_FEED_SUBTITLE)}</subtitle>\n"
        f"<id>{html_escape(base + templates.FEED_PATH)}</id>\n"
        f'<link rel="self" type="application/atom+xml" href="{html_escape(base + templates.FEED_PATH)}"/>\n'
        f'<link rel="alternate" type="text/html" href="{html_escape(base)}/"/>\n'
        f"<updated>{updated}</updated>\n"
        "<author><name>Integuide AI News</name></author>\n"
        + "".join(f"{e}\n" for e in entries)
        + "</feed>\n"
    )
    return Response(_XML_INVALID_RE.sub("", xml), media_type="application/xml", headers=headers)


# Addresses people and feed readers guess. A permanent redirect, so a reader
# that was given one stores the real address.
@router.api_route("/rss", methods=["GET", "HEAD"], include_in_schema=False)
@router.api_route("/feed", methods=["GET", "HEAD"], include_in_schema=False)
@router.api_route("/rss.xml", methods=["GET", "HEAD"], include_in_schema=False)
async def feed_alias():
    return RedirectResponse(templates.FEED_PATH, status_code=301)


# The signup form is on the home page; POST /subscribe (server/routes.py) is
# its endpoint. Someone who types the address gets the form, not a 405, and
# lands ON the form (the home page's ``#subscribe`` block, the same anchor the
# nav and the edition pages link). A 302: this path may get a page of its own
# one day.
@router.api_route("/subscribe", methods=["GET", "HEAD"], include_in_schema=False)
async def subscribe_page():
    return RedirectResponse(templates.SUBSCRIBE_HREF, status_code=302)


@router.api_route("/archive/search", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def archive_search_page(
    request: Request,
    q: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session, scope="function"),
    sort: Annotated[str | None, Query()] = None,
    range_: Annotated[str | None, Query(alias="range")] = None,
    page: Annotated[str | None, Query()] = None,
    section: Annotated[str | None, Query()] = None,
):
    """Search every visible edition for a word, phrase ("quoted") or synonym,
    newest first by default, optionally within a date range and one section;
    one page of ``PAGE_SIZE`` editions per request ("Show more" fetches the
    next)."""
    query = _query_param(q)
    sort, range_key, section, page_n = _search_options(sort, range_, section, page)
    result = None
    if query:
        if not _search_limiter.allow(_client_ip(request)):
            return _too_many_searches(query, sort, range_key, section)
        result = await _run_search(session, query, sort, range_key, section, page_n)
    body = templates.render_archive_search(
        query, result, sort=sort, range_key=range_key, section=section)
    title = f"“{query}” · Search · Integuide AI News" if query else "Search · Integuide AI News"
    resp = HTMLResponse(
        templates.page_shell(
            title,
            body,
            description="Search every past edition of the Integuide AI News daily digest.",
            active="archive",
        )
    )
    # Result pages are per-query and cheap; keep crawlers off them.
    resp.headers["X-Robots-Tag"] = "noindex"
    return resp


# Editions each side of this one, linked from its "Around this edition" list.
# Until 2026-10-30 an edition linked only its two pager neighbours, so a run of
# uncrawled editions was reachable from the indexed ones only through /archive
# (last crawled ten days earlier): 31–90 days after sending, 33 of 60 editions
# were indexed, and 10 of the 11 never crawled between 5 and 24 Sep had
# /archive as their only referrer (GSC URL Inspection, 2026-10-30).
# Five a side put every one of them a link away from several indexed editions.
# Three a side since 2026-11-24, the maintainer's "a week" (three newer, this
# one, three older), when the pager went to one word a side: each edition is
# then linked from up to six neighbours, not ten. While five a side ran, the
# weekly search report's never-crawled editions fell 32, 27, 20, 17 (#868 to
# #1030): if that count climbs again, look here first.
_NEARBY_EDITIONS = 3


async def _edition_audio(session: AsyncSession, issue: Issue) -> dict | None:
    """The edition's podcast episode for the page's player, once the audio
    edition is public (``config.AUDIO_PUBLIC``) and this edition has one."""
    if not config.AUDIO_PUBLIC:
        return None
    from ai_news.audio.feed import audio_url
    from server.audio_routes import episode_for_issue

    ep = await episode_for_issue(session, issue.id)
    if ep is None:
        return None
    return {"url": audio_url(ep.audio_file), "minutes": round((ep.duration_s or 0) / 60) or None}


# What a text-reading link extractor leaves after an href's address: the
# closing quote itself, or the entity our feed's escaped HTML spells it with.
# Only ever matched whole, against what follows the id (``fullmatch``), so it
# reads each character once. Searched for anywhere in the value it was
# quadratic: 16,000 quotes and one other character took 2.5 s (review of
# #1166), on a public address, with the event loop held.
_STRAY_QUOTE_RE = re.compile(r"""(?:["']|&quot;?)+""")
_EDITION_ID_LEN = 36   # a UUID as an href spells it: 32 hex digits, 4 hyphens


def _id_before_stray_quote(value: str) -> str | None:
    """``<edition id>"`` → the id, for a permanent redirect to its page; None
    for anything else.

    A link extractor that reads our markup as text keeps the quote that closes
    the href. 2026-11-27: meta-externalagent asked for ``/archive/<id>%22``
    121 times in a week (40 and 18 the weeks before), 62% of its requests, and
    every one was a real edition: the "30 Days On" link in a feed entry's
    body, where the escaped HTML reads ``href=&quot;…/archive/<id>&quot;&gt;``.
    The markup is right, so the address it invents is answered instead. Only
    a whole id is redirected, to its canonical spelling: whether that edition
    is visible is the page's own answer.

    The quote also arrives as the feed spells it, ``/archive/<id>&quot``: an
    extractor that reads the XML without unescaping it stops at the entity's
    semicolon, or keeps it. 2026-12-04: with ``%22`` redirected, the week's
    crawler 404s on editions were this spelling (meta-webindexer and
    meta-externalagent, 48 of the 51 listed), for the same "30 Days On" ids.

    The id has to be spelled as an href spells it, hyphenated, in either
    case. ``uuid.UUID`` alone also reads braces, a ``urn:uuid:`` prefix, bare
    hex and a sign or underscore among the digits, none of which a link of
    ours ever holds."""
    head, tail = value[:_EDITION_ID_LEN], value[_EDITION_ID_LEN:]
    if not _STRAY_QUOTE_RE.fullmatch(tail):
        return None
    try:
        canonical = str(uuid.UUID(head))
    except ValueError:
        return None
    return canonical if canonical == head.lower() else None


# GET and HEAD on every archive page: link checkers and crawlers ask with HEAD
# first (one sent ~120 a day and got 405, weekly report #1111). HEAD runs the
# same handler, so a missing edition is 404 and a stray quote 301 as on GET;
# the server sends the headers without the body.
@router.api_route("/archive/{issue_id}", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def archive_issue(
    issue_id: str, session: AsyncSession = Depends(get_session, scope="function"),
    request: Request = None,
):
    try:
        uuid.UUID(issue_id)
    except ValueError:
        unquoted = _id_before_stray_quote(issue_id)
        if unquoted:
            return RedirectResponse(f"/archive/{unquoted}", status_code=301)
        return await _edition_for_date(session, issue_id)

    issue = await _find_edition(session, issue_id)
    if issue is None:
        if await _being_sent(session, issue_id):
            return HTMLResponse(
                templates.edition_pending_page(), status_code=503,
                headers={"Retry-After": "60", "Cache-Control": "no-store"},
            )
        return _not_found()

    return await edition_page(session, issue, request=request)


async def edition_page(
    session: AsyncSession, issue: Issue, *, viewer=None, state: dict | None = None,
    status_code: int = 200, request: Request | None = None,
) -> HTMLResponse:
    """One visible edition's page. ``viewer`` / ``state`` are for the comment
    routes' re-render of a failed post (``server/comments_routes.py``): the
    section then shows that reader's form with their words still in it.

    ``Cache-Control: no-cache``: a new comment shows on the next load. A
    re-render for a viewer carries their token in its form, so it is
    ``no-store`` and never indexed."""
    from ai_news import comments as reader_comments

    if viewer is None and request is not None:
        viewer = await reader_comments.resolve_cookie_viewer(
            session, request.cookies.get(reader_comments.cookie_name()))
    items = await _ordered_items(session, issue)
    newer = await _neighbours(session, issue, newer=True, limit=_NEARBY_EDITIONS)
    older = await _neighbours(session, issue, newer=False, limit=_NEARBY_EDITIONS)
    section = templates.render_comments(
        issue, items, await reader_comments.visible_comments(session, issue.id, viewer=viewer),
        viewer=viewer, state=state,
        maintainer_ids=await reader_comments.maintainer_author_ids(session),
    )
    body = templates.render_archive_issue(
        issue, items,
        newer=newer[0] if newer else None, older=older[0] if older else None,
        nearby=[*reversed(newer), issue, *older],
        audio=await _edition_audio(session, issue),
        comments=section + templates.COMMENTS_SCRIPT,
        # "If the user is not already subscribed" (the maintainer): a reader
        # whose subscription has ended still gets the box.
        subscribed=viewer is not None and viewer.why_not != "ended",
    )
    headers = {"Cache-Control": "no-cache"}
    if viewer is not None or state:
        # same-origin, not no-referrer: see comments_routes._NO_STORE.
        headers = {"Cache-Control": "no-store", "X-Robots-Tag": "noindex",
                   "Referrer-Policy": "same-origin"}
    return HTMLResponse(
        templates.page_shell(
            _issue_title(issue),
            body,
            description=_issue_description(issue, items),
            active="archive",
            canonical=f"{config.APP_BASE_URL}/archive/{issue.id}",
            og_type="article",
            published=_sent_stamp(issue),
        ),
        status_code=status_code,
        headers=headers,
    )


# The email subject's house prefix, dropped everywhere a reader meets a subject
# off the email (``templates.headline`` owns the rule; mcp_tools reads this name).
_SUBJECT_PREFIX_RE = templates._SUBJECT_PREFIX_RE
_DESCRIPTION_MAX = 160
_INTRO_DESCRIPTION_MAX = 200
# The shortest cut of a headline worth showing (measured on the cut itself,
# not the room): below this, "; …" says more.
_MIN_HEADLINE_CUT = 30


def _cut_at_word(text: str, limit: int) -> str:
    """``text`` whole if it fits in ``limit``, else cut at a word with "…"
    (at most ``limit`` characters)."""
    if len(text) <= limit:
        return text
    head = text[: limit - 1]
    # A slice that ends right before a space already ends on a whole word.
    if text[limit - 1] != " ":
        head = head.rsplit(" ", 1)[0]
    return head.rstrip(" ,;:—–-") + "…"


def _headline(issue: Issue) -> str:
    """The subject without its house prefix ("" when there is no subject)."""
    return templates.headline(issue.subject)


def _issue_title(issue: Issue) -> str:
    """``<top stories> — <date> · Integuide AI News``: the stories lead, the
    date says which day's news this is."""
    headline = _headline(issue)
    date = templates._fmt_date(issue.run_date)
    return f"{headline} — {date} · Integuide AI News" if headline else f"AI news, {date} · Integuide AI News"


def _issue_description(issue: Issue, items: list[Item]) -> str:
    """An old edition's stored intro; otherwise the edition's own headlines.

    New editions carry no intro (the lede was dropped 2026-07-21). Falling back
    to the subject made the snippet a copy of the title, and such pages drew
    impressions but no clicks in Search Console.
    The item titles are what the page actually covers. A URL-titled row (an
    unreadable page nobody retitled) is skipped — a bare URL is not a headline.
    A headline-built description is at most ``_DESCRIPTION_MAX`` characters;
    the headline that doesn't fit is cut at a word rather than dropped whole,
    which left 28 of the 55 capped descriptions under 120 characters (live,
    2026-09-25) — the 5 Sep one read "…message board; …", 72 characters, with
    the GPT-6 Astra story its search queries named cut out of it."""
    if issue.intro:
        return _cut_at_word(issue.intro, _INTRO_DESCRIPTION_MAX)
    lead = f"AI news for {templates._fmt_date(issue.run_date)}: "
    titles = [it.title.strip() for it in items if not is_url_titled(it)]
    text = lead
    for n, title in enumerate(titles):
        sep = "" if text == lead else "; "
        # Unless this is the last headline, keep room for the "; …" tail.
        room = _DESCRIPTION_MAX - (0 if n == len(titles) - 1 else len("; …"))
        if len(text) + len(sep) + len(title) > room:
            piece = _cut_at_word(title, _DESCRIPTION_MAX - len(text) - len(sep))
            # A headline that fits whole is kept, however short; a cut one
            # shorter than _MIN_HEADLINE_CUT gives way to the "; …" tail.
            if sep and piece != title and len(piece) < _MIN_HEADLINE_CUT:
                text += "; …"
            else:
                text += sep + piece
            break
        text += sep + title
    if text == lead:
        return (issue.subject or "")[:200]
    return text


def _archive_description(issues: list[Issue]) -> str:
    """The /archive index's snippet: how much is here, since when, and today's
    lead story (``issues`` newest first).

    "Browse every past edition of the … daily digest." said nothing a searcher
    could match: Search Console showed impressions and no clicks, before and
    after the sitemap. The newest headline changes daily, as the page does."""
    if not issues:
        return "Every edition of the Integuide AI News daily digest, searchable."
    newest, oldest = issues[0], issues[-1]
    n = len(issues)
    text = (f"All {n} Integuide AI News daily edition{'s' if n != 1 else ''} since "
            f"{templates._fmt_date(oldest.run_date)}, searchable.")
    headline = _headline(newest)
    if not headline:
        return text
    latest = f" Latest, {templates._fmt_date(newest.run_date)}: "
    piece = _cut_at_word(headline, _DESCRIPTION_MAX - len(text) - len(latest))
    if piece != headline and len(piece) < _MIN_HEADLINE_CUT:
        return text
    return text + latest + piece


def _too_many_searches(query: str, sort: str, range_key: str, section: str) -> HTMLResponse:
    body = templates.render_archive_search(
        query, None, error="Too many searches in a minute — give it a moment and try again.",
        sort=sort, range_key=range_key, section=section,
    )
    return HTMLResponse(
        templates.page_shell("Search · Integuide AI News", body, active="archive"),
        status_code=429,
        headers={"Retry-After": "60"},
    )


_DATE_PATH_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


async def _issue_for_date(session: AsyncSession, value: str) -> Issue | None:
    """The visible edition of a ``YYYY-MM-DD`` (Sydney) date, or None."""
    # YYYY-MM-DD only: fromisoformat also takes "20261007" and week dates.
    if not _DATE_PATH_RE.match(value):
        return None
    try:
        day = date.fromisoformat(value)
    except ValueError:
        return None
    return (
        await session.execute(
            select(Issue).where(*_visible_conditions(), Issue.run_date == day)
            .order_by(desc(Issue.sent_at)).limit(1)
        )
    ).scalars().first()


async def _find_edition(session: AsyncSession, id_or_date: str) -> Issue | None:
    """One visible edition by its UUID or its ``YYYY-MM-DD`` date, or None."""
    try:
        issue_uuid = uuid.UUID(id_or_date)
    except ValueError:
        return await _issue_for_date(session, id_or_date)
    return (
        await session.execute(
            select(Issue).where(Issue.id == issue_uuid, *_visible_conditions())
        )
    ).scalars().first()


async def _being_sent(session: AsyncSession, issue_id: str) -> bool:
    """Is ``issue_id`` today's (or yesterday's) edition, built but not yet
    public? A subscriber's email links its own edition page, and every sender
    commits SENT only after the whole broadcast (about 25 seconds for ~125
    subscribers in 2026-11), so an early opener's link would otherwise read "not
    found". This reads no edition content, only that the row exists: the id
    is unguessable and reaches nobody before the send. An older unsent row
    (a husk, a long-held review) and a SENT edition under the visibility
    floor stay a plain 404."""
    row = (
        await session.execute(
            select(Issue.status, Issue.run_date).where(Issue.id == uuid.UUID(issue_id))
        )
    ).first()
    if row is None or row.status in (IssueStatus.SENT, IssueStatus.EXPIRED):
        # EXPIRED: a hold that ended unsent. It will never be public.
        return False
    return row.run_date >= config.editorial_today() - timedelta(days=1)


async def _edition_for_date(session: AsyncSession, value: str):
    """``/archive/2026-10-07`` → a redirect to that (Sydney) date's edition.
    A guessable, citable address for people and AI assistants; the UUID page
    stays canonical. Anything else that isn't a UUID is a 404, as before."""
    issue = await _issue_for_date(session, value)
    if issue is None:
        return _not_found()
    return RedirectResponse(f"/archive/{issue.id}", status_code=302)


_NO_SUCH_EDITION = "That edition doesn't exist (or hasn't been sent)."


def _not_found() -> HTMLResponse:
    """The site's one not-found page (``templates.render_not_found``), saying
    it was an edition that is missing."""
    return HTMLResponse(
        templates.not_found_page(_NO_SUCH_EDITION, active="archive"), status_code=404,
    )


# --- JSON endpoints ---------------------------------------------------------


@router.get("/api/archive", response_model=ArchiveResponse)
async def api_archive(response: Response, session: AsyncSession = Depends(get_session, scope="function")):
    # Return the model (not a JSONResponse) so response_model documents + validates
    # the shape; set the cache header on the injected Response to keep the 5-min
    # public cache the bare JSONResponse used to carry.
    issues = await _sent_issues(session)
    response.headers["Cache-Control"] = _PUBLIC_CACHE
    return ArchiveResponse(
        issues=[
            IssueSummary(
                id=str(i.id),
                run_date=i.run_date.isoformat(),
                subject=i.subject,
                item_count=i.item_count,
                sent_at=i.sent_at.isoformat() if i.sent_at else None,
            )
            for i in issues
        ]
    )


@router.get("/api/archive/search", response_model=ArchiveSearchResponse)
async def api_archive_search(
    request: Request,
    response: Response,
    q: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session, scope="function"),
    sort: Annotated[str | None, Query()] = None,
    range_: Annotated[str | None, Query(alias="range")] = None,
    page: Annotated[str | None, Query()] = None,
    section: Annotated[str | None, Query()] = None,
):
    """The archive search as JSON: the parsed terms (with the synonyms each
    expanded to), then one page of the matching editions in ``sort`` order
    (newest first by default), each with the passages that matched
    (plain-text snippets, no highlighting markup), and on a miss caused by
    a word the archive never uses, a corrected ``suggestion`` query."""
    query = _query_param(q)
    sort, range_key, section, page_n = _search_options(sort, range_, section, page)
    response.headers["Cache-Control"] = _PUBLIC_CACHE
    if not query:
        return ArchiveSearchResponse(query="", terms=[], total=0, results=[], sort=sort,
                                     section=section)
    if not _search_limiter.allow(_client_ip(request)):
        return JSONResponse(
            {"detail": "Too many searches — try again in a minute."},
            status_code=429, headers={"Retry-After": "60"},
        )
    result = await _run_search(session, query, sort, range_key, section, page_n)
    return ArchiveSearchResponse(
        query=result.query,
        terms=[
            ArchiveSearchTerm(term=t.raw, phrase=t.phrase, variants=list(t.variants))
            for t in result.terms
        ],
        total=result.total,
        sort=result.sort,
        section=result.section,
        suggestion=result.suggestion,
        page=page_n,
        has_more=result.remaining > 0,
        date_from=result.date_from.isoformat() if result.date_from else None,
        date_to=result.date_to.isoformat() if result.date_to else None,
        results=[
            ArchiveSearchResult(
                id=h.doc.issue_id,
                run_date=h.doc.run_date.isoformat(),
                subject=h.doc.subject,
                score=h.score,
                matches=[
                    ArchiveSearchMatch(
                        kind=ph.passage.kind,
                        label=ph.passage.label,
                        heading=ph.passage.heading,
                        url=ph.passage.url,
                        # "" when it would only repeat the heading above it.
                        snippet="" if ph.repeats_heading else ph.plain,
                    )
                    for ph in h.hits
                ],
                more_matches=h.more,
            )
            for h in result.editions
        ],
    )


async def _latest_edition(session: AsyncSession) -> tuple[Issue, list[Item]] | None:
    issues = await _sent_issues(session, limit=1)
    return (issues[0], await _ordered_items(session, issues[0])) if issues else None


# The landing page's empty "Latest issue" slots, each filled once.
_TODAY_SLOTS = (
    '<section id="today" class="today reveal" style="--i:2" hidden>',
    '<p class="meta" id="today-date"></p>',
    '<h2 class="today-head" id="today-subject">Latest edition</h2>',
    '<a id="today-link" href="/archive">',
    '<div id="today-body"></div>',  # last, so the edition's own markup is never rescanned
)


def render_home(page: str, issue: Issue, items: list[Item]) -> str:
    """index.html with "Latest issue" filled in server-side.

    This used to happen in the browser (a fetch of /api/latest), so the raw
    HTML Googlebot fetched had no link to any edition. The home page is the
    most-crawled news URL, and on 2026-10-17 most editions under a month old
    were still unindexed, half of them never crawled; a plain link from here
    gets each new edition found on the next crawl of /.
    """
    if any(page.count(slot) != 1 for slot in _TODAY_SLOTS):
        logger.error("index.html no longer has the Today's Issue slots; serving it unfilled")
        return page
    d = issue.run_date
    subject = html_escape(_headline(issue) or "Latest edition")
    fills = (
        '<section id="today" class="today reveal" style="--i:2">',
        f'<p class="meta" id="today-date">{d:%A} {d.day} {d:%B %Y}</p>',
        f'<h2 class="today-head" id="today-subject">{subject}</h2>',
        f'<a id="today-link" href="/archive/{issue.id}">',
        f'<div id="today-body">'
        f"{templates.render_issue_body(issue, items, releases_link=True, funding_link=True)}"
        "</div>",
    )
    for slot, fill in zip(_TODAY_SLOTS, fills):
        page = page.replace(slot, fill)
    return page


# GET and HEAD: uptime monitors probe / with HEAD (see server/routes.py). HEAD
# answers headers only, without a DB read. If reading or rendering the edition
# fails, the page is served with the section hidden, which is what the old
# browser-side fetch did on an error.
@router.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def index(request: Request, session: AsyncSession = Depends(get_session, scope="function")):
    if request.method == "HEAD":
        return HTMLResponse("")
    page = templates.fill_home_podcast_link(Path(STATIC_DIR, "index.html").read_text(encoding="utf-8"))
    cache = _PUBLIC_CACHE
    try:
        latest = await _latest_edition(session)
        if latest is not None:
            page = render_home(page, *latest)
    except Exception:
        logger.exception("home page: Today's Issue failed; serving the page without it")
        cache = "no-store"  # a transient failure must not be cached; the next load retries
    return HTMLResponse(page, headers={"Cache-Control": cache})


def _edition_json(issue: Issue, items: list[Item]) -> LatestIssue:
    """One edition as the JSON API returns it, in both shapes we render it in.

    ``text`` is the plain-text digest body from ``render_issue_text``, the
    renderer that builds the email, ending at the AI caveat: the reply /
    forward / archive / unsubscribe footer is for a mailbox, and an API
    response has none (until 2026-11-11 the text ended "Just reply to this
    email"). ``html`` is the same edition through ``templates.render_issue_body``,
    the renderer behind the archive's single-issue page: content only, no page
    chrome."""
    return LatestIssue(
        id=str(issue.id),
        run_date=issue.run_date.isoformat(),
        subject=issue.subject,
        sent_at=issue.sent_at.isoformat() if issue.sent_at else None,
        text=render_issue_text(issue, items, email_footer=False),
        html=templates.render_issue_body(issue, items),
    )


@router.get("/api/latest", response_model=LatestIssueResponse)
async def api_latest(response: Response, session: AsyncSession = Depends(get_session, scope="function")):
    """The most recent sent edition as plain text and as HTML (``_edition_json``).
    ``issue`` is ``None`` before the first send."""
    response.headers["Cache-Control"] = _PUBLIC_CACHE
    latest = await _latest_edition(session)
    if latest is None:
        return LatestIssueResponse(issue=None)
    return LatestIssueResponse(issue=_edition_json(*latest))


# Declared after /api/archive/search on purpose: routes match in order, and
# "search" would otherwise be read as an edition id.
@router.get("/api/archive/{id_or_date}", response_model=LatestIssueResponse)
async def api_archive_edition(
    id_or_date: str, response: Response,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    """One sent edition, by the ``id`` that ``/api/archive`` lists or by its
    ``YYYY-MM-DD`` date (the Sydney calendar date the edition is for), in the
    same shape as ``/api/latest``. 404 when there is no such edition."""
    issue = await _find_edition(session, id_or_date)
    if issue is None:
        return JSONResponse({"detail": "No edition with that id or date."}, status_code=404)
    response.headers["Cache-Control"] = _PUBLIC_CACHE
    return LatestIssueResponse(issue=_edition_json(issue, await _ordered_items(session, issue)))


register_feature("archive", router)
