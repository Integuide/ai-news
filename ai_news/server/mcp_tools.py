"""The MCP server's tools — the archive, editions and raw feed for AI assistants.

Read-only views over the same public data the site serves (``/archive``,
``/api/archive/search``, ``/api/latest``, ``/api/raw``), shaped for a model
rather than a browser. ``server/mcp_routes.py`` speaks the protocol and
dispatches here; each handler takes a session and the validated arguments and
returns a ``ToolResult``.

Result shape: a handler returns the readable text the model answers from (an
edition in full, search hits with snippets) and a dict of compact stable
identifiers (dates, titles, links) a later call can reuse. On the wire the
text is ``content`` AND the ``text`` field of ``structuredContent``
(``mcp_routes._call_tool``), because a client may hand its model either
channel: Claude Code builds the result from ``structuredContent`` alone, and
until 2026-11-11 that was ids only: a search came back as a count and an
empty list, an edition as its headlines. A client that shows both (ChatGPT)
reads the text twice; that is the price of every client getting it once.

The archive is the digest's own record of what happened in AI, day by day,
since mid-2026 — the tools steer the model there first. The raw feed (every
AI-related item ingested, uncurated) is offered too, labelled as the noisier
source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from starlette.concurrency import run_in_threadpool

from ai_news import archive_search, config
from ai_news.digest import (
    RELEASES_HEADING,
    _issue_quick_takes,
    _issue_releases,
    _ordered_items,
    _quick_take_attribution,
    _release_line_text,
    render_issue_text,
)
from ai_news.mcp_events import edition_title, edition_url
from ai_news.models import Issue, Item
from ai_news.raw_feed import _snippet_under, display_title, relatedness_clause
from ai_news.sources.base import to_utc
from server import archive_routes

LIST_MAX = 100
# A month's editions in one call ("what happened in July?" — 31 days).
LIST_DEFAULT = 31
# list_editions with detail="summaries" carries every story's why-it-matters
# blurb: a week by default, a month at most, in one call.
SUMMARIES_MAX = 31
SUMMARIES_DEFAULT = 7
RAW_MAX_ITEMS = 200   # per page
RAW_DEFAULT_ITEMS = 50
RAW_MAX_HOURS = 7 * 24
RAW_MAX_PAGE = 1000
# A quick take in list_editions' summaries: the post's opening line, cut here.
TAKE_OPENING_MAX_CHARS = 200

SITE = "Integuide AI News"
# Said wherever a date appears: the edition calendar is Sydney's
# (config.editorial_today), so a launch late on 30 September in the US is in
# the 1 October edition — a connector test (2026-10-07) had to guess.
DATES_NOTE = (
    "Edition dates are Sydney calendar dates: an edition goes out around 09:00-10:00 "
    "Sydney time (the previous day in Europe and the Americas) and covers roughly "
    "the previous day's news."
)
# What the answers come from, said once, in the tool a "what's new?" reaches
# first. Every description opens with the question it answers and says what it
# isn't for, as OpenAI's metadata guide asks; our name comes after
# (docs/mcp.md, "The first line").
ABOUT = (
    f"{SITE} (news.integuide.com), a daily digest of important AI "
    "developments: frontier model releases, notable research, AI companies, "
    "policy, safety and governance"
)


class ToolInputError(ValueError):
    """Bad arguments: reported to the model as a tool error it can fix."""


@dataclass
class ToolResult:
    text: str
    structured: dict = field(default_factory=dict)
    is_error: bool = False


# --- argument helpers -------------------------------------------------------------


def _date_arg(args: dict, key: str) -> date | None:
    raw = args.get(key)
    if raw in (None, ""):
        return None
    if not isinstance(raw, str):
        raise ToolInputError(f"{key} must be a date string (YYYY-MM-DD)")
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        raise ToolInputError(f"{key} must be a date in YYYY-MM-DD form, got {raw!r}") from None


def _int_arg(args: dict, key: str, default: int, lo: int, hi: int) -> int:
    raw = args.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ToolInputError(f"{key} must be a whole number")
    try:
        n = int(raw)
    except ValueError:
        raise ToolInputError(f"{key} must be a whole number") from None
    return max(lo, min(hi, n))


def _enum_arg(args: dict, key: str, allowed, default: str = "") -> str:
    raw = args.get(key)
    if raw in (None, ""):
        return default
    if raw not in allowed:
        raise ToolInputError(f"{key} must be one of: {', '.join(allowed)}")
    return raw


def _range(args: dict) -> tuple[date | None, date | None]:
    start, end = _date_arg(args, "from_date"), _date_arg(args, "to_date")
    if start and end and start > end:
        raise ToolInputError("from_date is after to_date")
    return start, end


# --- shared rendering ---------------------------------------------------------------


def _edition_ref(issue: Issue) -> dict:
    return {"date": issue.run_date.isoformat(), "title": edition_title(issue), "url": edition_url(issue)}


VIBES_HEADING = (
    "CLAUDE'S VIBES (the digest's closing opinion column, written for Integuide AI News; "
    "attribute its views to the digest)"
)


def _edition_text(issue: Issue, items: list[Item]) -> str:
    """The edition as the email's text part reads it (the same renderer as
    ``/api/latest``), ending at the AI caveat — the reply / forward /
    unsubscribe footer is for a mailbox, not an assistant."""
    text = render_issue_text(issue, items, email_footer=False).rstrip()
    # The closing column is the digest's opinion piece; under its bare name
    # an assistant (Claude especially) can read it as its own view.
    text = text.replace("\nCLAUDE'S VIBES\n", "\n" + VIBES_HEADING + "\n", 1)
    return (f"Edition of {issue.run_date.isoformat()} (Sydney date) — {edition_url(issue)}"
            f"\n\n{text}\n")


async def _edition_result(session: AsyncSession, issue: Issue) -> ToolResult:
    items = await _ordered_items(session, issue)
    return ToolResult(
        _edition_text(issue, items),
        {
            **_edition_ref(issue),
            "stories": [{"title": it.title, "source_url": it.url} for it in items],
        },
    )


# --- tools ---------------------------------------------------------------------------


async def get_latest_edition(session: AsyncSession, args: dict) -> ToolResult:
    issues = await archive_routes._sent_issues(session, limit=1)
    if not issues:
        return ToolResult("No edition has been published yet.", {"date": None})
    return await _edition_result(session, issues[0])


async def get_edition(session: AsyncSession, args: dict) -> ToolResult:
    day = _date_arg(args, "date")
    if day is None:
        raise ToolInputError("date is required (YYYY-MM-DD)")
    issue = (
        await session.execute(
            select(Issue).where(*archive_routes._visible_conditions(), Issue.run_date == day)
            .order_by(desc(Issue.sent_at)).limit(1)
        )
    ).scalars().first()
    if issue is not None:
        return await _edition_result(session, issue)
    # No edition that day (a skipped day, or outside the archive): name the
    # nearest ones so the model can try again without guessing.
    before = (
        await session.execute(
            select(Issue.run_date).where(*archive_routes._visible_conditions(), Issue.run_date < day)
            .order_by(desc(Issue.run_date)).limit(1)
        )
    ).scalar()
    after = (
        await session.execute(
            select(Issue.run_date).where(*archive_routes._visible_conditions(), Issue.run_date > day)
            .order_by(Issue.run_date).limit(1)
        )
    ).scalar()
    near = [d.isoformat() for d in (before, after) if d]
    hint = f" Nearest editions: {', '.join(near)}." if near else ""
    return ToolResult(
        f"There is no edition for {day.isoformat()}.{hint}",
        {"date": None, "nearest": near},
    )


def _release_name(e: dict) -> str:
    """``Name (kind)``: one release in the headline timeline."""
    name = " ".join(str(e.get("name") or "").split()) or e["url"]
    kind = " ".join(str(e.get("kind") or "").split())
    return f"{name} ({kind})" if kind else name


def _take_opening(qt: dict) -> str:
    """A quick take's opening line in quotes, "…" where the post goes on."""
    lines = [" ".join(ln.split()) for ln in str(qt.get("quote") or qt.get("title") or "").split("\n")]
    lines = [ln for ln in lines if ln]
    if not lines:
        return ""
    first = lines[0]
    if len(first) > TAKE_OPENING_MAX_CHARS:
        first = first[:TAKE_OPENING_MAX_CHARS].rsplit(" ", 1)[0]
    elif len(lines) == 1:
        return f'"{first}"'
    return f'"{first} …"'


async def list_editions(session: AsyncSession, args: dict) -> ToolResult:
    start, end = _range(args)
    detail = _enum_arg(args, "detail", ("headlines", "summaries"), "headlines")
    if detail == "summaries":
        limit = _int_arg(args, "limit", SUMMARIES_DEFAULT, 1, SUMMARIES_MAX)
    else:
        limit = _int_arg(args, "limit", LIST_DEFAULT, 1, LIST_MAX)
    stmt = select(Issue).where(*archive_routes._visible_conditions())
    if start:
        stmt = stmt.where(Issue.run_date >= start)
    if end:
        stmt = stmt.where(Issue.run_date <= end)
    issues = (
        await session.execute(stmt.order_by(desc(Issue.run_date), desc(Issue.sent_at)).limit(limit + 1))
    ).scalars().all()
    more = len(issues) > limit
    issues = issues[:limit]
    if not issues:
        return ToolResult("No editions in that date range.", {"editions": [], "has_more": False})
    items = await archive_routes._items_by_issue(session, issues)
    lines = []
    for issue in issues:
        lines.append(f"{issue.run_date.isoformat()} — {edition_title(issue)}")
        lines.append(f"  {edition_url(issue)}")
        for it in items[issue.id]:
            lines.append(f"  - {it.title}")
            if detail == "summaries":
                if it.blurb:
                    lines.append(f"    {' '.join(it.blurb.split())}")
                lines.append(f"    source: {it.url}")
        # The Notable AI Releases register and the quick takes are not items:
        # without them "what shipped this week?" had no answer over a period
        # (a week of summaries named none of that week's releases).
        releases = _issue_releases(issue)
        if releases and detail == "summaries":
            lines.append(f"  {RELEASES_HEADING}:")
            for e in releases:
                lines += [f"  {ln}" for ln in _release_line_text(e)]
        elif releases:
            lines.append("  Released: " + "; ".join(_release_name(e) for e in releases))
        takes = _issue_quick_takes(issue) if detail == "summaries" else []
        if takes:
            lines.append("  Quick takes:")
            for qt in takes:
                lines.append(f"  - {_take_opening(qt)} {_quick_take_attribution(qt)}".rstrip())
                lines.append(f"    {qt['url']}")
        lines.append("")
    if more:
        cap = SUMMARIES_MAX if detail == "summaries" else LIST_MAX
        lines.append(
            f"More editions match; narrow the dates (the oldest shown is "
            f"{issues[-1].run_date.isoformat()}) or raise limit (max {cap})."
        )
    return ToolResult(
        "\n".join(lines).rstrip() + "\n",
        {"editions": [_edition_ref(i) for i in issues], "has_more": more},
    )


def _passage_lines(ph: archive_search.PassageHit, terms) -> list[str]:
    """One passage under its edition: label + heading, what it says, its link."""
    p = ph.passage
    lines = [f"  [{p.label}] {p.heading}".rstrip()]
    if p.kind == "release":
        # The register line whole, wherever the hit fell: the figures (kind,
        # Artificial Analysis score, cost), then the note. "When did X launch
        # and what does it cost" is then one call.
        if p.meta:
            lines.append(f"    {p.meta}")
        if p.body:
            lines.append("    " + "".join(seg for seg, _ in archive_search.snippet(p.body, terms)))
    else:
        if p.kind == "take" and p.meta:   # a quote is only citable with its author
            lines.append(f"    — {p.meta}")
        core = " ".join(ph.plain.replace("…", " ").split())
        # Skipped when it would only repeat a line printed above (a hit in
        # the heading of a passage with no body; a take found by its author).
        if not ph.repeats_heading and core != " ".join(p.meta.split()):
            lines.append(f"    {ph.plain}")
    if p.url:
        lines.append(f"    source: {p.url}")
    return lines


async def search_archive(session: AsyncSession, args: dict) -> ToolResult:
    raw = args.get("query")
    if raw is not None and not isinstance(raw, str):
        raise ToolInputError("query must be a string")
    words = " ".join((raw or "").split())
    sort = _enum_arg(args, "sort", archive_search.SORTS, archive_search.SORTS[0])
    section = _enum_arg(args, "section", tuple(archive_search.SECTIONS))
    page = _int_arg(args, "page", 1, 1, archive_routes._SEARCH_MAX_PAGE)
    start, end = _range(args)
    # No words is a listing, when something bounds it: a section's passages
    # per edition (section="releases" + dates = the release register over a
    # period, which no guessed word finds), or the editions in a date range.
    if not words and not (section or start or end):
        raise ToolInputError(
            "query is required (to list without words, give a section and/or from_date / to_date)")
    # The dates ride the query as the search's own operators (after: is
    # inclusive, before: exclusive — hence the day after to_date).
    ops = []
    if start:
        ops.append(f"after:{start.isoformat()}")
    if end and end < date.max:  # date.max + 1 day overflows; it bounds nothing anyway
        ops.append(f"before:{(end + timedelta(days=1)).isoformat()}")
    room = archive_search.QUERY_MAX_CHARS - sum(len(o) + 1 for o in ops)
    query = " ".join([words[:room], *ops]).strip()
    corpus = await archive_routes._search_corpus(session)
    result = await run_in_threadpool(
        archive_search.search, corpus, query, sort=sort, section=section, browse=True,
        offset=(page - 1) * archive_search.PAGE_SIZE,
    )
    shown_from = result.offset + 1
    has_more = result.remaining > 0
    # What was searched, said on a hit and on a miss: a miss inside a date
    # range or one section is not "never covered", and the model must not
    # report it as such.
    noun = archive_search.SECTIONS[section][1] if section else ""
    when = ""
    if start or end:
        when = (f" between {start.isoformat()} and {end.isoformat()}" if start and end
                else f" since {start.isoformat()}" if start
                else f" up to {end.isoformat()}")
    # No words (or none that parse) over a section or a date range: a listing.
    listing = not result.terms and bool(section or result.dates.bounded)
    lines = []
    if not result.editions and result.total:
        # Past the last page is not a miss: "No editions match" here had the
        # model report a 43-edition topic as never covered (2026-11-11).
        n, size = result.total, archive_search.PAGE_SIZE
        what = (f"edition{'s' if n != 1 else ''}" + (f" with {noun}" if noun else "") if listing
                else f"edition{' matches' if n == 1 else 's match'}")
        lines.append(f"Page {page} is past the end: {n} {what}, {size} per page, "
                     f"so the last page is {-(-n // size)}.")
    elif not result.editions:
        scope = f" in {noun}" if noun else ""
        if listing:
            lines.append(f"No edition has {noun}{when}." if noun else f"There are no editions{when}.")
        else:
            lines.append(f"No editions match {words!r}{scope}{when}.")
        if result.term_counts:
            # Words are ANDed, and a model writes "EU AI Act enforcement
            # news": say which words exist on their own, so the retry keeps
            # the right ones. (Never drop words for it: the hint is honest,
            # a silently rewritten query is not.)
            counts = ", ".join(
                (f'"{t.raw}"' if t.phrase else f"'{t.raw}'") + f" {n}" for t, n in result.term_counts)
            if any(n for _, n in result.term_counts):
                within = f" ({(scope + when).strip()})" if scope or when else ""
                lines.append(
                    "Every word must appear in the same edition, and no edition has them all. "
                    f"Editions with each word on its own{within}: {counts}. "
                    "Search again with the one to three most specific words.")
            else:
                lines.append(f"None of these words appears in any edition{scope}{when}: {counts}.")
        if noun or when:
            lines.append("Widen the search (drop section or dates) to check the whole archive.")
        if result.suggestion:
            lines.append(f"Did you mean: {result.suggestion}")
    else:
        showing = (f"showing {shown_from}–{result.offset + len(result.editions)} "
                   f"({result.sort} first).")
        if listing:
            lines.append(f"{result.total} edition(s){f' with {noun}' if noun else ''}{when}; {showing}")
            if not noun:
                lines.append("No search words or section were given, so these are the editions in "
                             "the range; list_editions gives each one's headlines.")
        else:
            lines.append(f"{result.total} edition(s) match; {showing}")
        lines.append("")
        for hit in result.editions:
            doc = hit.doc
            url = f"{config.APP_BASE_URL}/archive/{doc.issue_id}"
            title = archive_routes._SUBJECT_PREFIX_RE.sub("", doc.subject or "").strip()
            lines.append(f"{doc.run_date.isoformat()} — {title}")
            lines.append(f"  {url}")
            for ph in hit.hits:
                lines += _passage_lines(ph, result.terms)
            if hit.more:
                lines.append(f"  (+{hit.more} more{'' if listing else ' matching passage(s)'}"
                             " — get_edition for the whole edition)")
            lines.append("")
        if has_more:
            lines.append(f"More results: call again with page={page + 1}.")
    structured = {
        "total": result.total,
        "page": page,
        "has_more": has_more,
        "results": [
            {
                "date": h.doc.run_date.isoformat(),
                "title": archive_routes._SUBJECT_PREFIX_RE.sub("", h.doc.subject or "").strip(),
                "url": f"{config.APP_BASE_URL}/archive/{h.doc.issue_id}",
            }
            for h in result.editions
        ],
    }
    if result.suggestion:
        structured["suggestion"] = result.suggestion
    return ToolResult("\n".join(lines).rstrip() + "\n", structured)


def _utc_stamp(dt: datetime | None) -> str:
    return to_utc(dt).strftime("%Y-%m-%d %H:%M UTC") if dt else ""


async def get_raw_feed(session: AsyncSession, args: dict) -> ToolResult:
    hours = _int_arg(args, "hours", 24, 1, RAW_MAX_HOURS)
    limit = _int_arg(args, "limit", RAW_DEFAULT_ITEMS, 1, RAW_MAX_ITEMS)
    # Paged: a 48h window holds 500+ items, and with a cap and no page the
    # rest was unreachable — ChatGPT told the 2026-10-18 demo recording its
    # list was incomplete. The window slides between calls, so a page can
    # shift by an item if one ages out meanwhile (ingest is once a day: rare).
    page = _int_arg(args, "page", 1, 1, RAW_MAX_PAGE)
    offset = (page - 1) * limit
    span = f"{hours} hour{'s' if hours != 1 else ''}"
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=hours)
    # The window in absolute terms: a model left to work out "now" itself got
    # it wrong (ChatGPT, 2026-10-11 21:30 UTC, took the Sydney date — already
    # 12 Oct — for UTC and reported a correctly-included item as outside it).
    window_text = f"since {_utc_stamp(cutoff)}; it is now {_utc_stamp(now)}"
    window = (relatedness_clause(), Item.fetched_at >= cutoff)
    total = (await session.execute(select(func.count(Item.id)).where(*window))).scalar_one()
    items = (
        await session.execute(
            select(Item).where(*window)
            .options(selectinload(Item.source))
            # id last: scores are integers and tie constantly, and OFFSET paging
            # needs a total order or pages overlap and skip.
            .order_by(desc(Item.relevance_score), desc(Item.fetched_at), desc(Item.id))
            .offset(offset).limit(limit)
        )
    ).scalars().all()
    if not items and total:
        last_page = -(-total // limit)
        return ToolResult(
            f"Page {page} is past the end: the last {span} ({window_text}) hold {total} "
            f"AI-related item(s), {limit} per page, so the last page is {last_page}.",
            {"items": [], "total": total, "page": page, "has_more": False},
        )
    if not items:
        # Ingest runs in the morning pipeline, once a day — most short
        # windows are empty by design, and a bare "no items" read as a broken
        # filter (2026-10-07 connector test). Say when the last fetch was.
        last = (await session.execute(select(func.max(Item.fetched_at)))).scalar()
        text = (f"No AI-related items were fetched in the last {span} ({window_text}). The feed is "
                f"ingested once a day, early in the Sydney morning")
        text += f"; the most recent fetch was {_utc_stamp(last)}." if last else "."
        if hours < 24:
            text += " Try hours=24."
        return ToolResult(text, {"items": [], "total": 0, "page": page, "has_more": False})
    through = offset + len(items)
    if page > 1:
        shown = f"Items {offset + 1}–{through} of {total}"
    else:
        shown = f"{len(items)} of {total}" if total > len(items) else f"{len(items)}"
    lines = [
        f"{shown} AI-related item(s) fetched in the last {span} ({window_text}), most relevant first. "
        "Uncurated: candidates the digest's editor had not (yet) vetted, from sources of "
        "every quality — check the source before relying on one. Relevance is the digest "
        f"scorer's 0-100 rating; {config.RELEVANCE_THRESHOLD}+ makes an item a candidate "
        "for the curated digest.",
        "",
    ]
    for it in items:
        source = it.effective_source_name or ""
        published = to_utc(it.published_at).date().isoformat() if it.published_at else ""
        title = display_title(it)
        lines.append(f"- {title}")
        lines.append(f"  {it.url}")
        meta = " · ".join(x for x in (
            source,
            f"published {published}" if published else "",
            f"fetched {_utc_stamp(it.fetched_at)}",
            f"relevance {it.relevance_score}",
        ) if x)
        lines.append(f"  {meta}")
        # As in the raw-feed email: an X post's title IS its opening text, so
        # a snippet that only repeats it is the same words read twice.
        snippet = _snippet_under(it, title)
        if snippet:
            lines.append(f"  {snippet}")
    has_more = total > through
    if has_more:
        lines += ["", f"{total - through} more below these: call again with page={page + 1} "
                      "(same hours and limit) for the next ones."]
    return ToolResult(
        "\n".join(lines) + "\n",
        {"items": [{"title": display_title(it), "url": it.url} for it in items],
         "total": total, "page": page, "has_more": has_more},
    )


# --- definitions -----------------------------------------------------------------------

_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}

_DATE_PROP = {"type": "string", "format": "date"}
_RANGE_PROPS = {
    "from_date": {**_DATE_PROP, "description": "Earliest edition date to include (YYYY-MM-DD)."},
    "to_date": {**_DATE_PROP, "description": "Latest edition date to include (YYYY-MM-DD)."},
}
_EDITION_REF_SCHEMA = {
    "type": "object",
    "properties": {
        "date": {"type": "string"},
        "title": {"type": "string"},
        "url": {"type": "string"},
    },
    "required": ["date", "title", "url"],
}
# Every non-error result carries its readable answer here as well as in
# `content` (Claude Code hands its model `structuredContent` only).
_TEXT_PROP = {"type": "string", "description": "The whole answer as readable text."}
_EDITION_OUTPUT = {
    "type": "object",
    "properties": {
        "text": _TEXT_PROP,
        "date": {"type": ["string", "null"]},
        "title": {"type": "string"},
        "url": {"type": "string"},
        "stories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "source_url": {"type": "string"}},
                "required": ["title", "source_url"],
            },
        },
        "nearest": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["date"],
}

TOOLS: dict[str, dict] = {
    "get_latest_edition": {
        "handler": get_latest_edition,
        "definition": {
            "name": "get_latest_edition",
            "title": "Get the latest AI news",
            "description": (
                "Use this when the user asks what's new, what's happening or what matters "
                f"in AI right now. Returns the newest edition of {ABOUT}. Each story has a "
                "short explanation of why it matters and links to its sources, and the "
                "edition adds notable model releases, quick takes and follow-ups on earlier "
                "stories. One edition is published each morning, Sydney time, and the reply "
                "states its date. It is a curated selection, not every AI story. For one "
                "topic, company or model use search_archive; for several days or longer "
                "use list_editions. Not for news outside AI."
            ),
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "outputSchema": _EDITION_OUTPUT,
            "annotations": {"title": "Get the latest AI news", **_READ_ONLY},
        },
    },
    "get_edition": {
        "handler": get_edition,
        "definition": {
            "name": "get_edition",
            "title": "Get the AI news for a date",
            "description": (
                "Use this when the user asks what happened in AI on a particular day, or to "
                "read in full a day found with search_archive or list_editions. Returns the "
                f"{SITE} edition published on that date: its stories, why each matters and "
                "links to their sources. The archive starts in mid-2026; if there is no "
                "edition that day, the nearest dates are returned. Not for news outside AI. "
                f"{DATES_NOTE}"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"date": {**_DATE_PROP, "description": "The edition's date (YYYY-MM-DD)."}},
                "required": ["date"],
                "additionalProperties": False,
            },
            "outputSchema": _EDITION_OUTPUT,
            "annotations": {"title": "Get the AI news for a date", **_READ_ONLY},
        },
    },
    "list_editions": {
        "handler": list_editions,
        "definition": {
            "name": "list_editions",
            "title": "List what happened in AI over a period",
            "description": (
                "Use this when the user asks what happened in AI over a period (\"what "
                "happened in AI in October?\", \"the big AI stories last week\"). Returns a "
                f"timeline, newest first: each day's {SITE} edition with its headlines and "
                "the models released that day. With detail=\"summaries\" each story also "
                "carries its one-paragraph why-it-matters summary and source link, so a week "
                "or a month is one call instead of a get_edition per day. The archive starts "
                f"in mid-2026. Not for news outside AI. {DATES_NOTE}"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    **_RANGE_PROPS,
                    "detail": {
                        "type": "string", "enum": ["headlines", "summaries"],
                        "description": (
                            "headlines (default): each edition's headlines. summaries: also "
                            "each story's why-it-matters summary and source link."
                        ),
                    },
                    "limit": {
                        "type": "integer", "minimum": 1, "maximum": LIST_MAX,
                        "description": (
                            f"Most editions to return (default {LIST_DEFAULT}; with summaries "
                            f"default {SUMMARIES_DEFAULT}, max {SUMMARIES_MAX})."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "text": _TEXT_PROP,
                    "editions": {"type": "array", "items": _EDITION_REF_SCHEMA},
                    "has_more": {"type": "boolean"},
                },
                "required": ["editions", "has_more"],
            },
            "annotations": {"title": "List what happened in AI over a period", **_READ_ONLY},
        },
    },
    "search_archive": {
        "handler": search_archive,
        "definition": {
            "name": "search_archive",
            "title": "Search past AI news",
            "description": (
                "Use this when the user asks when something happened in AI, what happened "
                "with an AI company, model, law or topic, or how an AI story developed. "
                f"Full-text search over every daily edition of {SITE} since mid-2026: the "
                "stories the digest covered, not all AI news. Not for news outside AI, or "
                "for how to use or build with AI. Words are ANDed, "
                "\"quoted phrases\" match exactly, and common synonyms are included "
                "(e.g. regulation also finds legislation). Results are editions with the "
                "matching passages and their source links. Use section to search only "
                "releases (e.g. when a model launched — a release is listed in the edition "
                "published within about two days of it), stories, quick takes, check-ins "
                "or the Vibes column. Leave query empty and set section and/or dates to "
                f"list everything in a period, e.g. every release in October. {DATES_NOTE}"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", "maxLength": archive_search.QUERY_MAX_CHARS,
                        "description": (
                            "Words or \"quoted phrases\" to find; may be empty when section "
                            "or dates are set."
                        ),
                    },
                    "section": {
                        "type": "string", "enum": list(archive_search.SECTIONS),
                        "description": (
                            "Only search one part of each edition: stories, takes (quick "
                            "takes), releases (Notable AI Releases), checkins (30 Days On / "
                            "Six Months On follow-ups) or vibes (Claude's Vibes column)."
                        ),
                    },
                    **_RANGE_PROPS,
                    "sort": {
                        "type": "string", "enum": list(archive_search.SORTS),
                        "description": "newest (default), oldest, or relevance.",
                    },
                    "page": {
                        "type": "integer", "minimum": 1,
                        "description": f"Results page ({archive_search.PAGE_SIZE} editions each).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "text": _TEXT_PROP,
                    "total": {"type": "integer"},
                    "page": {"type": "integer"},
                    "has_more": {"type": "boolean"},
                    "suggestion": {"type": "string"},
                    "results": {"type": "array", "items": _EDITION_REF_SCHEMA},
                },
                "required": ["total", "page", "has_more", "results"],
            },
            "annotations": {"title": "Search past AI news", **_READ_ONLY},
        },
    },
    "get_raw_feed": {
        "handler": get_raw_feed,
        "definition": {
            "name": "get_raw_feed",
            "title": "Browse recent AI papers, posts and announcements",
            "description": (
                "Use this when the user wants more recent AI items than the curated digest "
                "holds: new papers, blog posts, announcements, forum and X posts from the "
                "last day or week, or a story the digest skipped or hasn't covered yet. "
                f"Returns every AI-related item {SITE} fetched in that time, most relevant "
                "first: uncurated, from sources of every quality, so noisier than "
                "get_latest_edition and search_archive, which answer most questions about AI "
                "news. Not for news outside AI. Sources are fetched once a day, early in the Sydney morning, so "
                "use hours of 24 or more. A busy window holds hundreds of items: the reply "
                "says how many, and page walks through them. Each item shows when it was "
                f"fetched and its relevance: the digest scorer's 0-100 rating "
                f"({config.RELEVANCE_THRESHOLD}+ is a digest candidate; "
                f"{config.RAW_FEED_MIN_SCORE} is this feed's floor)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hours": {
                        "type": "integer", "minimum": 1, "maximum": RAW_MAX_HOURS,
                        "description": "How far back to look, by fetch time (default 24, max 168).",
                    },
                    "limit": {
                        "type": "integer", "minimum": 1, "maximum": RAW_MAX_ITEMS,
                        "description": f"Items per page (default {RAW_DEFAULT_ITEMS}).",
                    },
                    "page": {
                        "type": "integer", "minimum": 1, "maximum": RAW_MAX_PAGE,
                        "description": "Which page of the window's items (default 1), limit items each.",
                    },
                },
                "additionalProperties": False,
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "text": _TEXT_PROP,
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"title": {"type": "string"}, "url": {"type": "string"}},
                            "required": ["title", "url"],
                        },
                    },
                    "total": {"type": "integer"},
                    "page": {"type": "integer"},
                    "has_more": {"type": "boolean"},
                },
                "required": ["items", "total", "page", "has_more"],
            },
            "annotations": {"title": "Browse recent AI papers, posts and announcements", **_READ_ONLY},
        },
    },
}


async def call_tool(session: AsyncSession, name: str, args: dict) -> ToolResult:
    """Run one tool. Bad arguments come back as an error result the model can
    read and correct (the MCP convention for tool-level failures), not as a
    protocol error."""
    tool = TOOLS.get(name)
    if tool is None:
        raise KeyError(name)
    try:
        return await tool["handler"](session, args or {})
    except ToolInputError as exc:
        return ToolResult(f"Invalid arguments: {exc}", {}, is_error=True)
