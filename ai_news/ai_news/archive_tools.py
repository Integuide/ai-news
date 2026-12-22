"""Client-side archive tools — let an LLM call selectively read our own history.

The pipeline's LLM calls have so far used only *server-side* tools (web_search /
web_fetch). This module is the first *client-side* toolkit: small read-only
lookups over the sent-edition archive that run in-process against the DB, so a
model can consult "what have we covered, and when?" on demand instead of us
dumping months of editions into its context.

Built for the check-in writer (``pipeline/checkin.py`` — "30 Days On" needs the
interim coverage of a story) and since attached to the two editorial calls too
(assembly / revise — the "have we covered this before?" and "what did the
maintainer say?" questions both live here).

Contract: :func:`archive_toolkit` returns a :class:`ClientToolkit` — the
Anthropic custom-tool schemas plus a ``{tool_name: async callable}`` dispatch
table whose closures hold the caller's ``AsyncSession``. The provider layer
(``ClaudeProvider._run_tool_loop``) stays DB-free: it just executes the
callables and feeds their string results back as ``tool_result`` blocks.

Trust model: everything these tools return re-enters an LLM prompt, so the
third-party spans (item titles / source names) are ``_fence()``d exactly like
every other surface that shows feed text to a model; our own prose (blurbs,
intros, subjects) and the maintainer's replies stay unfenced (trusted internal
data). Only SENT editions are readable — a draft/in-review issue is not yet
history — with ONE deliberate exception: ``search_ingested`` reads the whole
ingest pool (every AI-related item our feeds brought in, run or not), because
"what happened since" follow-ups routinely arrive in our own feeds below the
edition bar (2026-09-10); it labels each hit as run / never run so a model
can't mistake a shelved item for coverage. It still reads nothing unscored.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Awaitable, Callable

from sqlalchemy import case, func, literal, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news.llm.prompts import _fence
from ai_news.models import Issue, IssueStatus, Item, ReviewComment, ReviewCommentKind
from ai_news.private_note import without_private_note

logger = logging.getLogger(__name__)

# Bounds keeping any single tool result a modest prompt block.
_SEARCH_MAX_RESULTS = 20
_SEARCH_QT_MAX_RESULTS = 10  # matching quick-take cards, listed before items
# The card block renders BEFORE the items and a card entry runs ~350-800 chars
# (quote + attribution + url), so ten matches could eat most of the generic 8k
# cap — exactly on the broad "have we covered this person before?" query that
# also needs the item list. Whole cards over this budget are dropped (with a
# count) rather than truncated mid-entry; the items keep the rest of the cap.
_SEARCH_QT_CHAR_BUDGET = 2500
_SEARCH_SCAN_CAP = 200  # rows fetched before Python-side ranking
_FEEDBACK_MAX_REPLIES = 20
_RESULT_CHAR_CAP = 8000
# get_edition renders a whole edition — items + quote cards + check-in
# sections — and a busy one legitimately exceeds the generic cap (~5 items +
# 5 cards + two 5-story check-ins ≈ 9-10k chars). The check-ins sit last and
# the 07-24 topic-cooldown rule depends on the writer reading them through
# this tool, so the edition result gets its own roomier cap instead of
# silently losing its tail sections.
_EDITION_RESULT_CHAR_CAP = 14000

# When get_edition finds no edition on the exact date, the nearest SENT edition
# within this many days is returned instead (with its real date stated) — the
# model asking for "the edition around June 3rd" shouldn't dead-end on a
# no-publish day.
_EDITION_NEAREST_DAYS = 3


@dataclass
class ClientToolkit:
    """Custom-tool schemas + their in-process async implementations.

    ``pictures`` is the call's ``view_post_images`` tool when the pipeline
    built one (``pipeline.media.picture_toolkit``: an assembly or revise call
    with a post that carries a picture, read or not); its own switch and limit,
    so it rides here beside the archive tools rather than among them."""

    tools: list[dict] = field(default_factory=list)
    dispatch: dict[str, Callable[[dict], Awaitable[str | list]]] = field(default_factory=dict)
    pictures: "ClientToolkit | None" = None


def _cap(text: str, cap: int = _RESULT_CHAR_CAP) -> str:
    if len(text) > cap:
        return text[:cap].rstrip() + "\n… (truncated)"
    return text


def _parse_date(raw) -> date | None:
    if not isinstance(raw, str):
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _item_lines(
    it: Item, *, run_date: date | None = None, position: str = "", include_id: bool = False
) -> list[str]:
    """One archive item rendered for a tool result (fenced third-party spans).

    ``include_id`` adds the item's id line — the check-in writer's target
    edition carries ids so its per-story JSON can reference each story
    (``item_id``) instead of echoing titles/urls we'd have to trust."""
    when = f"{run_date.isoformat()} — " if run_date else ""
    src = it.effective_source_name or "web"
    lines = [f"- {when}{position}{_fence(it.title, limit=300)} — {_fence(src, limit=200)}"]
    if include_id:
        lines.append(f"  item_id: {it.id}")
    if it.blurb:
        lines.append(f"  {it.blurb}")
    lines.append(f"  url: {_fence(it.url, limit=400)}")
    return lines


# --- search_archive -----------------------------------------------------------

_SEARCH_ARCHIVE_TOOL = {
    "name": "search_archive",
    "description": (
        "Keyword-search this digest's own past (already-published) editions. "
        "Returns matching Quick Take quote cards (the shortform quote section) "
        "and In Case You Missed It entries (older pieces we pointed readers "
        "at) first — so it answers whether we already quoted a post or ran a "
        "piece — then "
        "matching news items: publication date, headline, source, our blurb, "
        "and URL, newest first. Use it to find when and how we covered or "
        "quoted something, or whether we covered it at all. Multi-word queries "
        "match entries containing any of the words (more matched words ranks "
        "higher), so prefer distinctive terms (model names, org names, author "
        "handles, or a post's URL) over filler."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Keywords to search for."},
            "since": {
                "type": "string",
                "description": "Optional ISO date (YYYY-MM-DD): only editions on/after it.",
            },
            "until": {
                "type": "string",
                "description": "Optional ISO date (YYYY-MM-DD): only editions on/before it.",
            },
        },
        "required": ["query"],
    },
}

_LIKE_SPECIALS = re.compile(r"([%_\\])")


def _tokens(query: str) -> list[str]:
    """Distinct lowercase search tokens (LIKE-escaped), longest first, capped."""
    words = re.findall(r"[\w.-]+", (query or "").lower())
    seen: list[str] = []
    for w in sorted(set(words), key=len, reverse=True):
        if len(w) >= 2:
            seen.append(_LIKE_SPECIALS.sub(r"\\\1", w))
        if len(seen) >= 8:
            break
    return seen


async def _search_archive(session: AsyncSession, args: dict) -> str:
    tokens = _tokens(args.get("query") or "")
    if not tokens:
        return "No usable search terms — give one or more keywords."
    since = _parse_date(args.get("since"))
    until = _parse_date(args.get("until"))

    conds = []
    for tok in tokens:
        pat = f"%{tok}%"
        conds.append(func.lower(Item.title).like(pat, escape="\\"))
        conds.append(func.lower(Item.blurb).like(pat, escape="\\"))
    stmt = (
        select(Item, Issue.run_date)
        .join(Issue, Item.issue_id == Issue.id)
        .where(Issue.status == IssueStatus.SENT, or_(*conds))
        .options(selectinload(Item.source))
        .order_by(Issue.run_date.desc())
        .limit(_SEARCH_SCAN_CAP)
    )
    if since is not None:
        stmt = stmt.where(Issue.run_date >= since)
    if until is not None:
        stmt = stmt.where(Issue.run_date <= until)
    rows = (await session.execute(stmt)).all()

    # Rank by how many distinct tokens each item hits (the SQL is an OR), then
    # newest first — cheap Python-side precision on top of broad SQL recall.
    def hits(it: Item) -> int:
        text = f"{it.title or ''} {it.blurb or ''}".lower()
        return sum(1 for t in tokens if t.replace("\\", "") in text)

    ranked = sorted(rows, key=lambda r: (hits(r[0]), r[1]), reverse=True)
    ranked = ranked[:_SEARCH_MAX_RESULTS]

    # Quick Take quote cards live as display snapshots on Issue.quick_takes
    # (their items are deliberately detached), so the item query above can
    # never see them — scan the JSON in Python (one small row per edition).
    # Without this the archive denied ever running a card it shipped the day
    # before (2026-08-11), and the post got quoted twice.
    # The same goes for the "In Case You Missed It" entries (Issue.icymi):
    # a repeat there needs a higher bar and a note on what changed since, so
    # "did we run this piece?" must find an entry that shipped there.
    # Scanned in the same pass and rendered in the same card block, labelled
    # by kind.
    # ...and the "Notable AI Releases" lines (Issue.releases): "did we list
    # this release?" is the section's own once-ever rule.
    qt_stmt = (
        select(Issue.run_date, Issue.quick_takes, Issue.icymi, Issue.releases)
        .where(Issue.status == IssueStatus.SENT,
               or_(Issue.quick_takes.is_not(None), Issue.icymi.is_not(None),
                   Issue.releases.is_not(None)))
        .order_by(Issue.run_date.desc())
        .limit(_SEARCH_SCAN_CAP)
    )
    if since is not None:
        qt_stmt = qt_stmt.where(Issue.run_date >= since)
    if until is not None:
        qt_stmt = qt_stmt.where(Issue.run_date <= until)
    qt_matches: list[tuple[int, date, dict]] = []
    for run_date, takes, entries, releases in (await session.execute(qt_stmt)).all():
        for qt in [
            *(takes or []),
            *({**e, "_kind": "icymi"} for e in (entries or []) if isinstance(e, dict)),
            *({**e, "_kind": "release", "title": e.get("name"),
               "blurb": e.get("note")}
              for e in (releases or []) if isinstance(e, dict)),
        ]:
            if not isinstance(qt, dict):
                continue  # free-form JSON column — never crash a tool call on junk
            # url included: a card's identity often IS its URL (titles are
            # mostly "Post on X"), and "did we quote this exact post?" is most
            # precisely asked by pasting the link — its handle/status-id
            # tokens must match.
            text = " ".join(
                str(qt.get(k) or "")
                for k in ("quote", "title", "author", "affiliation", "source_name",
                          "blurb", "url", "thread_url", "kind")
            ).lower()
            n = sum(1 for t in tokens if t.replace("\\", "") in text)
            if n:
                qt_matches.append((n, run_date, qt))
    qt_matches.sort(key=lambda r: (r[0], r[1]), reverse=True)
    qt_total = len(qt_matches)  # before every truncation — the "have we quoted
    # this before?" answer is the TOTAL, so the header/dropped-count must
    # reflect it, not just what the result-cap slice left behind.
    qt_matches = qt_matches[:_SEARCH_QT_MAX_RESULTS]

    if not ranked and not qt_matches:
        return ("No past-edition items, quick takes, In Case You Missed It "
                "entries, or Notable AI Releases lines matched that query.")
    lines: list[str] = []
    # Cards render BEFORE the items: _cap truncates the tail, and a broad
    # query (a person's name, an org — exactly the "have we run this before?"
    # case) can fill the whole cap with item hits alone. The card block is at
    # most 10 short entries, so putting it first keeps the answer this tool
    # promises from being silently truncated away.
    if qt_matches:
        # Bounded by _SEARCH_QT_CHAR_BUDGET so the card block can't starve the
        # item list out of the shared result cap: whole cards past the budget
        # are dropped and counted (the first card always renders — a budget
        # misconfiguration must never silently empty the block this tool
        # exists to show).
        card_lines: list[str] = []
        shown, block_len = 0, 0
        for _, run_date, qt in qt_matches:
            # One entry per line: a quote's kept breaks (2026-09-21) fold
            # to spaces here, never into the block's own line structure.
            quote = " ".join((qt.get("quote") or qt.get("title") or "").split())
            who = (qt.get("author") or qt.get("source_name") or "").strip()
            kind = {"icymi": "in case you missed it",
                    "release": "notable release"}.get(qt.get("_kind"), "quick take")
            entry = [
                f"- {run_date.isoformat()} — {kind}: {_fence(quote, limit=200)}"
                + (f" — {_fence(who, limit=100)}" if who else "")
            ]
            if qt.get("url"):
                entry.append(f"  url: {_fence(qt.get('url'), limit=400)}")
            entry_len = sum(len(ln) + 1 for ln in entry)
            if shown and block_len + entry_len > _SEARCH_QT_CHAR_BUDGET:
                break  # matches are ranked best-first — keep that order honest
            card_lines.extend(entry)
            block_len += entry_len
            shown += 1
        dropped = qt_total - shown
        header = (f"{shown} of {qt_total}" if dropped else f"{shown}")
        # Both display-snapshot sections share this block (each line names
        # its kind); the "matching Quick Take quote card(s)" phrase is kept
        # intact — the check-in writer's tests key on it.
        lines.append(f"{header} matching Quick Take quote card(s) / In Case You "
                     "Missed It entr(ies) from published editions:")
        lines.extend(card_lines)
        if dropped:
            lines.append(f"(+{dropped} more matching card(s) not shown — "
                         "narrow the query to see them)")
    if ranked:
        lines.append(f"{len(ranked)} matching item(s) from published editions "
                     "(third-party titles/sources fenced as data):")
        for it, run_date in ranked:
            lines.extend(_item_lines(it, run_date=run_date))
    return _cap("\n".join(lines))


# --- search_ingested ----------------------------------------------------------
#
# The one tool here that reads PAST the sent-edition archive: every item our
# feeds ingested — scored and shelved, dropped below the bar, or run — not just
# the ~3/day that shipped. Built for the check-in writer (2026-09-10): a
# story's follow-ups (a replication, a lab's next statement, a market
# resolving) routinely reach our feeds at scores below the edition bar, and
# the writer used to spend its web searches rediscovering what we already
# held. Bounded to the raw feed's own "AI-related at all" floor
# (raw_feed.relatedness_clause) so what the scorer binned outright stays
# invisible, and every hit says whether we ran it — a shelved item is evidence
# of a development, never of our coverage.

_INGESTED_MAX_RESULTS = 20
_INGESTED_SCAN_CAP = 300
_INGESTED_SUMMARY_CHARS = 240
_EPOCH = datetime.min.replace(tzinfo=timezone.utc)  # sort key for a dateless row

_SEARCH_INGESTED_TOOL = {
    "name": "search_ingested",
    "description": (
        "Keyword-search EVERYTHING this digest's feeds ingested — every "
        "AI-related item the pipeline scored, whether or not it was ever "
        "published (search_archive covers only the published editions). "
        "Returns matching items best match first (most query words hit, "
        "headline hits counting double), then newest: date, headline, source, our "
        "relevance score with the scorer's one-line reason, whether we ran it "
        "(and in which edition) or never did, a short summary excerpt, and the "
        "URL. Use it to find follow-ups to an older story that reached our "
        "feeds but made no edition, the original piece behind a reaction, or "
        "whether a story arrived earlier under another URL. Multi-word queries "
        "match items containing any of the words (more matched words ranks "
        "higher), so prefer distinctive terms (model names, org names, paper "
        "titles) over filler."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Keywords to search for."},
            "since": {
                "type": "string",
                "description": "Optional ISO date (YYYY-MM-DD): only items published on/after it.",
            },
            "until": {
                "type": "string",
                "description": "Optional ISO date (YYYY-MM-DD): only items published on/before it.",
            },
        },
        "required": ["query"],
    },
}


def _item_when(it: Item) -> datetime | None:
    """The item's date for the ingest views: publication, else fetch time —
    always tz-aware (a SQLite round-trip hands timestamps back naive, and a
    naive/aware compare raises inside a sort)."""
    from ai_news.sources.base import to_utc

    when = it.published_at or it.fetched_at
    return to_utc(when) if when is not None else None


def _day_start(d: date) -> datetime:
    return datetime.combine(d, datetime.min.time(), tzinfo=timezone.utc)


async def _ingested_rows(
    session: AsyncSession,
    tokens: list[str],
    *,
    since: date | datetime | None = None,
    until: date | None = None,
    exclude_issue_ids: set | None = None,
    require_title_hit: bool = False,
    scan_cap: int = _INGESTED_SCAN_CAP,
) -> list[tuple[Item, date | None, str | None, int, int]]:
    """Ingested items matching any token in title/summary, best match first.

    Each row is ``(item, run_date, issue_status, title_hits, hits)`` — the
    edition it sits in, if any (so a renderer can label it run / never run),
    and how many distinct tokens hit the title / hit anywhere. The ranking
    happens IN SQL — ``ORDER BY title_hits + hits DESC, date DESC`` — so the
    ``scan_cap`` keeps the best matches, not merely the newest: a
    recency-first cut handed back the last few days of one-word noise for
    any story naming a common lab, and a real two-word follow-up from a
    month earlier never reached the Python ranking (#615 review). Title hits
    count double so a 1200-char newsletter teaser naming every lab can't
    outrank a tight headline; ``require_title_hit`` demands at least one.
    Floored at the raw feed's relatedness clause; ``since``/``until`` window
    the publication date (fetch time for undated items) — ``since`` may be
    an exact instant."""
    from ai_news.raw_feed import relatedness_clause

    title_hits = literal(0)
    hits = literal(0)
    for tok in tokens:
        pat = f"%{tok}%"
        in_title = func.lower(Item.title).like(pat, escape="\\")
        in_summary = func.lower(Item.summary).like(pat, escape="\\")
        title_hits = title_hits + case((in_title, 1), else_=0)
        hits = hits + case((or_(in_title, in_summary), 1), else_=0)
    when = func.coalesce(Item.published_at, Item.fetched_at)
    stmt = (
        select(Item, Issue.run_date, Issue.status, title_hits, hits)
        .outerjoin(Issue, Item.issue_id == Issue.id)
        .where(relatedness_clause(), (title_hits if require_title_hit else hits) >= 1)
        .options(selectinload(Item.source))
        .order_by((title_hits + hits).desc(), when.desc())
        .limit(scan_cap)
    )
    if since is not None:
        stmt = stmt.where(when >= (since if isinstance(since, datetime) else _day_start(since)))
    if until is not None:
        stmt = stmt.where(when < _day_start(until + timedelta(days=1)))
    if exclude_issue_ids:
        stmt = stmt.where(
            or_(Item.issue_id.is_(None), Item.issue_id.not_in(list(exclude_issue_ids)))
        )
    return [tuple(r) for r in (await session.execute(stmt)).all()]


def _ingested_status(run_date: date | None, status: str | None) -> str:
    if run_date is None:
        return "not run"
    if status == IssueStatus.SENT:
        return f"ran in our {run_date.isoformat()} edition"
    return "in an unsent draft"


def _ingested_lines(it: Item, run_date: date | None, status: str | None,
                    *, include_summary: bool) -> list[str]:
    when = _item_when(it)
    day = f"{when:%Y-%m-%d} — " if when else ""
    src = it.effective_source_name or "web"
    score = f"score {it.relevance_score}" if it.relevance_score is not None else "unscored"
    lines = [f"- {day}{_fence(it.title, limit=300)} — {_fence(src, limit=200)} — "
             f"{score} — {_ingested_status(run_date, status)}"]
    if it.relevance_reason:
        # Model prose written FROM the fenced title/summary, never human-
        # reviewed — not the trust class of a blurb. Fenced like its inputs.
        lines.append(f"  scorer: {_fence(it.relevance_reason, limit=300)}")
    # The check-in and Vibes writers search too, and their prose is published;
    # the assembly editor has a tip's private note from the story pool.
    summary = without_private_note(it.summary) if include_summary else ""
    if summary:
        lines.append(f"  summary: {_fence(summary, limit=_INGESTED_SUMMARY_CHARS)}")
    lines.append(f"  url: {_fence(it.url, limit=400)}")
    return lines


async def _search_ingested(session: AsyncSession, args: dict) -> str:
    tokens = _tokens(args.get("query") or "")
    if not tokens:
        return "No usable search terms — give one or more keywords."
    since = _parse_date(args.get("since"))
    until = _parse_date(args.get("until"))
    rows = await _ingested_rows(session, tokens, since=since, until=until)
    ranked = rows[:_INGESTED_MAX_RESULTS]  # SQL order: most matched words, then newest
    if not ranked:
        return "No ingested items matched that query."
    # The scan is capped, so a broad query's "matched" is a floor — say so
    # rather than let the model read it as the whole history.
    matched = f"{len(rows)}+" if len(rows) >= _INGESTED_SCAN_CAP else str(len(rows))
    lines = [f"INGESTED ITEMS MATCHING {' / '.join(t.replace(chr(92), '') for t in tokens)} "
             f"({len(ranked)} shown of {matched} matched, best match first, then newest; "
             f"\"not run\" = ingested but never published):"]
    for it, run_date, status, _, _ in ranked:
        lines.extend(_ingested_lines(it, run_date, status, include_summary=True))
    return _cap("\n".join(lines))


# --- The check-in writer's pre-fetched follow-ups block -------------------------
#
# The tool above answers on demand; this block answers BEFORE the writer asks.
# A ten-story edition can't afford a search per story inside the tool-turn
# budget, so generate_checkins hands the writer, per target story, the
# ingested items since that edition whose title/summary shares distinctive
# words with the story (or one word plus a categories match). Lexical and
# deliberately crude — the writer verifies; the block only guarantees it
# SEES what our own feeds already hold.

_FOLLOWUP_STOPWORDS = frozenset("""
a about after ai all also amid an and announce announced announces any are as at
be big but by can could day days does first for from has have here how in into
is it its just key launch launches launched may model models month more most
new news not now of off on one open or our out over paper per release released
releases report reports results say says said should still study than that the
their them these they this three to today top two up update us via vs was we
week what when where which who why will with year years yet you your
""".split())
_FOLLOWUP_MAX_TOKENS = 8
_FOLLOWUP_MAX_CATEGORY_BONUS = 2
_FOLLOWUP_BLOCK_CHAR_CAP = 12000


def _followup_tokens(title: str | None) -> list[str]:
    """Distinctive title words (LIKE-escaped), longest first, capped —
    stopwords and short words out, so "GPT-6 safety card" matches on the
    names, never on "the" or "new"."""
    words = re.findall(r"[\w.-]+", (title or "").lower())
    keep: list[str] = []
    for w in sorted(set(words), key=len, reverse=True):
        if len(w) >= 3 and w not in _FOLLOWUP_STOPWORDS:
            keep.append(_LIKE_SPECIALS.sub(r"\\\1", w))
        if len(keep) >= _FOLLOWUP_MAX_TOKENS:
            break
    return keep


def _category_values(cats) -> dict[str, set[str]]:
    """``Item.categories`` normalised to ``{key: {lowercase values}}`` — the
    contract is schemaless (strings or lists, nulls), so read it defensively."""
    out: dict[str, set[str]] = {}
    if not isinstance(cats, dict):
        return out
    for k, v in cats.items():
        vals = v if isinstance(v, list) else [v]
        clean = {str(x).strip().lower() for x in vals if isinstance(x, (str, int, float)) and str(x).strip()}
        if clean:
            out[str(k)] = clean
    return out


def _category_bonus(story_cats, cand_cats) -> int:
    """Shared lab / topic / tags between two items' categories (capped)."""
    a, b = _category_values(story_cats), _category_values(cand_cats)
    bonus = 0
    for key in ("lab", "topic"):
        if a.get(key, set()) & b.get(key, set()):
            bonus += 1
    bonus += len(a.get("tags", set()) & b.get("tags", set()))
    return min(bonus, _FOLLOWUP_MAX_CATEGORY_BONUS)


async def render_ingested_followups_block(
    session: AsyncSession,
    target: Issue,
    target_items: list[Item],
    *,
    per_story: int,
    exclude_issue_ids: set | None = None,
) -> str | None:
    """Per target story, the ingested-since items that look like follow-ups.

    ``None`` when the feature is off (``per_story`` ≤ 0) or nothing matched —
    the prompt then simply carries no block. Items from the target edition's
    send instant onward (its date's start when unsent — day-of reactions to
    a story are follow-ups too; the edition's own items are excluded by id,
    not by date), never from any excluded issue (today's), floored at the
    raw feed's relatedness clause; a candidate qualifies on at least one of
    the story's distinctive title words in ITS title (a follow-up names its
    subject — a newsletter teaser naming every lab in its summary does not
    qualify) plus either a second hit anywhere or a shared lab/topic/tag.
    Third-party spans fenced like every tool result; the block is cut on
    story boundaries so a fence is never left open in the user message."""
    if per_story <= 0 or not target_items:
        return None
    from ai_news.sources.base import to_utc

    since = to_utc(target.sent_at) if target.sent_at else target.run_date
    excluded = set(exclude_issue_ids or ()) | {target.id}
    sections: list[str] = []
    for story in target_items:
        tokens = _followup_tokens(story.title)
        if not tokens:
            continue
        # Newest-first scan: deep enough that a Six Months On story's real
        # follow-up (months back) isn't crowded out by recent one-word noise.
        rows = await _ingested_rows(
            session, tokens, since=since, exclude_issue_ids=excluded,
            require_title_hit=True, scan_cap=200,
        )
        scored = []
        for it, run_date, status, title_hits, hits in rows:
            if it.id == story.id:
                continue
            bonus = _category_bonus(story.categories, it.categories)
            if hits >= 2 or bonus >= 1:
                scored.append((title_hits + hits + bonus, _item_when(it) or _EPOCH,
                               it, run_date, status))
        if not scored:
            continue
        scored.sort(key=lambda r: (r[0], r[1]), reverse=True)
        lines = [f"For story: {_fence(story.title, limit=300)} (item_id: {story.id})"]
        for _, _, it, run_date, status in scored[:per_story]:
            lines.extend(_ingested_lines(it, run_date, status, include_summary=False))
        sections.append("\n".join(lines))
    if not sections:
        return None
    return _join_within(sections, _FOLLOWUP_BLOCK_CHAR_CAP)


def _join_within(sections: list[str], cap: int) -> str:
    """Join whole sections up to ``cap`` chars — never a mid-fence cut (this
    text is spliced inline into the user message right before our own
    instruction, so an unclosed <external_content> would swallow it)."""
    kept: list[str] = []
    used = 0
    for sec in sections:
        cost = len(sec) + (2 if kept else 0)
        if kept and used + cost > cap:
            break
        kept.append(sec)
        used += cost
    if len(kept) < len(sections):
        kept.append(f"… ({len(sections) - len(kept)} more stories' matches omitted for length)")
    return "\n\n".join(kept)


# --- The recent check-ins block (the topic-cooldown evidence) --------------------

_RECENT_CHECKINS_NOTE_CHARS = 220
_RECENT_CHECKINS_CHAR_CAP = 6000


async def render_recent_checkins_block(
    session: AsyncSession,
    *,
    before: date,
    days: int,
    exclude_issue_ids: set | None = None,
) -> str | None:
    """What our last ``days`` days of check-in sections already told readers.

    One line per story a recent SENT edition's check-in retraced — the
    edition date, the section label, the story headline (fenced), and the
    note's opening words (our own prose, unfenced; a quiet story is marked
    headline-only because readers never saw its note). ``None`` when the
    feature is off (``days`` ≤ 0) or nothing ran in the window. The writer's
    TOPIC COOLDOWN rule needs exactly this: "did a check-in in roughly the
    last week already retrace this thread?" — which otherwise costs a
    ``get_edition`` call per day inside the research tool-turn budget. Cut on
    whole lines, never mid-fence (the block is spliced into the user message
    ahead of our own instruction)."""
    if days <= 0:
        return None
    since = before - timedelta(days=days)
    excluded = set(exclude_issue_ids or ())
    issues = (
        await session.execute(
            select(Issue)
            .where(
                Issue.status == IssueStatus.SENT,
                Issue.run_date >= since,
                Issue.run_date < before,
                Issue.checkins.isnot(None),
            )
            .order_by(Issue.run_date.desc())
        )
    ).scalars().all()
    # "What readers were told" must mean what the renderer means: the same
    # per-story filter every surface applies (an update-less story that isn't
    # explicitly quiet never rendered), and a section's legacy ``text`` blob
    # only when it has no per-story list (renderers ignore it otherwise —
    # apply_checkin_patches can leave one on a modern section).
    from ai_news.digest import _checkin_items

    lines: list[str] = []
    for issue in issues:
        if issue.id in excluded:
            continue
        for c in issue.checkins or []:
            if not isinstance(c, dict):
                continue
            label = c.get("label") or c.get("kind") or "?"
            target = c.get("target_run_date") or "?"
            stories = _checkin_items(c)
            for ci in stories:
                note = " ".join((ci.get("update") or "").split())
                if len(note) > _RECENT_CHECKINS_NOTE_CHARS:
                    note = note[:_RECENT_CHECKINS_NOTE_CHARS].rstrip() + "…"
                quiet = (
                    " [headline only — readers never saw this note]"
                    if ci.get("significant") is False else ""
                )
                # The note's follow-up sources, so a cooled-down one-liner can
                # re-link the development it compresses (the Fable probe,
                # 2026-09-12: "the 61% figure comes from our own prior
                # check-in, but I don't have a URL for it so I can't link it").
                urls = [
                    lk.get("url") for lk in (ci.get("links") or [])[:3]
                    if isinstance(lk, dict) and isinstance(lk.get("url"), str)
                ]
                link_tail = (
                    " (its sources: " + ", ".join(_fence(u, limit=300) for u in urls) + ")"
                    if urls else ""
                )
                lines.append(
                    f"- {issue.run_date.isoformat()} · {label} (on our {target} "
                    f"edition) · {_fence(ci.get('title') or '', limit=200)}: "
                    f"{note or '(no note)'}{quiet}{link_tail}"
                )
            text = " ".join((c.get("text") or "").split()) if not stories else ""
            if text:  # legacy single-blob sections
                if len(text) > _RECENT_CHECKINS_NOTE_CHARS:
                    text = text[:_RECENT_CHECKINS_NOTE_CHARS].rstrip() + "…"
                lines.append(
                    f"- {issue.run_date.isoformat()} · {label} (on our {target} "
                    f"edition): {text}"
                )
    if not lines:
        return None
    kept: list[str] = []
    used = 0
    for line in lines:
        if kept and used + len(line) + 1 > _RECENT_CHECKINS_CHAR_CAP:
            kept.append(f"… ({len(lines) - len(kept)} more recent check-in lines omitted for length)")
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept)


# --- The recent Claude's Vibes block (the column's don't-repeat-yourself evidence) --

_RECENT_VIBES_CHAR_CAP = 32000


async def render_recent_vibes_block(
    session: AsyncSession,
    *,
    before: date,
    editions: int,
    exclude_issue_ids: set | None = None,
) -> str | None:
    """Our last ``editions`` SENT Claude's Vibes columns, newest first, dated.

    The column's writer is asked not to reuse its recent openings, structure
    or arguments — checkable only if it can see them: until 2026-09-27 each
    morning's column was written blind to every earlier one, and a reader
    found them "almost too predictable" (the same openings and theses
    recurred for weeks). Our own model-written prose — trusted, unfenced,
    like CURRENT CLAUDE'S VIBES in revise; plain text (links are the stored
    spans' business). ``None`` when the knob is 0 or no column exists yet.
    Cut on whole columns, never mid-column."""
    if editions <= 0:
        return None
    excluded = set(exclude_issue_ids or ())
    rows = (
        await session.execute(
            select(Issue.id, Issue.run_date, Issue.vibes)
            .where(
                Issue.status == IssueStatus.SENT,
                Issue.run_date < before,
                Issue.vibes.isnot(None),
            )
            .order_by(Issue.run_date.desc())
            .limit(editions + len(excluded))
        )
    ).all()
    sections: list[str] = []
    for issue_id, run_date, vibes in rows:
        if issue_id in excluded or not (vibes or "").strip():
            continue
        sections.append(f"--- {run_date.isoformat()} ---\n{vibes.strip()}")
        if len(sections) >= editions:
            break
    if not sections:
        return None
    kept: list[str] = []
    used = 0
    for sec in sections:
        if kept and used + len(sec) + 2 > _RECENT_VIBES_CHAR_CAP:
            break
        kept.append(sec)
        used += len(sec) + 2
    return "\n\n".join(kept)


# --- get_edition ---------------------------------------------------------------

_GET_EDITION_TOOL = {
    "name": "get_edition",
    "description": (
        "Fetch one of this digest's past (already-published) editions in full by "
        "date: subject, every item with its blurb and URL, its Quick Take quote "
        "cards, its In Case You Missed It entries, and its check-in sections "
        "(editions published "
        "before 2026-07-21 also carry an opening paragraph). If no "
        "edition was published on that exact date, the nearest one within a few "
        "days is returned (its real date is stated)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "date": {"type": "string", "description": "Edition date, ISO YYYY-MM-DD."},
        },
        "required": ["date"],
    },
}


async def nearest_sent_issue(
    session: AsyncSession,
    target: date,
    *,
    tolerance_days: int,
    min_run_date: date | None = None,
) -> Issue | None:
    """The SENT edition nearest ``target`` within ± ``tolerance_days`` (or None).

    Ties (equidistant before/after) go to the earlier edition for determinism.
    Also used by the check-in stage to pick its lookback target — there
    ``min_run_date`` (the public archive floor) keeps a hidden early edition
    from being chosen, since the check-in links readers to its archive page.
    """
    stmt = (
        select(Issue)
        .where(
            Issue.status == IssueStatus.SENT,
            Issue.run_date >= target - timedelta(days=tolerance_days),
            Issue.run_date <= target + timedelta(days=tolerance_days),
        )
        .options(selectinload(Issue.items).selectinload(Item.source))
        .order_by(Issue.run_date, Issue.created_at)
    )
    if min_run_date is not None:
        stmt = stmt.where(Issue.run_date >= min_run_date)
    rows = (await session.execute(stmt)).scalars().all()
    if not rows:
        return None
    return min(rows, key=lambda i: (abs((i.run_date - target).days), i.run_date))


def render_edition_block(
    issue: Issue,
    items: list[Item] | None = None,
    *,
    include_checkins: bool = True,
    include_quick_takes: bool = True,
    include_ids: bool = False,
    quote_limit: int = 300,
) -> str:
    """An edition rendered as a prompt/tool-result block.

    ``include_quick_takes`` gates ALL THREE display-snapshot sections — the
    Notable AI Releases lines, the Quick Take cards and the In Case You
    Missed It entries, in that (the reader's) order (the check-in writer's
    story-by-story view opts out of them; it retraces stories, not
    pointers). ``quote_limit`` caps each card's quote — short for the archive
    tools; the Claude's Vibes writer passes the reader's own
    ``QUICK_TAKE_QUOTE_MAX_CHARS``, since it reads the edition as sent.
    Our own prose (subject, intro, blurbs) is trusted and unfenced; item titles
    and source names are third-party spans → fenced (the ``editorial_memory``
    convention). ``items`` defaults to the issue's pre-loaded relationship
    (safe for issues loaded via :func:`nearest_sent_issue`); pass an explicit
    ordered list for an issue whose relationship isn't loaded (async lazy loads
    raise MissingGreenlet — e.g. today's just-assembled issue).
    """
    lines = [
        f"EDITION OF {issue.run_date.isoformat()}",
        f"subject: {issue.subject or ''}",
    ]
    if issue.intro:
        lines.append(f"intro: {issue.intro}")
    if items is None:
        items = issue.items
    items = sorted(items, key=lambda x: x.position if x.position is not None else 0)
    if not items:
        lines.append("(no items)")
    for i, it in enumerate(items):
        label = "Top story: " if i == 0 else f"{i + 1}. "
        lines.extend(_item_lines(it, position=label, include_id=include_ids))
    # Order follows every reader surface: releases, then the cards, then ICYMI.
    if include_quick_takes:
        # The edition's "Notable AI Releases" lines — the register's once-ever
        # rule needs the archive to admit a release was listed.
        for e in getattr(issue, "releases", None) or []:
            if not isinstance(e, dict):
                continue  # free-form JSON column — never crash a tool call on junk
            figures = " · ".join(
                str(e.get(k) or "").strip() for k in ("kind", "aa_score", "cost")
                if str(e.get(k) or "").strip()
            )
            lines.append(
                f"Notable release: {_fence(e.get('name') or '', limit=120)}"
                + (f" — {_fence(figures, limit=200)}" if figures else "")
            )
            note = (e.get("note") or "").strip()
            if note:
                lines.append(f"  note: {note}")
            if e.get("url"):
                lines.append(f"  url: {_fence(e.get('url'), limit=400)}")
            if e.get("thread_url"):
                lines.append(f"  thread: {_fence(e.get('thread_url'), limit=400)}")
        # The edition's Quick Take quote cards. Without these, the archive was
        # blind to a whole published section: on 2026-08-11 the editor "checked
        # the archive" for two cards that had shipped the day before, found
        # nothing, answered "never covered" — and the same two posts ran again on
        # 2026-08-12. Quote text / author / url are third-party spans → fenced;
        # the framing note is our own prose → unfenced (the check-in convention).
        for qt in getattr(issue, "quick_takes", None) or []:
            if not isinstance(qt, dict):
                continue  # free-form JSON column — never crash a tool call on junk
            quote = " ".join((qt.get("quote") or qt.get("title") or "").split())
            who = (qt.get("author") or qt.get("source_name") or "").strip()
            lines.append(
                f"Quick take: {_fence(quote, limit=quote_limit)}"
                + (f" — {_fence(who, limit=100)}" if who else "")
            )
            image_text = qt.get("image_text")
            if isinstance(image_text, str) and image_text.strip():
                lines.append("  text from the post's picture: "
                             + _fence(" ".join(image_text.split()), limit=quote_limit))
            note = (qt.get("blurb") or "").strip()
            if note:
                lines.append(f"  note: {note}")
            if qt.get("url"):
                lines.append(f"  url: {_fence(qt.get('url'), limit=400)}")
        # The edition's "In Case You Missed It" entries — a covered piece the
        # item query can't see (display snapshots, like the cards), and a
        # repeat's higher bar needs the archive to admit it ran.
        for e in getattr(issue, "icymi", None) or []:
            if not isinstance(e, dict):
                continue  # free-form JSON column — never crash a tool call on junk
            src = (e.get("source_name") or e.get("author") or "").strip()
            lines.append(
                f"In case you missed it: {_fence(e.get('title') or '', limit=300)}"
                + (f" — {_fence(src, limit=100)}" if src else "")
            )
            note = (e.get("blurb") or "").strip()
            if note:
                lines.append(f"  note: {note}")
            if e.get("url"):
                lines.append(f"  url: {_fence(e.get('url'), limit=400)}")
    # The edition's check-in sections (our own model-written prose — trusted,
    # unfenced like blurbs). Exposed so the check-in writer's topic-cooldown
    # rule can see what recent editions already retraced (2026-07-24 retro:
    # the same resolved saga anchored every anniversary check-in for a week).
    # checkin.py's own direct renders pass include_checkins=False: the target
    # edition's OWN look-back (at an edition a further lookback older) would
    # ride the prompt undated, muddying exactly the then-vs-since clarity the
    # prompt demands — the cooldown reads recent check-ins via get_edition.
    if include_checkins:
        for c in getattr(issue, "checkins", None) or []:
            if not isinstance(c, dict):
                continue  # free-form JSON column — never crash a tool call on junk
            label = c.get("label") or c.get("kind") or "?"
            # Structured entries (one update per story) vs. the legacy prose blob.
            for ci in c.get("items") or []:
                if not isinstance(ci, dict):
                    continue
                update = (ci.get("update") or "").strip()
                if not update and ci.get("significant") is not False:
                    continue
                # A quiet story's note never reached readers (they saw only
                # the headline) — say so, or the topic-cooldown rule would
                # treat the thread as "already retraced". A flag-only quiet
                # story (no note at all) still lists, marked, for the same
                # reason.
                quiet = (
                    " [shown to readers as headline only]"
                    if ci.get("significant") is False else ""
                )
                lines.append(
                    f"Check-in ({label}): {_fence(ci.get('title') or '', limit=300)}"
                    f" — {update or '(no note)'}{quiet}"
                )
            text = (c.get("text") or "").strip()
            if text:
                lines.append(f"Check-in ({label}): {text}")
    return "\n".join(lines)


async def _get_edition(session: AsyncSession, args: dict) -> str:
    when = _parse_date(args.get("date"))
    if when is None:
        return "Invalid date — use ISO format, e.g. 2026-06-03."
    issue = await nearest_sent_issue(session, when, tolerance_days=_EDITION_NEAREST_DAYS)
    if issue is None:
        return (
            f"No published edition on or within {_EDITION_NEAREST_DAYS} days of "
            f"{when.isoformat()}."
        )
    note = (
        f"(nearest edition to {when.isoformat()})\n" if issue.run_date != when else ""
    )
    return _cap(note + render_edition_block(issue), cap=_EDITION_RESULT_CHAR_CAP)


# --- get_review_feedback --------------------------------------------------------

_GET_REVIEW_FEEDBACK_TOOL = {
    "name": "get_review_feedback",
    "description": (
        "Read the maintainer's recent review replies on already-published "
        "editions — the verbatim feedback, newest first, each tagged with its "
        "edition date. Use it to check what the maintainer actually asked for "
        "or objected to. (Feedback on an edition still in review is not "
        "history yet and is not included.)"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "days": {
                "type": "integer",
                "description": "How many days back to read (default 30).",
            },
        },
    },
}


async def _get_review_feedback(session: AsyncSession, args: dict) -> str:
    from ai_news import config

    try:
        days = int(args.get("days") or 30)
    except (TypeError, ValueError):
        days = 30
    days = max(1, min(days, 365))
    cutoff = config.editorial_today() - timedelta(days=days)
    rows = (
        await session.execute(
            select(ReviewComment.body, Issue.run_date, ReviewComment.kind)
            .join(Issue, ReviewComment.issue_id == Issue.id)
            # SENT only, like every other tool in this module: a reply on an
            # IN_REVIEW issue isn't history yet (revise already receives the
            # live reply verbatim through its own trusted channel).
            .where(Issue.run_date >= cutoff, Issue.status == IssueStatus.SENT)
            .order_by(ReviewComment.created_at.desc())
            .limit(_FEEDBACK_MAX_REPLIES)
        )
    ).all()
    replies = [(b.strip(), d, k) for b, d, k in rows if b and b.strip()]
    if not replies:
        return f"No review replies in the last {days} days."
    lines = [f"{len(replies)} review repl(ies) from the last {days} days, newest first:"]
    for body, run_date, kind in replies:
        # Both channels are genuine past feedback and both belong here, but they
        # are not the same claim: a "review" reply was applied to that edition,
        # a "retro" one was written AFTER it shipped and applied to nothing.
        # Label the latter rather than let it read as an edit that landed.
        suffix = (
            " (post-send retro feedback — not applied to that edition)"
            if kind == str(ReviewCommentKind.RETRO)
            # A third claim again: a fix asked for after the edition went out
            # (pipeline/corrections.py), which changed its archive copy only.
            else " (a correction requested after that edition was sent)"
            if kind == str(ReviewCommentKind.CORRECTION) else ""
        )
        lines.append(f"--- {run_date.isoformat()}{suffix} ---")
        lines.append(body[:1000])
    return _cap("\n".join(lines))


# --- Toolkit assembly -----------------------------------------------------------


def archive_toolkit(
    session: AsyncSession, *, include_feedback: bool = False
) -> ClientToolkit:
    """The archive tools bound to ``session``.

    ``include_feedback`` adds ``get_review_feedback`` — wanted by the editorial
    callers (assembly/revise), not by the check-in writer (past feedback
    doesn't inform "what happened since this story").
    """
    kit = ClientToolkit(
        tools=[_SEARCH_ARCHIVE_TOOL, _SEARCH_INGESTED_TOOL, _GET_EDITION_TOOL],
        dispatch={
            "search_archive": lambda args: _search_archive(session, args),
            "search_ingested": lambda args: _search_ingested(session, args),
            "get_edition": lambda args: _get_edition(session, args),
        },
    )
    if include_feedback:
        kit.tools.append(_GET_REVIEW_FEEDBACK_TOOL)
        kit.dispatch["get_review_feedback"] = lambda args: _get_review_feedback(session, args)
    return kit
