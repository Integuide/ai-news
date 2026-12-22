"""Assembly stage — dedupe, prioritise, and shortlist ~N items into an Issue.

Candidates are recently-scored items not yet placed in an issue. The provider
checks each against the previous N issues' items (we keep all history and never
re-send) and returns an ordered shortlist with blurbs and an email subject.
The chosen items are attached to a fresh Issue; the rest stay SCORED and
remain eligible for a future day (until they age out of the candidate window) —
except candidates the editor reports as duplicating already-sent coverage
(``already_covered``), which are retired to DROPPED so an already-run story
stops resurfacing in the pool and the reviewer's REJECTED STORIES appendix.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlparse

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import config
from ai_news.anomalies import note_anomaly
from ai_news.llm import get_provider
from ai_news.llm.provider import (
    AssembleCandidate, LLMProvider, _ensure_digest_prefix, grounded_subject,
)
from ai_news.models import Issue, IssueStatus, Item, ItemStatus
from ai_news.pipeline.itemops import (
    X_ARTICLE_TITLE_KEY,
    ensure_verbatim_quotes,
    has_own_text,
    has_verbatim_quote,
    is_hn_link_post,
    is_manifold_swing_item,
    is_manifold_swing_url,
    is_url_titled,
    strip_hn_traction,
)
from ai_news.enrich import is_lw_comment_url
from ai_news.pipeline.media import CRITICAL_PATH_BUDGET_S, read_post_media
from ai_news.private_note import without_private_note
from ai_news.sources.base import strip_tracking_params
from ai_news.sources.x import parse_status_url

logger = logging.getLogger(__name__)


def _is_post_url(url: str | None) -> bool:
    """An X status post or a LessWrong/AF comment permalink: a post's own
    page, never an article's."""
    url = url or ""
    return parse_status_url(url) is not None or is_lw_comment_url(url)


def _is_quick_take_shaped(item: Item) -> bool:
    """A Quick-Take-shaped row: scorer/tip/reply-flagged, an X status post, or
    a LessWrong/AF comment permalink.

    These are exempt from the already-covered retirement unless they ARE a
    post we already sent (see the retirement loop) — a post ABOUT a story we
    ran is a take on it, not the story. Not a verbatim-quotability check
    (that is ``itemops.is_verbatim_quotable``).
    """
    return bool(item.quick_take) or _is_post_url(item.url)


_BARE_LINK_RE = re.compile(r"https?://\S+")


def _titled_by_its_own_text(item: Item) -> bool:
    """Is this row's stored title just the opening of its own text?

    The adapters' convention for a post, which has no title (``x.parse_tweets``,
    ``x.StatusContext.headline``, the LessWrong shortform ``_excerpt``): the
    text on one line, cut at a word with "…" when long. A title that is only
    a link counts too (a link-only post whose text was since replaced): a
    link is never a headline.

    Not so for a title the stored text does not open with (a scout's, a
    roundup's or a tip's written headline; an X Article's title announced
    with words of the post's own), nor for a row stamped
    ``X_ARTICLE_TITLE_KEY``: an Article announced by a bare link is stored as
    title + body, so its text DOES open with its title, and only the stamp
    tells it from a post followed by its thread."""
    if (item.engagement or {}).get(X_ARTICLE_TITLE_KEY):
        return False
    title = " ".join((item.title or "").split())
    if _BARE_LINK_RE.fullmatch(title):
        return True
    stem = title.removesuffix("…").rstrip()
    return bool(stem) and " ".join((item.summary or "").split()).startswith(stem)


def needs_headline(item: Item) -> bool:
    """Has this row no headline of its own for a story to print?

    True for a URL-titled row (``itemops.is_url_titled``) and for a post (an
    X status or a LessWrong/AF comment permalink) titled by the opening of
    its own text: a post has no title, so the adapters store those words,
    which shipped as a 195-character first-person lead headline on
    2026-11-08. These are the ONLY rows whose stored title the assembly
    editor's ``title`` may replace; a publication's own headline is never
    overwritten here, and neither is a real headline that sits on a post's
    URL (an X Article's title, a scout's or tip's written headline): the
    test is the title, not the URL's shape alone.
    """
    return is_url_titled(item) or (
        _is_post_url(item.url) and _titled_by_its_own_text(item)
    )


async def _recent_issue_items(session: AsyncSession, lookback: int) -> list[dict]:
    """The last ``lookback`` SENT issues' items — the never-re-send dedup list.

    SENT only: an ASSEMBLED issue was never sent, so its items aren't
    "already sent" — in the revise path a refused-second-preview husk (still
    ASSEMBLED until tomorrow's reclaim) would otherwise have its never-sent
    stories listed as unrepeatable; in the assemble path the reclaim sweep has
    already deleted such husks anyway.
    """
    recent_issues = (
        await session.execute(
            select(Issue.id)
            .where(Issue.status == IssueStatus.SENT)
            .order_by(Issue.run_date.desc())
            .limit(lookback)
        )
    ).scalars().all()
    if not recent_issues:
        return []
    items = (
        await session.execute(
            select(Item.title, Item.url).where(Item.issue_id.in_(recent_issues))
        )
    ).all()
    out = [{"title": t, "url": u} for t, u in items]
    # A piece that ran as an "In Case You Missed It" entry (a display
    # snapshot, never an attached Item) is just as published: list it so the
    # editor doesn't run it as a story — or as another entry — days later.
    icymi_lists = (
        await session.execute(
            select(Issue.icymi).where(
                Issue.id.in_(recent_issues), Issue.icymi.is_not(None)
            )
        )
    ).scalars().all()
    for entries in icymi_lists:
        for e in entries or []:
            if isinstance(e, dict) and (e.get("url") or "").strip():
                out.append({"title": e.get("title") or "", "url": e["url"]})
    # A release listed under "Notable AI Releases" is published too: its
    # announcement is on the list so the editor doesn't run it as a story
    # days later (the same day's story is fine — attach never sees this).
    release_lists = (
        await session.execute(
            select(Issue.releases).where(
                Issue.id.in_(recent_issues), Issue.releases.is_not(None)
            )
        )
    ).scalars().all()
    for entries in release_lists:
        for e in entries or []:
            if isinstance(e, dict) and (e.get("url") or "").strip():
                out.append({"title": e.get("name") or "", "url": e["url"]})
    # ...and so is a piece a correction later took down (withdrawn_pages): it
    # reached every inbox, so it is not a candidate again.
    corrected = (
        await session.execute(
            select(Issue.corrections).where(
                Issue.id.in_(recent_issues), Issue.corrections.is_not(None)
            )
        )
    ).scalars().all()
    for corrections in corrected:
        out += [{"title": title, "url": url}
                for _kind, url, title in withdrawn_pages(corrections)]
    return out


# --- In Case You Missed It ----------------------------------------------------


def coverage_key(url: str | None) -> str:
    """The never-covered check's URL identity.

    Lowercased host without ``www.``, tracking params stripped, no fragment,
    no trailing slash; arXiv's ``/pdf/`` and version suffixes fold into the
    ``/abs/`` id, so a paper cited as ``…/pdf/2602.01234v2`` matches the
    ``…/abs/2602.01234`` we ran. Deliberately conservative otherwise — the
    query string stays (it is the identity of a ``?v=`` video or an
    ``?id=`` page). Dropping the fragment is the one place this disagrees
    with ``strip_tracking_params`` (which keeps it for Manifold's ``#swing-``
    URLs): here that only folds a market's several swings into one key, so
    at worst a market is refused as already covered — and this section is
    for papers and essays, never markets. ``""`` for an empty URL (a caller
    skips those).
    """
    u = strip_tracking_params((url or "").strip())
    if not u:
        return ""
    try:
        p = urlparse(u)
    except ValueError:
        return u.lower()
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = p.path or ""
    if host == "arxiv.org":
        path = re.sub(r"^/pdf/", "/abs/", path)
        path = re.sub(r"\.pdf$", "", path)
        path = re.sub(r"v\d+$", "", path)
    path = path.rstrip("/")
    return f"{host}{path}" + (f"?{p.query}" if p.query else "")


async def covered_urls(session: AsyncSession) -> dict[str, date]:
    """Every URL a SENT edition has ever run — as a story, a Quick Take card,
    or an In Case You Missed It entry — keyed by :func:`coverage_key` → the
    (earliest) run_date. An ICYMI entry for a piece we already ran is kept
    but named to the reviewer (the section refused repeats until
    2026-10-25), so this scans the WHOLE sent history, not the dedup
    lookback; one query over the items plus one over the two JSON columns,
    only run on a day the editor actually proposed an entry."""
    covered: dict[str, date] = {}
    rows = (
        await session.execute(
            select(Item.url, Issue.run_date)
            .join(Issue, Item.issue_id == Issue.id)
            .where(Issue.status == IssueStatus.SENT)
            .order_by(Issue.run_date)
        )
    ).all()
    for url, run_date in rows:
        key = coverage_key(url)
        if key:
            covered.setdefault(key, run_date)
    rows = (
        await session.execute(
            select(Issue.run_date, Issue.quick_takes, Issue.icymi, Issue.releases,
                   Issue.corrections)
            .where(
                Issue.status == IssueStatus.SENT,
                or_(Issue.quick_takes.is_not(None), Issue.icymi.is_not(None),
                    Issue.releases.is_not(None), Issue.corrections.is_not(None)),
            )
            .order_by(Issue.run_date)
        )
    ).all()
    for run_date, takes, entries, releases, corrections in rows:
        # A piece a correction took down still ran (withdrawn_pages).
        withdrawn = [{"url": url} for _kind, url, _title in withdrawn_pages(corrections)]
        for e in [*(takes or []), *(entries or []), *(releases or []), *withdrawn]:
            if isinstance(e, dict):
                key = coverage_key(e.get("url"))
                if key:
                    covered.setdefault(key, run_date)
    return covered


# --- Where a reader already met a page ------------------------------------------


@dataclass(frozen=True)
class Appearance:
    """One place an edition showed readers a page. ``kind``: ``"story"`` (the
    story's own page), ``"story_link"`` (linked inside its blurb),
    ``"checkin_link"``, ``"icymi_link"`` or ``"vibes_link"``; ``run_date`` is
    None for today's unsent draft; ``title`` is the story's headline (a
    third-party span — fence it in a prompt) for the two story kinds."""

    kind: str
    run_date: date | None
    title: str | None = None


async def appearance_index(
    session: AsyncSession, today: tuple[Issue, list[Item]] | None = None,
) -> dict[str, Appearance]:
    """URL key → where a reader already met that page: ``today``'s draft (the
    preview passes it; assembly has none yet), then the last
    ``DEDUP_LOOKBACK_ISSUES`` SENT editions, newest first, the first place
    found winning. Keyed by :func:`page_keys` (``coverage_key`` and
    ``quick_take_dedup_key``, except that a Manifold swing URL is its exact
    string: one market is a new page each day it swings); read with
    :func:`appearance_of`.

    Nothing else sees an inline link: the dedup list, the pool filter and the
    retirement all key on stories, cards, ICYMI entries and release lines. On
    2026-10-25 a relevance-96 Anthropic post sat in the preview's REJECTED
    STORIES unmarked, the morning after the lead's blurb had linked it and
    quoted its key figure. Both the assembly editor (a ``seen:`` line on the
    candidate) and the preview's appendices read this. A link counts only if
    the reader-facing renderer would draw it (``digest._checkin_update_spans``:
    the allowlist, spans that still reconstruct the text), and only where it
    is rendered at all — a quiet check-in story's note never is. Cards, ICYMI
    entries and release lines are absent on purpose: the pool filter already
    removes their rows."""
    from ai_news.digest import (
        _blurb_entry,
        _checkin_update_spans,
        _issue_checkins,
        _issue_icymi,
        _split_checkin_items,
        _vibes_entries,
    )

    editions: list[tuple] = [(today[0], today[1], None)] if today else []
    query = (
        # Just the columns a reader-visible link can live in — a whole row
        # would also load each edition's stored preview email and snapshots.
        select(Issue.id, Issue.run_date, Issue.checkins, Issue.icymi,
               Issue.vibes, Issue.vibes_spans, Issue.corrections)
        .where(Issue.status == IssueStatus.SENT)
        .order_by(Issue.run_date.desc())
        .limit(config.DEDUP_LOOKBACK_ISSUES)
    )
    if today:
        query = query.where(Issue.id != today[0].id)
    past = (await session.execute(query)).all()
    if past:
        rows = (
            await session.execute(
                select(Item.issue_id, Item.title, Item.url, Item.blurb, Item.blurb_spans)
                .where(Item.issue_id.in_([p.id for p in past]))
                .order_by(Item.position)
            )
        ).all()
        by_issue: dict = {}
        for r in rows:
            by_issue.setdefault(r.issue_id, []).append(r)
        editions += [(p, by_issue.get(p.id, []), p.run_date) for p in past]

    def linked(entry: dict) -> list[str]:
        return [s["u"] for s in _checkin_update_spans(entry) if s.get("u")]

    index: dict[str, Appearance] = {}

    def add(url: str | None, where: Appearance) -> None:
        for key in page_keys(url):
            index.setdefault(key, where)

    for ed, stories, run_date in editions:
        for it in stories:
            add(it.url, Appearance("story", run_date, it.title))
            for u in linked(_blurb_entry(it)):
                add(u, Appearance("story_link", run_date, it.title))
        # A story a correction took down ran as our story all the same: its
        # row is detached, so only the edition's own record names it.
        for kind, url, title in withdrawn_pages(ed.corrections):
            if kind == STORY:
                add(url, Appearance("story", run_date, title or None))
        for c in _issue_checkins(ed):
            for ci in _split_checkin_items(c)[0]:
                for u in linked(ci):
                    add(u, Appearance("checkin_link", run_date))
        for e in _issue_icymi(ed):
            for u in linked({"update": e.get("blurb"), "spans": e.get("blurb_spans")}):
                add(u, Appearance("icymi_link", run_date))
        for para in _vibes_entries(ed):
            for u in linked(para):
                add(u, Appearance("vibes_link", run_date))
    return index


def appearance_of(index: dict[str, Appearance], url: str | None) -> Appearance | None:
    """Where ``index`` says a reader met ``url``'s page, by :func:`page_keys`.

    A Manifold swing URL is looked up by its exact string only. Read through
    ``coverage_key`` (which drops the fragment), Tuesday's swing of a market
    was "ran as our story of Monday", which the assembly editor is told to
    list as already covered, and that retires it (found 2026-11-11)."""
    u = (url or "").strip()
    keys = page_keys(u)
    if not keys or not index:
        return None
    # The folded key first, then the exact one: the order it has always had.
    for key in (coverage_key(u), quick_take_dedup_key(u)):
        if key in keys and key in index:
            return index[key]
    return None


def seen_payload(index: dict[str, Appearance], url: str | None) -> dict | None:
    """:func:`appearance_of` as an assembly candidate's ``seen`` field —
    ``{"kind", "title", "date"}`` (ISO), rendered as its ``seen:`` line."""
    a = appearance_of(index, url)
    if a is None:
        return None
    return {"kind": a.kind, "title": a.title,
            "date": a.run_date.isoformat() if a.run_date else None}


# --- Notable AI Releases --------------------------------------------------------


def release_keys(e: dict) -> set[str]:
    """One release line's identities: the announcement url AND the launch
    thread, each through :func:`coverage_key` (X statuses key by tweet id via
    :func:`quick_take_dedup_key` too — a thread re-found under twitter.com
    still matches)."""
    keys: set[str] = set()
    for u in (e.get("url"), e.get("thread_url")):
        u = (u or "").strip()
        if not u:
            continue
        keys.add(coverage_key(u))
        keys.add(quick_take_dedup_key(u))
    keys.discard("")
    return keys


def release_name_key(name: str | None) -> str:
    """A release name folded for comparison — case, spacing and punctuation
    dropped ("GPT-6 Luna" == "gpt 6 luna") and nothing more, so "Flash" and
    "Flash-Lite" from one post stay two releases."""
    return "".join(ch for ch in (name or "").casefold() if ch.isalnum())


def release_line_keys(e: dict) -> set[str]:
    """One release LINE's identities: each of :func:`release_keys` qualified
    by the model name, because one announcement (or launch thread) can
    release several models. Keyed on the url alone, "Introducing GPT-6 Sol
    and Luna" made Luna's line a duplicate of Sol's — dropped at assembly
    AND again after the reviewer asked for it (2026-09-23). Every line-vs-line
    check uses these (the parser's dedup, the attach step's, the once-ever
    rule); matching a pool ROW to the register (the pool filter, the
    INCLUDED sweep, the preview tags) stays on :func:`release_keys`, since a
    row is its url."""
    name = release_name_key(e.get("name"))
    return {f"{k}#{name}" for k in release_keys(e)}


def match_release_line(entry: dict, current: list[dict] | None) -> dict | None:
    """The CURRENT line a revise entry re-lists, or None (a new line).

    A re-list shares the line's announcement or thread AND, when the entry
    names a model, its name — a differently-named entry is another release
    from the same post (Luna beside Sol). Two exceptions keep the old
    one-line-per-post habits working: an unnamed entry re-lists the post's
    only line, and so does a renamed one that carries no note (a rename).
    An unnamed entry matching several lines is ambiguous and matches none,
    so the parser drops it for want of a name — visibly."""
    keys = release_keys(entry)
    if not keys:
        return None
    same_post = [e for e in current or []
                 if isinstance(e, dict) and release_keys(e) & keys]
    if not same_post:
        return None
    name = release_name_key(entry.get("name"))
    if name:
        for e in same_post:
            if release_name_key(e.get("name")) == name:
                return e
    if len(same_post) == 1 and not (name and (entry.get("note") or "").strip()):
        return same_post[0]
    return None


async def listed_release_keys(session: AsyncSession) -> dict[str, date]:
    """Every release any SENT edition listed → the run_date that listed it.

    Two kinds of key share the map, and never collide (a line key always
    ends ``#<folded name>``; a bare key never carries one — ``coverage_key``
    drops the fragment): :func:`release_line_keys`, which REFUSE a line (the
    section's once-ever rule — a past Sol line never refuses a first Luna
    line from the same post), and the bare :func:`release_keys`, which only
    NOTE that a new line shares a past line's post under another name, so
    the same release re-listed under a new name doesn't pass silently. The
    whole history, like :func:`covered_urls` (a JSON row per edition —
    cheap), computed only on a day the editor proposed a line."""
    listed: dict[str, date] = {}
    rows = (
        await session.execute(
            select(Issue.run_date, Issue.releases, Issue.corrections)
            .where(Issue.status == IssueStatus.SENT,
                   or_(Issue.releases.is_not(None), Issue.corrections.is_not(None)))
            .order_by(Issue.run_date)
        )
    ).all()
    for run_date, entries, corrections in rows:
        # A line a correction took down was still listed once (withdrawn_pages).
        withdrawn = [{"url": url, "name": name}
                     for kind, url, name in withdrawn_pages(corrections) if kind == RELEASE]
        for e in [*(entries or []), *withdrawn]:
            if isinstance(e, dict):
                for key in release_line_keys(e) | release_keys(e):
                    listed.setdefault(key, run_date)
    return listed


_UPDATE_FIGURES = ("aa_score", "cost", "kind")


@dataclass
class UpdateTargets:
    """What an update to a past release is checked against
    (:func:`release_update_targets`): ``lines``, every line a visible edition
    shows, as ``(run_date, entry)``, oldest first; ``shown``, what SENT
    editions' updates already put under each line, by
    :func:`release_update_key`: ``{"figures": {field: fact}, "pages": {page
    key}}``, a later update's figure replacing an earlier one's."""

    lines: list[tuple[date, dict]]
    shown: dict[str, dict] = field(default_factory=dict)


def _str_field(d: dict, key: str) -> str:
    v = d.get(key)
    return v if isinstance(v, str) else ""


def release_update_key(line: dict, source_url: str | None = "") -> str:
    """One past line's identity for its updates (its announcement and name,
    as that edition stored them), with the source page when given: one
    update per line and page. A stored value that is not text counts as
    empty, so a row nobody's code wrote can't break a reader."""
    key = (f"{coverage_key(_str_field(line, 'url'))}"
           f"#{release_name_key(_str_field(line, 'name'))}")
    return f"{key}|{coverage_key(source_url)}" if source_url else key


def _figure_fact(name: str, value) -> str:
    """A figure as the fact it states, so wording can't make a repeat look
    new: a score or a price is its numbers in order ("AA Intelligence Index:
    71" and "AA Index 71" are both "71"; "$0.30 / $3" and "$0.3/$3.00" both
    "0.3 3"), and a kind (or a figure with no number) its letters and
    digits, lowercased."""
    text = value if isinstance(value, str) else ""
    if name != "kind":
        nums = re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))
        if nums:
            return " ".join(n.rstrip("0").rstrip(".") if "." in n else n for n in nums)
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _figure_facts(d: dict) -> dict[str, str]:
    return {k: fact for k in _UPDATE_FIGURES if (fact := _figure_fact(k, d.get(k)))}


def update_is_new(line: dict, update: dict, shown: dict | None) -> bool:
    """THE rule for whether an update adds anything: it must change what
    /releases already shows for the line. With figures, at least one must
    state another fact than the line shows now (its launch-day figure, or
    the latest a sent update gave); with none (a correction in words), its
    page must not be one an earlier update to the line was read on."""
    shown = shown or {}
    given = _figure_facts(update)
    if given:
        now = {**_figure_facts(line), **shown.get("figures", {})}
        return any(now.get(k) != v for k, v in given.items())
    return coverage_key(_str_field(update, "source_url")) not in shown.get("pages", set())


async def release_update_targets(session: AsyncSession) -> UpdateTargets:
    """The lines an update may name and the updates already made. Lines are
    the VISIBLE editions' (``visibility.visible_conditions``): /releases shows
    an update under its line, so a line no reader sees takes none. Updates
    already made are every SENT edition's. Read only on a day the editor
    proposed an update."""
    from ai_news.visibility import visible_conditions

    rows = (
        await session.execute(
            select(Issue.run_date, Issue.releases)
            .where(*visible_conditions(), Issue.releases.is_not(None))
            .order_by(Issue.run_date)
        )
    ).all()
    lines = [(run_date, e) for run_date, entries in rows
             for e in (entries if isinstance(entries, list) else [])
             if isinstance(e, dict) and _str_field(e, "url").strip()]
    shown: dict[str, dict] = {}
    made = (
        await session.execute(
            select(Issue.run_date, Issue.release_updates)
            .where(Issue.status == IssueStatus.SENT, Issue.release_updates.is_not(None))
            .order_by(Issue.run_date)
        )
    ).all()
    for _run_date, updates in made:
        for u in updates if isinstance(updates, list) else []:
            if isinstance(u, dict):
                seen = shown.setdefault(release_update_key(u), {"figures": {}, "pages": set()})
                seen["figures"].update(_figure_facts(u))
                seen["pages"].add(coverage_key(_str_field(u, "source_url")))
    return UpdateTargets(lines=lines, shown=shown)


def _release_host(url: str | None) -> str:
    """A line's host for OUR anomaly text (never the model-written name)."""
    try:
        return (urlparse(url or "").hostname or "").lower() or "unknown host"
    except ValueError:
        return "unknown host"


def _attach_releases(
    issue: Issue,
    picks: list,
    by_id: dict[str, Item],
    listed: dict[str, date],
    *,
    stage: str = "assembly",
    previous: list[dict] | None = None,
    targets: UpdateTargets | None = None,
) -> None:
    """Snapshot the editor's "Notable AI Releases" lines onto ``issue.releases``,
    and its updates to past releases onto ``issue.release_updates``
    (:func:`_attach_release_updates`, against ``targets``; with none given,
    every update is refused).

    ``picks`` are validated ``ReleasePick``s (optionally a pool ``item_id``
    resolved via ``by_id`` — its row fills the url the entry left blank and
    the source name; on the revise path also a current line re-listed by url
    and name — :func:`match_release_line` — ``previous`` supplying every
    field it doesn't restate). Lines are told apart by
    :func:`release_line_keys`, so two releases announced in one post are two
    lines. Display-only
    snapshots, like the cards — never attached Items, and deliberately
    allowed to share the day with their own story or card (the register vs.
    the detail).

    One guard, dropping with a WARNING + a reviewer-visible ``stage`` anomaly:
    the section's own once-ever rule — no SENT edition has listed the release
    (``listed``, from :func:`listed_release_keys`; the note names the edition
    that did). Intra-list duplicates collapse — with the same WARNING +
    anomaly, since the parser's own dedup reads the entries AS WRITTEN and a
    revise reply can re-list one line twice under its two identities (once
    by the announcement, once by the thread), each carrying a different
    figure correction: the second is lost here, and the reviewer must be
    told (#677 review). An empty result leaves the column None ("no
    section").
    """
    _attach_release_updates(
        issue, [p for p in picks or [] if p is not None and p.update], by_id, targets,
        stage=stage,
    )
    picks = [p for p in picks or [] if p is not None and not p.update]
    current = [e for e in previous or [] if isinstance(e, dict) and e.get("url")]
    relisted: set[int] = set()
    entries: list[dict] = []
    seen: set[str] = set()
    for pick in picks or []:
        if pick is None:
            continue
        item = by_id.get(pick.item_id) if pick.item_id else None
        if pick.item_id and item is None:
            logger.warning(
                "Notable AI Releases: line dropped — item id %s is outside the "
                "%s pool", pick.item_id, stage,
            )
            note_anomaly(
                stage,
                "a notable-releases line was dropped: the editor named an item "
                "id outside the pool",
            )
            continue
        url = (pick.url or (item.url if item is not None else "") or "").strip()
        thread = pick.thread_url
        if item is not None and not pick.url and quick_take_dedup_key(url) != url:
            # The pool row IS the launch thread (an X status) and the entry
            # gave no announcement url: the thread is what we can link.
            thread = thread or url
        if not coverage_key(url):
            continue
        prev = match_release_line(
            {"url": url, "thread_url": thread, "name": pick.name, "note": pick.note},
            current,
        )
        if prev is not None:
            # A re-list (matched by announcement OR thread, and name) is the
            # same line: the name keeps linking to the stored announcement,
            # and an omitted thread is kept (an empty one clears it).
            url = prev.get("url") or url
            if thread is None:
                thread = prev.get("thread_url") or None
        host = _release_host(url)
        name = pick.name or (prev.get("name") if prev else None)
        note = pick.note or (prev.get("note") if prev else None)
        if not name or not (note or "").strip():
            logger.warning(
                "Notable AI Releases: line dropped — no name or note (%s)", url,
            )
            note_anomaly(
                stage,
                f"a notable-releases line was dropped: it carried no name or note ({host})",
            )
            continue
        line_keys = release_line_keys({"url": url, "thread_url": thread, "name": name})
        if line_keys & seen:
            logger.warning(
                "Notable AI Releases: line dropped — it duplicates a line already "
                "in this list (%s)", url,
            )
            note_anomaly(
                stage,
                "a notable-releases line was dropped: it names a release already "
                f"on this edition's list ({host}); if the two entries carried "
                "different figures, only the first was applied",
            )
            continue
        # ``listed`` reads SENT editions only and the issue in hand is never
        # one (a same-run_date duplicate is held), so any hit is a PAST
        # edition — including on a revise re-list.
        ran_on = next((listed[k] for k in line_keys if k in listed), None)
        if ran_on is not None:
            logger.warning(
                "Notable AI Releases: line dropped — our %s edition already listed "
                "that release (%s)", ran_on.isoformat(), url,
            )
            note_anomaly(
                stage,
                "a notable-releases line was dropped: our "
                f"{ran_on.isoformat()} edition already listed that release ({host}); "
                "what has changed since can go in as an update to that line",
            )
            continue
        # A past line from the same post under ANOTHER name is kept — one post
        # can release several models (Luna the day after Sol) — but never
        # silently: the same release re-listed under a new name lands here
        # too, and only the reviewer can tell the two apart (#684 review).
        post_on = next((listed[k] for k in release_keys({"url": url, "thread_url": thread})
                        if k in listed), None)
        if post_on is not None:
            logger.info(
                "Notable AI Releases: line kept — shares its announcement with a "
                "line our %s edition listed under another name (%s)",
                post_on.isoformat(), url,
            )
            note_anomaly(
                stage,
                "a notable-releases line shares its announcement with a line our "
                f"{post_on.isoformat()} edition listed under another name ({host}); "
                "kept as a different release — drop it by reply if it is the same one",
            )

        def _field(value, key_: str):
            if value is not None:
                return value or None
            return (prev.get(key_) or None) if prev else None

        seen |= line_keys
        if prev is not None:
            relisted.add(id(prev))
        entries.append({
            "name": name,
            "url": url,
            "thread_url": thread or None,
            "aa_score": _field(pick.aa_score, "aa_score"),
            "cost": _field(pick.cost, "cost"),
            "kind": _field(pick.kind, "kind"),
            "note": note.strip(),
            "source_name": (
                (item.effective_source_name if item is not None else None)
                or pick.source_name
                or (prev.get("source_name") if prev else None)
                or None
            ),
        })
    # A current line nothing re-listed, whose post a NEW line now carries,
    # was replaced — a rename that also rewrote the note, or "drop Sol, add
    # Luna". Either way its figures (score, cost, kind, thread) were not
    # carried over, and the reviewer must learn that from the ack (#684
    # review: a rename-plus-note blanked them silently).
    for old in current:
        if id(old) in relisted:
            continue
        old_keys = release_keys(old)
        if any(release_keys(e) & old_keys for e in entries):
            logger.warning(
                "Notable AI Releases: a %s line was replaced by a differently-named "
                "line from the same announcement (%s)", stage, old.get("url"),
            )
            note_anomaly(
                stage,
                "a notable-releases line was replaced by a differently-named line "
                f"from the same announcement ({_release_host(old.get('url'))}); the "
                "old line's figures (score, cost, kind, thread) were not carried "
                "over — restate them if they still apply",
            )
    issue.releases = entries or None
    # Logged when every line was refused too (assemble_issue logs an editor
    # that listed none): a silent zero hid a thin edition on 2026-10-08.
    logger.info("Notable AI Releases for %s: %d line%s", issue.run_date,
                len(entries), "" if len(entries) == 1 else "s")


def _attach_release_updates(
    issue: Issue,
    picks: list,
    by_id: dict[str, Item],
    targets: UpdateTargets | None,
    *,
    stage: str = "assembly",
) -> None:
    """Snapshot the editor's updates to past releases onto
    ``issue.release_updates`` (None when it keeps none): each the line a
    visible edition shows that ``assemble.match_release_line`` finds for the
    update's url and name, stored under that line's own name and url, with
    the figures and note the editor gave and the page it read them on (its
    ``source_url``, or the pool row ``item_id`` names). /releases shows it
    under that line once this edition is visible; nothing else reads it, so
    no sent edition changes.

    The update's own name must be the line's (``match_release_line`` with
    the update's note, so its rename reading never applies): one post can
    announce two models, and an update to the one no edition listed is not
    an update to its sibling.

    An edition holds one update per line. On revise, the update the edition
    had for the line (``previous``) lends the figures the editor left out
    when the page is the same, as a re-listed line does ("" takes one off);
    read on another page it replaces it, and its figures are not carried
    over (they were read on the old page), with a note saying so.

    Dropped, each with a WARNING and a reviewer-visible ``stage`` anomaly:
    an update no shown line matches (a release no edition listed is a new
    line, not an update), a second update to one line, one that changes
    nothing /releases already shows for the line (:func:`update_is_new`),
    and an item id outside the pool. On revise a new or changed update
    files a note too, so the ack names it.
    """
    lines = targets.lines if targets is not None else []
    entries = [e for _, e in lines]
    listed_on = {id(e): d for d, e in lines}
    previous = {release_update_key(u): u
                for u in (issue.release_updates or []) if isinstance(u, dict)}
    out: list[dict] = []
    used: set[int] = set()
    for pick in picks:
        host = _release_host(pick.url)
        item = by_id.get(pick.item_id) if pick.item_id else None
        if pick.item_id and item is None:
            reason = "it named an item id outside the pool"
        else:
            source = strip_tracking_params(
                (pick.source_url or (item.url if item is not None else "") or "").strip())
            line = match_release_line(
                {"url": pick.url, "thread_url": None, "name": pick.name, "note": pick.note},
                entries,
            )
            stored = was = None
            replaced = False
            if line is not None:
                was = previous.get(release_update_key(line))
                replaced = was is not None and (
                    coverage_key(_str_field(was, "source_url")) != coverage_key(source))
                lend = {} if replaced else (was or {})
                stored = {"name": line.get("name"), "url": line.get("url"),
                          "listed_on": listed_on[id(line)].isoformat(),
                          "note": pick.note, "source_url": source}
                for key in _UPDATE_FIGURES:
                    given = getattr(pick, key)
                    stored[key] = (given if given is not None else lend.get(key)) or None
            if line is None:
                reason = ("no line a past edition shows matches it; a release no "
                          "edition listed is a new line, not an update")
            elif id(line) in used:
                reason = "it is a second update to one line"
            elif not update_is_new(line, stored, targets.shown.get(release_update_key(line))):
                reason = ("it changes nothing /releases already shows for that line "
                          "(the same figures, or a page an earlier update was read on)")
            else:
                reason = ""
        if reason:
            logger.warning("Notable AI Releases: update dropped — %s (%s)", reason, host)
            note_anomaly(stage, f"a release update was dropped: {reason} ({host})")
            continue
        used.add(id(line))
        out.append(stored)
        if stage == "revise" and stored != was:
            verb = ("added to" if was is None
                    else "replaced, from another page (its figures not carried over), on"
                    if replaced else "changed on")
            note_anomaly(stage, f"a release update was {verb} our {stored['listed_on']} "
                                f"edition's line ({host}); /releases shows it under that "
                                "line once this edition is sent")
    issue.release_updates = out or None


def _attach_icymi(
    issue: Issue,
    picks: list,
    by_id: dict[str, Item],
    covered: dict[str, date],
    used_urls: set[str],
    *,
    stage: str = "assembly",
    previous: list[dict] | None = None,
) -> None:
    """Snapshot the editor's "In Case You Missed It" entries onto ``issue.icymi``.

    ``picks`` are validated ``IcymiPick``s (a pool ``item_id`` resolved via
    ``by_id``, or an id-less url+title the editor found; on the revise path
    also a current entry re-listed by url — ``previous`` supplies the fields
    it doesn't restate). Display-only snapshots, like the Quick Take cards —
    never attached Items.

    One guard drops, with a WARNING + a reviewer-visible ``stage`` anomaly
    (never silently — the reviewer must learn why an entry the editor's note
    promised isn't there): one-appearance-per-piece within this edition
    (``used_urls`` — the story and card URLs placed today). A piece a SENT
    edition already ran (``covered``, the whole-history map from
    :func:`covered_urls`) is KEPT with an anomaly naming that edition: until
    2026-10-25 the section refused any repeat, and the maintainer asked for
    anything to be allowed under a higher bar instead. Intra-list duplicates
    collapse. An empty result leaves the column None ("no section", the
    usual day).
    """
    from ai_news.digest import author_name_snapshot

    prev_by_key: dict[str, dict] = {
        coverage_key(e.get("url")): e
        for e in (previous or []) if isinstance(e, dict) and e.get("url")
    }
    used_keys = {coverage_key(u) for u in used_urls}
    entries: list[dict] = []
    seen: set[str] = set()
    for pick in picks or []:
        if pick is None:
            continue
        item = by_id.get(pick.item_id) if pick.item_id else None
        if pick.item_id and item is None:
            # The parser validated the id against what the editor was shown;
            # the apply-side pool is built separately, and the two once
            # disagreed (a reply-link row the scorer had binned, in no revise
            # pool). Never silent: the editor's note says the entry shipped.
            logger.warning(
                "In Case You Missed It: entry dropped — item id %s is outside "
                "the %s pool", pick.item_id, stage,
            )
            note_anomaly(
                stage,
                "an in-case-you-missed-it entry was dropped: the editor named "
                "an item id outside the pool",
            )
            continue
        url = (item.url if item is not None else pick.url) or ""
        key = coverage_key(url)
        if not key or key in seen:
            continue
        try:
            host = (urlparse(url).hostname or "").lower() or "unknown host"
        except ValueError:
            host = "unknown host"
        if key in used_keys:
            logger.warning(
                "In Case You Missed It: entry dropped — its piece already runs "
                "in this edition as a story or card (%s)", url,
            )
            note_anomaly(
                stage,
                "an in-case-you-missed-it entry was dropped: its piece already "
                f"runs in this edition as a story or quote card ({host})",
            )
            continue
        ran_on = covered.get(key)
        if ran_on is not None:
            # Allowed since 2026-10-25 (it used to be refused: "never covered"
            # was the section's rule). The prompt asks for a higher bar and a
            # note on what changed since; the reviewer sees the repeat named.
            # Composed text only — the host and the edition date, never the
            # third-party URL (the ledger renders unfenced).
            logger.info(
                "In Case You Missed It: entry repeats a piece our %s edition "
                "ran (%s) — kept", ran_on.isoformat(), url,
            )
            note_anomaly(
                stage,
                "an in-case-you-missed-it entry repeats a piece our "
                f"{ran_on.isoformat()} edition already ran ({host}) — kept; "
                "its note should say what changed since",
            )
        prev = prev_by_key.get(key)
        blurb = pick.blurb
        spans = pick.blurb_spans
        if not (blurb or "").strip() and prev is not None:
            # A re-listed entry keeps its note unless the entry gives a new
            # one — an explicit "" counts as "no new note", not as a clear.
            blurb = prev.get("blurb")
            spans = prev.get("blurb_spans") or []
        if not (blurb or "").strip():
            # The parser requires a note on anything that isn't a re-list;
            # a blank one that slipped through (or a re-list whose previous
            # entry carried none) is dropped in the open.
            logger.warning(
                "In Case You Missed It: entry dropped — no why-now note (%s)", url,
            )
            note_anomaly(
                stage,
                "an in-case-you-missed-it entry was dropped: it carried no "
                f"why-now note ({host})",
            )
            continue
        title = (
            (item.title if item is not None and not is_url_titled(item) else None)
            or pick.title
            or (prev.get("title") if prev else None)
            or url
        )
        published = pick.published or (prev.get("published") if prev else None)
        if not published and item is not None and item.published_at:
            published = item.published_at.strftime("%B %Y")
        seen.add(key)
        entries.append({
            "title": title,
            "url": url,
            "blurb": blurb.strip(),
            "blurb_spans": spans or None,
            "source_name": (
                (item.effective_source_name if item is not None else None)
                or pick.source_name
                or (prev.get("source_name") if prev else None)
                or None
            ),
            "author": (item.author if item is not None else None)
            or (prev.get("author") if prev else None),
            "affiliation": (item.author_affiliation if item is not None else None)
            or (prev.get("affiliation") if prev else None),
            "published": published or None,
            **author_name_snapshot(item, prev),
        })
    issue.icymi = entries or None
    if entries:
        logger.info("In Case You Missed It for %s: %d entr%s", issue.run_date,
                    len(entries), "y" if len(entries) == 1 else "ies")


async def _recent_quick_take_urls(session: AsyncSession, lookback: int) -> list[str]:
    """Recent SENT editions' Quick-Take URLs — handed to the picks so the same
    quote isn't run twice."""
    if lookback <= 0:
        return []
    rows = (
        await session.execute(
            select(Issue.quick_takes)
            .where(Issue.status == IssueStatus.SENT, Issue.quick_takes.isnot(None))
            .order_by(Issue.run_date.desc())
            .limit(lookback)
        )
    ).scalars().all()
    urls: list[str] = []
    for takes in rows:
        if not isinstance(takes, list):
            continue
        urls.extend(
            qt["url"] for qt in takes if isinstance(qt, dict) and qt.get("url")
        )
    return urls


async def _recent_quick_take_authors(session: AsyncSession, days: int) -> list[str]:
    """Authors quoted in a SENT edition's Quick Takes within ``days`` — handed to
    the editor as the rotate-the-voices nudge (a soft preference, not a ban).

    Reads the sent cards AND the cards the edition DRAFTED (``draft_snapshot
    ["quick_takes"]``, 2026-09-11): an author whose card the reviewer cut was
    invisible here, so the same voice was drafted six days running (Litt,
    08-11 → 08-30) — a cut is a stronger reason to rotate than a send.
    """
    if days <= 0:
        return []
    cutoff = config.editorial_today() - timedelta(days=days)
    rows = (
        await session.execute(
            select(Issue.quick_takes, Issue.draft_snapshot)
            .where(
                Issue.status == IssueStatus.SENT,
                or_(Issue.quick_takes.isnot(None), Issue.draft_snapshot.isnot(None)),
                Issue.run_date >= cutoff,
            )
            .order_by(Issue.run_date.desc())
            # One edition per run_date; the boundary day makes it days + 1.
            .limit(days + 1)
        )
    ).all()
    authors: list[str] = []
    for takes, draft in rows:
        drafted = draft.get("quick_takes") if isinstance(draft, dict) else None
        for cards in (takes, drafted):
            if not isinstance(cards, list):
                continue
            for qt in cards:
                author = qt.get("author") if isinstance(qt, dict) else None
                if author and author not in authors:
                    authors.append(author)
    return authors


def _clean_lines(raw: str | None) -> str:
    """Normalise a post's text for a quote card, KEEPING the author's line
    breaks and indents: whitespace runs inside a line collapse to one space,
    a line keeps its indent relative to its paragraph's least-indented line,
    a run of blank lines counts as one paragraph break, leading/trailing
    breaks go.

    Until 2026-09-21 this flattened the post onto one line with " | "
    separators, because every card surface rendered the quote inline (the
    HTML part collapsed a newline to a space, the text part indented only
    the first line) and the 2026-09-07 review asked for at least a visible
    boundary between an author's lines. The surfaces render the breaks
    themselves now (``<br>`` on both HTML surfaces, one indented line each
    in the text part), so a post reads as its author laid it out. The indent
    joined them 2026-10-29: a LessWrong take's nested list (sub-items
    numbered from 1 again) read as "1. … 1. … 2. … 2." without it. It is
    capped at ``_QUOTE_MAX_INDENT``: HTML draws it as unbreakable &nbsp;s,
    and a post's ASCII art or pasted code would push a line past the column.
    """
    paras: list[str] = []
    for para in re.split(r"\n\s*\n", raw or ""):
        rows = [(len(ln) - len(ln.lstrip()), " ".join(ln.split()))
                for ln in para.expandtabs(4).split("\n")]
        rows = [(indent, ln) for indent, ln in rows if ln]
        if rows:
            base = min(indent for indent, _ in rows)
            paras.append("\n".join(" " * min(indent - base, _QUOTE_MAX_INDENT) + ln
                                   for indent, ln in rows))
    return "\n\n".join(paras)


# Four levels of a LessWrong list (3 spaces each, as ``_clean_lines`` leaves
# them).
_QUOTE_MAX_INDENT = 12


# A media/long post's API text ends in the post's own t.co self-link(s) — an
# opaque shortlink is noise inside quote marks (the card already links the
# post). ``\s*`` spans the line breaks ``_clean_lines`` keeps, so a run of
# link-only trailing lines is stripped whole.
_TCO_TAIL_RE = re.compile(r"(?:\s*https?://t\.co/\w+)+\s*$")


def _clamp_quote(text: str) -> str:
    """Cut a quote over ``QUICK_TAKE_QUOTE_MAX_CHARS`` at a word boundary with
    an ellipsis; a dangling line break at the cut goes with the cut word."""
    cap = config.QUICK_TAKE_QUOTE_MAX_CHARS
    if len(text) <= cap:
        return text
    head = text[:cap]
    if not text[cap].isspace():
        head = head.rsplit(None, 1)[0]
    return head.rstrip() + "…"


def _quote_text(item: Item) -> str:
    """The verbatim text a Quick-Take card quotes: the item's own summary (the
    tweet body for X items) — never model prose — with the author's line
    breaks kept and clamped to ``QUICK_TAKE_QUOTE_MAX_CHARS``."""
    # A Manifold swing/milestone item's card carries its composed market line
    # (the title: '“answer” reaches 75% on Manifold Markets — “question?”'),
    # NOT the summary — that's our multi-sentence swing narration, which would
    # read as a fake quotation. Keyed on the row's own provenance (host +
    # #swing- fragment), not the nullable engagement keys: a market the API
    # returned no volume/bettors for stores engagement=None, and falling
    # through to the narration here is exactly the fabricated-quote shape the
    # #514 guard exists to stop. Every renderer wraps `quote` in its own
    # double quote marks, so the title's inner curly doubles become singles —
    # they'd otherwise ship doubled (““SSI will release a product” …”).
    if is_manifold_swing_item(item):
        text = _clean_lines(item.title)
        text = text.replace("“", "‘").replace("”", "’")
    else:
        # A stamped summary is the post's own words whole; any other may be a
        # tip's, ending in a private note.
        text = _clean_lines(item.summary if has_verbatim_quote(item)
                            else without_private_note(item.summary))
        text = _TCO_TAIL_RE.sub("", text)
        # The HN adapter's summary carries its own traction line ("264 points,
        # 276 comments on Hacker News" — scorer context, our composed string,
        # not the publication's words). Stats inside quote marks shipped as the
        # 2026-08-05 "quote"; strip it so a text post quotes only its body. (A
        # link post no longer reaches here unstamped — ensure_verbatim_quotes
        # replaces its summary with the destination page's own description, or
        # the quotability guard drops the pick.) Gated to rows the HN adapter
        # actually produced (they always carry engagement.hn_points) so a tweet
        # ABOUT an HN thread that happens to end with the phrase can't be
        # truncated by the lexical match. The strip lives in itemops because
        # has_own_text reads through it too: a text post whose summary is the
        # traction line alone has nothing to quote.
        text = strip_hn_traction(item, text)
        # Both strips are anchored at the end, so noise that sat on its own
        # line leaves that line's break behind ("New paper!\nDetails:\n" —
        # the #629 review's dangling separator, in its new shape). Trim it
        # AFTER the strips, never by re-ordering them.
        text = text.strip()
        if not text:
            text = _TCO_TAIL_RE.sub("", _clean_lines(item.title)).strip()
    return _clamp_quote(text)


# Typographic variants an editor's copy of a post may not preserve. Compared
# folded, cut on the original text, so the card still shows the post's own
# characters.
_EXCERPT_FOLD = {"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-"}

# A cut that keeps less than this is no card ("The…"): the attach ships the
# whole post instead, with an anomaly (#769 review). Both editor prompts name
# the figure — keep them in step.
_EXCERPT_MIN_CHARS = 40


def _fold_chars(text: str) -> list[tuple[str, int]]:
    """``text``'s non-whitespace characters, folded, each with its index in
    ``text`` ("…" counts as the three dots an editor may type instead; a run
    of dashes is one, so "--" or "-" typed for "—" still matches)."""
    out: list[tuple[str, int]] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        if ch == "…":
            out.extend((".", i) for _ in range(3))
            continue
        c = _EXCERPT_FOLD.get(ch, ch)
        if c == "-" and out and out[-1][0] == "-":
            out[-1] = ("-", i)  # the run ends here: a cut after it keeps it all
        else:
            out.append((c, i))
    return out


def _excerpt_quote(full: str, excerpt: str | None) -> str | None:
    """Cut a card's quote to the editor's ``excerpt`` — one passage of the
    post's own words (its opening, or any run of consecutive sentences or
    paragraphs) — with an ellipsis on each side it leaves out; the card links
    the whole post. Returns ``full`` when there is nothing to cut, and None
    when the excerpt is NOT a passage of the post (the caller ships the whole
    post: a card never quotes words the post doesn't contain).

    Whitespace is ignored in the match, so a copy that ran the author's line
    breaks together still matches, and the cut keeps the author's layout.
    Retro 2026-10-09: a long post shipped whole as a card ("could we just
    show the first paragraph … We should decide intelligently how much to
    include for really long Quick Takes"), and the revise editor could only
    change the note. Retro 2026-10-23: the opening alone was not enough —
    the reviewer picked "Neel Nanda's last paragraph … Andrew's first one,
    Alex's first three … using how every many paragraphs are needed to
    convey it", so the passage may start anywhere.
    """
    want = (excerpt or "").strip()
    # The editor may mark its own cuts; the card adds the ellipses itself.
    for mark in ("…", "..."):
        if want.endswith(mark):
            want = want[: -len(mark)].rstrip()
            break
    for mark in ("…", "..."):
        if want.startswith(mark):
            want = want[len(mark):].lstrip()
            break
    if not want:
        return full
    have = _fold_chars(full)
    need = "".join(c for c, _ in _fold_chars(want))
    # Every folded entry is one character, so the match is a plain find; the
    # first occurrence wins when a passage repeats (accepted: the 40-char
    # floor makes a repeat that long rare, and either copy is the post's own
    # words).
    at = "".join(c for c, _ in have).find(need) if need else -1
    if at < 0:
        return None
    start = have[at][1]
    end = have[at + len(need) - 1][1] + 1
    # A match that starts or ends inside a word widens to the whole word: a
    # card never shows a fragment ("…c def g…" for "cd efg", #827 review).
    while start > 0 and not full[start - 1].isspace():
        start -= 1
    while end < len(full) and not full[end].isspace():
        end += 1
    head = bool(full[:start].strip())
    rest = full[end:].strip()
    # A lone "…" left over is ``_clamp_quote``'s mark: the post goes on past
    # the cap, so a cut that keeps the head still closes with one (#827).
    if not head and rest in ("", "…"):
        return full
    # Indents stay relative to the line the cut starts on: a passage opening
    # on a list's sub-item would otherwise show it flush left over siblings
    # still indented (#858 review).
    line = full[full.rfind("\n", 0, start) + 1:]
    lead = len(line) - len(line.lstrip(" "))
    cut = _clean_lines(" " * lead + full[start:end]).lstrip(" ")
    return ("…" if head else "") + cut + ("…" if rest else "")


def quick_take_dedup_key(url: str) -> str:
    """Canonical identity for the card dedup's URL matching.

    The same X post routinely reaches the pipeline under different URL
    strings — x.com vs twitter.com host, a ``?s=20`` share tail, a
    handle-less ``/i/web/status/`` share link, a handle changed since — and
    an exact-string match waves the repeat through (how the same post shipped
    as a card on 2026-08-10 AND 2026-08-12). A status URL's identity is its
    tweet id, so key on that. Every other URL stays the raw string on
    purpose: Manifold swing URLs are unique per day BY their fragment, so a
    generic strip-the-noise normalization would over-dedupe them.
    """
    parsed = parse_status_url(url or "")
    if parsed is not None:
        return f"x-status:{parsed[1]}"
    return url or ""


def card_quotable(item: Item, unquotable: frozenset[str] | set[str] = frozenset()) -> bool:
    """May a Quick-Take card quote ``item``'s own text? ONE rule for two readers.

    ``unquotable`` is ``ensure_verbatim_quotes``' verdict (unfetchable X posts +
    model-prose non-X rows); the inline provenance check is the belt for an
    item that never passed through it (an X status URL or an HN link post
    with no verbatim stamp). ``_attach_quick_takes`` drops a pick this returns
    False for — and the assembly prompt now shows the same verdict on the
    candidate line ("quotable: no") so the editor never spends a pick on a
    card that is bound to vanish at attach (three of five did in the offline
    trace, each leaving only an OPERATIONAL NOTES line). Keep the two callers
    on this helper: a pool that says "quotable" while attach says no is the
    2026-08-04/05 shape (a card the reviewer asked for twice, dropped twice)."""
    if str(item.id) in unquotable:
        return False
    if (parse_status_url(item.url or "") is not None or is_hn_link_post(item)) \
            and not has_verbatim_quote(item):
        return False
    # A row with no captured text would quote its own headline, which for a
    # slug-titled html row is a de-hyphenated URL (the 2026-11-19 card). A
    # Manifold swing's card IS its composed title; a stamped post's title is
    # the post's own opening.
    if not (has_own_text(item) or has_verbatim_quote(item) or is_manifold_swing_item(item)):
        return False
    return True


def _shown_image_text(
    item: Item, pick, seen_pictures, kept: dict[str, str] | None,
) -> str:
    """The words from the post's picture a card shows, or "" (see
    ``_attach_quick_takes``: the one place a card gets them)."""
    held = (kept or {}).get(quick_take_dedup_key(item.url or ""), "") or ""
    text = getattr(pick, "image_text", None)
    if text is None:
        return held
    text = _clamp_quote(_clean_lines(text))
    # The words the card already shows, given back unchanged but for their
    # spacing (a revise re-listing the card echoes its CURRENT QUICK TAKES
    # line), were held to a look when they were added: the card keeps them.
    if held and text.split() == held.split():
        return held
    if not text or str(item.id) in seen_pictures:
        return text
    logger.warning(
        "Quick Take image text left off — this call's editor was not shown a "
        "picture of the post (%s)", item.url)
    note_anomaly(
        "quick-takes",
        "a card's text from the post's picture was left off: the editor that "
        f"wrote it was not shown that picture in its call (item {item.id})",
    )
    return ""


def _attach_quick_takes(
    issue: Issue,
    chosen: list,
    quick_by_id: dict[str, Item],
    used_urls: set[str],
    unquotable: frozenset[str] | set[str] = frozenset(),
    *,
    seen_pictures: frozenset[str] | set[str] = frozenset(),
    kept_image_texts: dict[str, str] | None = None,
) -> None:
    """Snapshot the editor's Quick-Take picks onto ``issue.quick_takes`` (JSON list).

    ``chosen`` is the assembly result's ``quick_takes`` (AssembledItems whose
    item_ids come from the Quick-Take candidates). Display-only snapshots —
    the takes never enter the news list, item_count, trends, or the dedup
    lookback. ``quote`` is the item's own text (see ``_quote_text``), cut to
    the pick's ``excerpt`` when the editor gave the post's opening words (see
    ``_excerpt_quote``); ``blurb`` is the editor's optional framing note. Picks whose URL was quoted
    in a recent edition (or earlier in this list) are dropped — matched via
    :func:`quick_take_dedup_key`, so an X post can't dodge the veto by
    arriving under a differently-spelled status URL. An empty result
    leaves the column None so "no section" stays distinguishable from [].

    The misquote guard: a pick whose summary isn't verifiably verbatim —
    ``unquotable`` is ``ensure_verbatim_quotes``' verdict (unfetchable X posts
    + model-prose non-X rows), and the inline X-stamp check is the belt for a
    pick that never passed through it — is dropped, never quoted. A missing
    card beats a fabricated quote, and the preview appendix marks the
    candidate unquotable so the reviewer knows why it vanished.

    The picture's words: a pick's ``image_text`` (the words printed in the
    post's picture, as the editor copied them) ships as the card's
    ``image_text`` only when ``seen_pictures`` holds the pick's id: the call
    that wrote it was shown one of that post's pictures itself
    (``media._Views.seen_posts``), never only another model's reading of
    it. Code can check that the editor saw the picture, not that it copied
    the words right: that rests on the editor. Otherwise the card ships
    without it, with an anomaly. On revise, a pick with no opinion
    (``image_text`` None), or one that gives back the words its card
    already shows, keeps them from ``kept_image_texts`` (keyed by
    ``quick_take_dedup_key``), which the call that added them was held to.
    """
    from ai_news.digest import author_name_snapshot

    takes: list[dict] = []
    seen: set[str] = {quick_take_dedup_key(u) for u in used_urls}
    for pick in chosen or []:
        if pick is None or not pick.item_id:
            continue
        item = quick_by_id.get(pick.item_id)
        if item is None:
            continue
        if quick_take_dedup_key(item.url) in seen:
            # The tweet-id keying makes this fire where a repeat used to ship
            # invisibly — leave a trace, or an editor's 5 picks silently
            # becoming 3 cards has no explanation anywhere.
            logger.info(
                "Quick Take skipped — already quoted recently or placed in "
                "the news list (%s)", item.url,
            )
            continue
        if not card_quotable(item, unquotable):
            logger.warning(
                "Quick Take dropped — no verified verbatim text for %s "
                "(a model-written summary would ship as a fake quote)", item.url,
            )
            # Reviewer-visible, not just journald: on the assembly path this
            # rides today's OPERATIONAL NOTES appendix; on the revise-apply
            # path it lands in Issue.ops_notes via the post-revise drain (and
            # the retro export) — the 2026-08-04/05 cards a reviewer asked for
            # twice were dropped here with the revise note claiming "applied".
            # Ledger contract: our own composed text — the host and OUR row id
            # (which makes each dropped pick traceable through the ledger's
            # (stage, message) dedupe), never the third-party URL itself.
            try:
                host = (urlparse(item.url or "").hostname or "").lower() or "unknown host"
            except ValueError:
                host = "unknown host"
            note_anomaly(
                "quick-takes",
                f"a chosen quick-take card was dropped at attach — no verifiable "
                f"verbatim text for the picked item ({host}, item {item.id})",
            )
            continue
        seen.add(quick_take_dedup_key(item.url))
        quote = _quote_text(item)
        if pick.excerpt:
            cut = _excerpt_quote(quote, pick.excerpt)
            if cut is None:
                problem = "is not a passage of its post"
            elif cut != quote and len(cut.strip("…")) < _EXCERPT_MIN_CHARS:
                problem = f"kept under {_EXCERPT_MIN_CHARS} characters of its post"
            else:
                problem = None
                quote = cut
            if problem:
                logger.warning(
                    "Quick Take excerpt %s — the whole post ships (%s)",
                    problem, item.url,
                )
                # On revise the excerpt may be the card's kept cut, not one
                # the editor gave — the note names both.
                note_anomaly(
                    "quick-takes",
                    f"a card's excerpt (or, on a revise, the cut it kept) "
                    f"{problem}, so the whole post shipped (item {item.id})",
                )
        image_text = _shown_image_text(item, pick, seen_pictures, kept_image_texts)
        takes.append({
            "title": item.title,
            "url": item.url,
            "quote": quote,
            "blurb": (pick.blurb or "").strip() or None,
            "source_name": item.effective_source_name or None,
            "author": item.author or None,
            "affiliation": item.author_affiliation or None,
            **author_name_snapshot(item),
            **({"image_text": image_text} if image_text else {}),
        })
    if takes:
        issue.quick_takes = takes
    # Logged when empty too: a silent zero hid a thin edition on 2026-10-08.
    logger.info("Quick Takes for %s: %d card(s)", issue.run_date, len(takes))


# --- What an edition published --------------------------------------------------
#
# ONE walker (``edition_pages``) and one page identity (``page_keys``) for
# the "did this page already run?" readers. Until 2026-11-11 each reader
# walked an edition's stories, cards, ICYMI entries and release lines itself
# and keyed them with whichever URL key it had been written with, so one sent
# edition had several answers: the pool filter knew an ICYMI paper had run,
# the selection audit called its row a card, and the editor's memory told the
# next day's editor it had been dropped in review. A new section that
# publishes pages is added to ``edition_pages``;
# docs/editorial.md#what-an-edition-published lists who reads it, and which
# readers still walk or key the lists themselves and why.

STORY, CARD, ICYMI, RELEASE = "story", "card", "icymi", "release"
# The kinds an edition runs OUTSIDE its item list (display snapshots).
SNAPSHOT_KINDS = (CARD, ICYMI, RELEASE)


def page_keys(url: str | None) -> frozenset[str]:
    """A page's identities. Two URLs are the same page when their key sets
    intersect.

    Both URL keys at once: :func:`quick_take_dedup_key` (an X post is its
    tweet id, anything else the exact string) and :func:`coverage_key` (host
    without ``www.``, no trailing slash, arXiv pdf/version variants folded).
    A Manifold swing URL is its exact string and nothing else: its fragment
    IS the page (one per market per day) and ``coverage_key`` drops it.
    Empty for a blank URL."""
    u = (url or "").strip()
    if not u:
        return frozenset()
    if is_manifold_swing_url(u):
        return frozenset({u})
    return frozenset({quick_take_dedup_key(u), coverage_key(u)}) - {""}


def withdrawn_pages(corrections) -> list[tuple[str, str, str]]:
    """The pages a correction REMOVED from a sent edition, as ``(kind, url,
    title)``, read from ``Issue.corrections`` (the column's value; anything
    else, None included, is no pages).

    A removed story's row is detached from its issue and a removed card,
    entry or release line leaves its snapshot list, so no reader of the
    edition as it now stands can see them; but the piece reached every inbox,
    and "did this page already run?" must go on answering yes. The correction
    records what it took down (``corrections._removed``), and every reader of
    what an edition published adds these: :func:`edition_pages` (so the
    footprint, the pool filter and the editor's memory), the dedup list, the
    never-covered scan, the release once-ever rule and the appearance index.
    A release line's announcement and launch thread are two entries with one
    name."""
    out: list[tuple[str, str, str]] = []
    for c in corrections if isinstance(corrections, list) else []:
        for ch in (c.get("changes") if isinstance(c, dict) else None) or []:
            if not (isinstance(ch, dict) and ch.get("op") == "removed"
                    and ch.get("kind") in (STORY, *SNAPSHOT_KINDS)):
                continue
            for u in (ch.get("url"), ch.get("thread_url")):
                if isinstance(u, str) and u.strip():
                    out.append((ch["kind"], u.strip(), str(ch.get("title") or "")))
    return out


def edition_pages(issue, items=()) -> list[tuple[str, str]]:
    """Every page an edition ran, as ``(kind, url)`` in reading order: its
    stories (``items``: the rows attached to it, or anything with a ``url``),
    then its Quick Take cards, In Case You Missed It entries and Notable AI
    Releases lines (the announcement, then the launch thread), then anything
    a correction has since taken down (:func:`withdrawn_pages`: it ran). The
    snapshots are read through ``digest``'s accessors, so a malformed entry
    counts for nothing here exactly as it renders nothing. ``issue`` may be a
    query row carrying the three snapshot columns (and ``corrections``, for
    the withdrawn pages)."""
    from ai_news.digest import _issue_icymi, _issue_quick_takes, _issue_releases

    pages = [(STORY, it.url) for it in items if (it.url or "").strip()]
    pages += [(CARD, qt["url"]) for qt in _issue_quick_takes(issue)]
    pages += [(ICYMI, e["url"]) for e in _issue_icymi(issue)]
    for e in _issue_releases(issue):
        pages.append((RELEASE, e["url"]))
        if (e.get("thread_url") or "").strip():
            pages.append((RELEASE, e["thread_url"]))
    pages += [(kind, url) for kind, url, _title
              in withdrawn_pages(getattr(issue, "corrections", None))]
    return pages


def edition_footprint(issue, items=(), kinds=None) -> dict[str, str]:
    """:func:`edition_pages` keyed by :func:`page_keys`: page key → the kind
    that page ran as. ``kinds`` narrows the question to some sections. A
    page that ran twice in one edition (a release line shares the day with
    its own story or card) keeps the kind LATER in reading order. Read one
    URL with :func:`page_kind`; union several editions with ``dict.update``."""
    footprint: dict[str, str] = {}
    for kind, url in edition_pages(issue, items):
        if kinds is None or kind in kinds:
            footprint.update(dict.fromkeys(page_keys(url), kind))
    return footprint


def page_kind(footprint: dict[str, str], url: str | None) -> str | None:
    """The kind ``url``'s page ran as in ``footprint``, or None. The exact
    identity (tweet id / the string itself) is asked before the folded one,
    so the answer doesn't depend on set order when the two keys disagree."""
    exact = quick_take_dedup_key((url or "").strip())
    for key in sorted(page_keys(url), key=lambda k: k != exact):
        if key in footprint:
            return footprint[key]
    return None


def snapshot_keys(
    issue: Issue, kinds: tuple[str, ...] = SNAPSHOT_KINDS
) -> tuple[set[str], set[str]]:
    """The pool filter's keys for what an edition runs OUTSIDE its item list:
    ``(card_keys, listed_keys)``, read with :func:`_in_snapshots`.

    The pages come from :func:`edition_pages`; the keys are narrower than
    :func:`page_keys` and differ by kind, as they did before the walker was
    shared: a Quick-Take card by :func:`quick_take_dedup_key` only (tweet id
    for X statuses, else the exact string), an In Case You Missed It entry
    by :func:`coverage_key` only (arXiv pdf/version variants folded), a
    Notable AI Releases line by :func:`release_keys` (both). Widening the
    first two to ``page_keys`` would retire more rows (a card's page under
    another spelling, an ICYMI tweet under another host), so it is a
    decision about the no-repeat rule, not a refactor. ``kinds`` narrows the
    answer to some sections (``review._uncarded``: today's cards and
    entries, not its release lines)."""
    cards: set[str] = set()
    listed: set[str] = set()
    for kind, url in edition_pages(issue):
        if kind not in kinds:
            continue
        if kind == CARD:
            cards.add(quick_take_dedup_key(url))
        elif kind == ICYMI:
            listed.add(coverage_key(url))
        elif kind == RELEASE:
            # A release line retires its rows the same way (the announcement
            # AND the launch thread): the register mentioned it.
            listed |= release_keys({"url": url})
    return cards, listed


def _in_snapshots(item: Item, card_keys: set[str], icymi_keys: set[str]) -> bool:
    url = item.url or ""
    tweet_key = quick_take_dedup_key(url)
    # The second set carries the release lines' thread keys (tweet id) too.
    return (tweet_key in card_keys
            or coverage_key(url) in icymi_keys or tweet_key in icymi_keys)


async def sent_snapshot_keys(
    session: AsyncSession, lookback: int
) -> tuple[set[str], set[str]]:
    """:func:`snapshot_keys` unioned over the last ``lookback`` SENT editions
    that carried a card or an ICYMI entry (an edition with neither takes no
    slot, so the horizon can reach past ``lookback`` editions in all) — the
    standing "we already ran this as a card / an ICYMI entry" filter every
    candidate pool applies (:func:`exclude_sent_snapshots`). Empty for
    ``lookback <= 0``."""
    cards: set[str] = set()
    icymi: set[str] = set()
    if lookback <= 0:
        return cards, icymi
    rows = (
        await session.execute(
            select(Issue)
            .where(
                Issue.status == IssueStatus.SENT,
                # ...or a correction: it may have taken down the edition's
                # only card, which still ran (withdrawn_pages).
                or_(Issue.quick_takes.isnot(None), Issue.icymi.isnot(None),
                    Issue.releases.isnot(None), Issue.corrections.isnot(None)),
            )
            .order_by(Issue.run_date.desc())
            .limit(lookback)
        )
    ).scalars().all()
    for issue in rows:
        c, i = snapshot_keys(issue)
        cards |= c
        icymi |= i
    return cards, icymi


def exclude_sent_snapshots(
    items: list[Item], card_keys: set[str], icymi_keys: set[str]
) -> list[Item]:
    """``items`` minus the posts a recent SENT edition ran as a card or an
    ICYMI entry — the pool-side rule behind :func:`mark_carded_items_included`
    (which is a one-shot sweep at the send: a sibling row for the same tweet
    still NEW at that moment, or ingested afterwards under another spelling,
    would otherwise score the next morning and re-list for its whole window).
    Applied to assembly's eligible pool and the two review pools."""
    if not card_keys and not icymi_keys:
        return items
    return [it for it in items if not _in_snapshots(it, card_keys, icymi_keys)]


async def mark_carded_items_included(session: AsyncSession, issue: Issue) -> list[Item]:
    """Take the rows behind a SENT edition's cards + ICYMI entries out of the
    candidate pools: ``status=INCLUDED``, ``issue_id`` left None.

    A card or an ICYMI entry is a display-only snapshot — attach never links
    the row — so until 2026-09-17 the item behind every sent card stayed
    ``SCORED``/unattached and was listed AGAIN, for the rest of the 2-day
    window, in every pool built after the send: the next morning's news +
    Quick-Take candidates, the preview's REJECTED STORIES (tagged YOUR TIP
    and "also a Quick Take candidate" for a tipped tweet, the loudest case —
    tips score 90, so a carded tip rode BOTH appendices) and QUICK TAKE
    CANDIDATES, and the revise pools. ``review._uncarded`` hid only the
    current edition's own cards, and the editor-facing "do NOT pick these
    again" list is not something the reviewer sees. The row DID make an
    edition, so INCLUDED is the honest status; ``issue_id`` stays None because
    a card is not an item of the issue (``digest`` loads items by issue_id,
    trends pins ``issue_id IN sent AND INCLUDED`` — neither sees these). The
    flip is what makes a re-tip of the post moot (``tips.process_tips``); the
    standing pool rule is :func:`exclude_sent_snapshots`.

    Called from :func:`digest.send_issue` at the SENT stamp (never on a
    dry-run / unmarked test send), best-effort under a SAVEPOINT there — the
    emails are already out, so a failure here must never roll the stamp back
    into a re-broadcast. Matched by :func:`snapshot_keys` over the exact URLs
    plus the window-bounded pool, so a same-tweet row spelled twitter.com /
    ``?s=20`` or a paper ingested as ``/pdf/…v2`` retires with its entry.
    Returns the rows marked (for the caller's log).
    """
    card_keys, icymi_keys = snapshot_keys(issue)
    if not card_keys and not icymi_keys:
        return []
    urls = [url for _kind, url in edition_pages(issue)]
    window_start = datetime.now(timezone.utc) - timedelta(
        days=config.CANDIDATE_WINDOW_DAYS
    )
    rows = (
        await session.execute(
            select(Item).where(
                Item.status == ItemStatus.SCORED,
                Item.issue_id.is_(None),
                or_(Item.url.in_(urls), Item.fetched_at >= window_start),
            )
        )
    ).scalars().all()
    marked = [it for it in rows if _in_snapshots(it, card_keys, icymi_keys)]
    for it in marked:
        it.status = ItemStatus.INCLUDED
    if marked:
        logger.info(
            "Issue %s: %d card/ICYMI item(s) marked INCLUDED, out of the "
            "candidate pools: %s", issue.run_date, len(marked),
            "; ".join(repr((it.title or "")[:80]) for it in marked),
        )
    return marked


async def release_items(
    session: AsyncSession, issue: Issue, *, renew_window: bool = False
) -> list[Item]:
    """Detach every item ``issue`` holds and put it back in the candidate
    pool (SCORED, unplaced, its blurb cleared). Returns them in edition order.

    The ONE detach for an edition that will never send: a husk
    (``reclaim_stale_issues``) and a held edition that expired
    (``review.expire_superseded_hold``). ``renew_window`` re-stamps
    ``fetched_at``, as every other re-entry does (a tip, a reply link, the
    karma resurrect): a husk is reclaimed within the day, inside its items'
    window, but an expired hold kept its items out of the pool for at least a
    day of the two-day ``CANDIDATE_WINDOW_DAYS``, so without the stamp they
    would be freed already too old for any pool, and lost unseen.
    """
    items = (
        await session.execute(
            select(Item).where(Item.issue_id == issue.id).order_by(Item.position)
        )
    ).scalars().all()
    now = datetime.now(timezone.utc)
    for it in items:
        it.issue_id = None
        it.position = None
        it.blurb = None
        it.blurb_spans = None
        it.recommended = False
        it.status = ItemStatus.SCORED
        if renew_window:
            it.fetched_at = now
    return list(items)


async def reclaim_stale_issues(
    session: AsyncSession, stale_issues: list[Issue] | None = None
) -> None:
    """Release items stranded in never-sent, not-in-review issues.

    A crash between assembly's commit and the preview marking IN_REVIEW, or an
    ops-panel test run earlier in the day, leaves a DRAFT/ASSEMBLED issue
    holding INCLUDED items — invisible to finalize (which only sends
    IN_REVIEW) and, because ``issue_id`` is set, blocking those stories from
    every future digest. Put the items back in the candidate pool (SCORED,
    detached) and delete the husk: it must not linger where the dedup lookback
    would treat it as "recently sent" and suppress its own stories. IN_REVIEW
    (a live review) and SENT (history) are never touched.

    With no ``stale_issues`` it sweeps every DRAFT/ASSEMBLED issue: assembly
    calls it that way, under the pipeline lock (``run.pipeline_lock``), so no
    other pipeline run is in progress and every such issue is a finished or
    crashed run's husk — never a live preview's issue mid check-ins, which an
    unserialised manual or panel run used to delete (2026-11-07 audit,
    ISSUE-8). ``apply_feedback`` passes the same-day test-run husks it frees
    for the review (ISSUE-3).
    """
    if stale_issues is None:
        stale_issues = (
            await session.execute(
                select(Issue).where(
                    Issue.status.in_([IssueStatus.DRAFT, IssueStatus.ASSEMBLED])
                )
            )
        ).scalars().all()
    if not stale_issues:
        return
    for stale in stale_issues:
        items = await release_items(session, stale)
        await session.delete(stale)
        logger.warning(
            "Reclaimed %d item(s) from stale %s issue %s (superseded; husk deleted)",
            len(items), stale.status, stale.run_date,
        )
    await session.flush()


async def near_cut_items(session: AsyncSession, window_start: datetime) -> list[Item]:
    """The items the scorer rated just under the candidate bar, for the
    assembly editor's JUST UNDER THE CUT list: scored ``NEAR_CUT_MIN_SCORE``
    up to ``RELEVANCE_THRESHOLD`` - 1 inside the candidate window, in no
    edition, not Quick-Take-flagged (those are in the card pool already),
    highest score first, at most ``NEAR_CUT_MAX``. A post a recent SENT
    edition already ran as a card or an entry is left out, as it is from the
    pools (``exclude_sent_snapshots``).

    Below the bar the scorer DROPs an item (``score.py``), and a story freed
    from an unsent edition goes back to SCORED, so both statuses are read; an
    aged-out row carries score 0 and a retired one keeps its score of the bar
    or more, so neither is in the band. The editor may run one as a story by
    its id (``assemble_issue``'s placement map); nothing else reads the list,
    and nothing here changes a row."""
    if config.NEAR_CUT_MAX <= 0 or config.NEAR_CUT_MIN_SCORE >= config.RELEVANCE_THRESHOLD:
        return []
    rows = (
        await session.execute(
            select(Item)
            .where(
                Item.status.in_([ItemStatus.SCORED, ItemStatus.DROPPED]),
                Item.issue_id.is_(None),
                Item.fetched_at >= window_start,
                Item.quick_take.is_not(True),
                Item.relevance_score >= config.NEAR_CUT_MIN_SCORE,
                Item.relevance_score < config.RELEVANCE_THRESHOLD,
            )
            .options(selectinload(Item.source))
            .order_by(Item.relevance_score.desc(), Item.fetched_at.desc())
            .limit(config.NEAR_CUT_MAX * 2)
        )
    ).scalars().all()
    rows = exclude_sent_snapshots(
        rows, *await sent_snapshot_keys(session, config.QUICK_TAKES_DEDUP_LOOKBACK)
    )
    return rows[: config.NEAR_CUT_MAX]


async def assemble_issue(
    session: AsyncSession,
    provider: LLMProvider | None = None,
    run_date: date | None = None,
    target: int | None = None,
    retire_covered: bool = True,
) -> Issue:
    """Build (but do not send) today's Issue. Returns it (possibly empty).

    ``retire_covered=False`` skips retiring ``already_covered`` candidates —
    for dry-runs and ops-panel test runs (run.py's raw-feed gate), whose
    issues ``reclaim_stale_issues`` later undoes: a throwaway run's dedup
    judgement must not permanently alter the real morning run's pool
    (retired items have ``issue_id=None``, so the reclaim sweep can't
    reverse them).
    """
    provider = provider or get_provider()
    # The edition date is the editorial-timezone calendar day, not UTC: the
    # scheduled Sydney-morning run starts at ~21:30 UTC the *previous* day, so
    # a UTC date would stamp every edition with yesterday's date (and make a
    # daytime-Sydney manual run collide with the same-run_date guards).
    run_date = run_date or config.editorial_today()
    target = target or config.ISSUE_TARGET_ITEMS

    await reclaim_stale_issues(session)

    window_start = datetime.now(timezone.utc) - timedelta(
        days=config.CANDIDATE_WINDOW_DAYS
    )
    # Eligible = news candidates (score >= threshold) OR Quick-Take-flagged
    # items (kept as candidates even below threshold — they're quotable, not
    # news).
    eligible = (
        await session.execute(
            select(Item)
            .where(
                Item.status == ItemStatus.SCORED,
                Item.issue_id.is_(None),
                Item.fetched_at >= window_start,
                or_(
                    Item.relevance_score >= config.RELEVANCE_THRESHOLD,
                    Item.quick_take.is_(True),
                ),
            )
            .options(selectinload(Item.source))
            .order_by(Item.relevance_score.desc())
        )
    ).scalars().all()
    # Posts a recent SENT edition already ran as a card or an ICYMI entry are
    # not candidates for anything (2026-09-17): the send flips the row it had
    # (mark_carded_items_included), and this standing filter covers a sibling
    # row — the same tweet under another spelling, scored after the send.
    eligible = exclude_sent_snapshots(
        eligible, *await sent_snapshot_keys(session, config.QUICK_TAKES_DEDUP_LOOKBACK)
    )
    # The scorer's flag is a ROUTING HINT, not a wall (2026-08-05 — it used
    # to be exclusive, so a headline-level misjudgement silently locked a real
    # story out of the news list): a quick-take-flagged item that also clears
    # the news threshold appears in BOTH lists, and the editor — which has the
    # repaired verbatim text in hand and can web_fetch the page — makes the
    # final story-vs-card call. Below the threshold a flagged item stays
    # section-only (it survived scoring *because* of the flag, not as news).
    candidate_items = [
        it for it in eligible
        if (it.relevance_score or 0) >= config.RELEVANCE_THRESHOLD
    ]
    quick_items = [it for it in eligible if it.quick_take]
    # Titles the scorer put just under the bar: the editor may run one.
    near_items = await near_cut_items(session, window_start) if candidate_items else []

    issue = Issue(run_date=run_date, status=IssueStatus.DRAFT)
    session.add(issue)
    await session.flush()

    if not candidate_items:
        issue.status = IssueStatus.ASSEMBLED
        issue.item_count = 0
        # The "Digest: " house prefix is guaranteed on EVERY subject, including
        # this no-candidates literal (providers apply it too; this is the
        # assignment-site belt).
        issue.subject = _ensure_digest_prefix(
            f"AI News — {run_date.isoformat()} (no items today)"
        )
        logger.info("Assembly: no candidates for %s", run_date)
        return issue

    # Make X-status/HN picks quotable BEFORE the editor sees ANY pool: fetch
    # each unverified post's real text (scout/roundup/tip items carry
    # model-written descriptions), so the editor quotes — and writes its
    # framing note against — the author's actual words, and the attach guard
    # below can trust the summary. Best-effort; an unstamped item just can't
    # be quoted. Runs before the candidate snapshots below because advisory
    # routing puts an above-threshold flagged item in the news pool too (same
    # ORM rows): the repair mutates title/summary in place, and the editor
    # must route on ONE consistent text — not pick a story off the unrepaired
    # HN headline while the take line shows the page's own words.
    unquotable = await ensure_verbatim_quotes(session, quick_items)
    # The repair above may have found pictures on a post that reached us as a
    # tip or a scout's row (``note_x_media``): look at those now, so the
    # editor reads what they show (only unread attachments; never raises).
    await read_post_media(provider, quick_items, budget_s=CRITICAL_PATH_BUDGET_S)
    # Where a recent edition already put each candidate's page in front of
    # readers — as a story, or a link inside one — for its `seen:` line.
    seen_index = await appearance_index(session)
    candidates = [
        AssembleCandidate(
            item_id=str(it.id), title=it.title, url=it.url, summary=it.summary or "",
            source_name=it.effective_source_name,
            relevance_score=it.relevance_score or 0,
            relevance_reason=it.relevance_reason or "",
            categories=it.categories or {},
            published=it.published_at.strftime("%Y-%m-%d") if it.published_at else None,
            maintainer_pick=it.maintainer_pick,
            engagement=it.engagement,
            url_titled=needs_headline(it),
            seen=seen_payload(seen_index, it.url),
        )
        for it in candidate_items
    ]
    # The Quick-Take candidates the editor may quote between news and closers.
    quick_take_candidates = [
        AssembleCandidate(
            item_id=str(it.id), title=it.title, url=it.url, summary=it.summary or "",
            source_name=it.effective_source_name,
            relevance_score=it.relevance_score or 0,
            relevance_reason=it.relevance_reason or "",
            engagement=it.engagement,
            author=it.author or "",
            # A tipped tweet is quick-take-flagged by the tips step; the card
            # pool line renders the MAINTAINER PICK flag so the editor knows
            # the strong-inclusion default applies to the card.
            maintainer_pick=it.maintainer_pick,
            # The attach guard's verdict, shown up front (see card_quotable).
            quotable=card_quotable(it, unquotable),
            seen=seen_payload(seen_index, it.url),
        )
        for it in quick_items
    ]
    near_cut_candidates = [
        AssembleCandidate(
            item_id=str(it.id), title=it.title, url=it.url, summary="",
            source_name=it.effective_source_name,
            relevance_score=it.relevance_score or 0,
        )
        for it in near_items
    ]
    recent = await _recent_issue_items(session, config.DEDUP_LOOKBACK_ISSUES)
    recent_quick_urls = await _recent_quick_take_urls(
        session, config.QUICK_TAKES_DEDUP_LOOKBACK
    )
    recent_quick_authors = await _recent_quick_take_authors(
        session, config.QUICK_TAKES_AUTHOR_COOLDOWN_DAYS
    )
    # The framed-against-trends promise: hand the editor our own sent-history
    # aggregates so blurbs can place each item in its trajectory (None while
    # the archive is too young to ground trend claims).
    from ai_news.trends import render_trend_context

    trend_context = await render_trend_context(session)
    # Cross-day editorial memory (both best-effort — never abort the run): a
    # distilled standing-preferences memo from recent maintainer replies (also
    # stored on the issue, so revise reuses the exact memo), and the previous
    # edition's draft→reply→published arc so the editor can follow developing
    # stories and learn from past feedback.
    from ai_news.editorial_memory import (
        build_previous_edition_context,
        build_reviewer_rejections_context,
        distill_recent_feedback,
    )

    # Both are best-effort and guarded identically — a failure in either must
    # never abort the daily run (distill_recent_feedback is also internally
    # best-effort; the call-site guard keeps the two memory derivations symmetric).
    try:
        editorial_memo = await distill_recent_feedback(session, provider)
    except Exception:
        logger.warning("editorial-notes distillation failed; continuing without a memo",
                       exc_info=True)
        editorial_memo = None
    try:
        yesterday_context = await build_previous_edition_context(session)
    except Exception:
        logger.warning("previous-edition context build failed; continuing without it",
                       exc_info=True)
        yesterday_context = None
    # Reviewer rejections beyond yesterday's edition — rides the same prompt
    # slot as the previous-edition block (both are trusted internal context;
    # each block carries its own header/instructions). Best-effort like its
    # siblings: a build failure never aborts the run.
    try:
        rejections_context = await build_reviewer_rejections_context(session)
    except Exception:
        logger.warning("reviewer-rejections context build failed; continuing without it",
                       exc_info=True)
        rejections_context = None
    if rejections_context:
        yesterday_context = (
            f"{yesterday_context}\n\n{rejections_context}"
            if yesterday_context else rejections_context
        )
    issue.editorial_memo = editorial_memo
    # The editor's client-side freedom: read our own archive (beyond the recent
    # dedup list) + the maintainer's verbatim replies, and delegate questions to
    # a spawned researcher. Attached on the live provider's synchronous
    # (web-check) path; the stub and the batch path ignore it.
    from ai_news.archive_tools import archive_toolkit
    from ai_news.pipeline.media import log_picture_views, picture_toolkit

    # And a look at the pools' X pictures itself, read or not.
    toolkit = archive_toolkit(session, include_feedback=True)
    toolkit.pictures = picture_toolkit([*candidate_items, *quick_items])
    result = await provider.assemble(
        candidates, recent, target, trend_context,
        quick_take_candidates=quick_take_candidates,
        recent_quick_take_urls=recent_quick_urls,
        recent_quick_take_authors=recent_quick_authors,
        editorial_memo=editorial_memo, yesterday_context=yesterday_context,
        toolkit=toolkit, near_cut_candidates=near_cut_candidates,
    )
    log_picture_views(toolkit.pictures, "Assembly")

    from ai_news.pipeline.itemops import get_or_create_item

    # Both pools: a flagged, below-threshold item the editor ran as a story
    # (the "routing hint, not a wall" rule) must resolve here, or the parser's
    # acceptance of its id is undone one step later (the #635 review).
    by_id = {str(it.id): it for it in (*candidate_items, *quick_items)}
    # A story may also be one of the titles just under the bar; every other
    # section, and the retirement below, read the two pools alone.
    story_by_id = {**{str(it.id): it for it in near_items}, **by_id}
    placed: set[str] = set()
    placed_urls: set[str] = set()
    # Snapshot of the assembled draft, captured here BEFORE the revise pass can
    # overwrite the issue in place — so a later edition can show what we drafted
    # vs. what we published (see Issue.draft_snapshot / editorial_memory).
    snapshot_items: list[dict] = []
    position = 0
    placed_titles: list[str] = []
    # A chosen story lost while fewer than two were placed — the subject names
    # exactly the top two, so only that kind of loss can leave it advertising a
    # story that isn't shipping. Seeded from the parser's own lead-slot drops.
    lead_dropped = result.lead_dropped
    for chosen in result.items:
        if chosen.item_id is not None:
            item = story_by_id.get(chosen.item_id)
            if item is None:
                logger.warning("Assembly: editor chose unknown item id %s — skipped",
                               chosen.item_id)
                note_anomaly("assembly", "editor-listed story dropped: id not in pool")
            elif (not chosen.blurb and chosen.item_id not in by_id
                  and chosen.item_id not in placed):
                # A pool row with no blurb falls back to its scorer reason, which
                # argued for it; a title from just under the cut has a reason
                # that argued against it, so it never stands in for a blurb. A
                # second listing of a placed story is left to the dedupe below,
                # which skips it without calling the story lost.
                logger.warning("Assembly: a story from just under the cut came with "
                               "no blurb (%s) — skipped", item.url)
                note_anomaly("assembly", "editor-listed story dropped: a title from just "
                                         "under the cut came with no blurb")
                item = None
            elif chosen.title and needs_headline(item):
                # A reply link whose page couldn't be read, left in the pool
                # for today, or a post (which has no headline, only its
                # opening words): the editor supplies its headline (the
                # revise rule); a publication's own headline is never
                # overwritten.
                kind = "URL-titled" if is_url_titled(item) else "post"
                item.title = chosen.title[:2000]
                logger.info("Assembly: editor supplied a headline for the %s item %s",
                            kind, item.id)
        else:
            # An editor-found story (the assembly web check) — persist it like a
            # reviewer-added revise item: real-URL invariant enforced inside,
            # scored so the trends contract stays populated.
            item = await get_or_create_item(
                session, url=chosen.url, title=chosen.title, summary=chosen.summary,
                source_name=chosen.source_name, provider=provider,
            )
            if item is not None and item.issue_id is not None:
                # Already in another issue — never steal it.
                logger.warning("Assembly: editor-found %s already belongs to an issue — skipped",
                               item.url)
                note_anomaly("assembly",
                             "editor-listed story dropped: already in another edition")
                item = None
            elif item is None:
                logger.warning("Assembly: editor-found story had no usable URL — skipped")
                note_anomaly("assembly", "editor-listed story dropped: no usable URL")
        if item is None:
            if len(placed_titles) < 2:
                lead_dropped = True
            continue
        # Dedupe: a model that lists the same item twice must not overwrite its
        # position (demoting the headline) or inflate item_count (mirrors the
        # revise path's keep-set guard).
        if str(item.id) in placed:
            continue
        placed_titles.append(item.title or "")
        item.issue_id = issue.id
        item.position = position
        item.blurb = chosen.blurb or item.relevance_reason
        # Spans travel with the text: they are meaningful only against the
        # editor's own blurb, so the relevance_reason fallback stores none.
        item.blurb_spans = (chosen.blurb_spans or None) if chosen.blurb else None
        item.recommended = chosen.recommended
        item.status = ItemStatus.INCLUDED
        placed.add(str(item.id))
        placed_urls.add(item.url)
        snapshot_items.append({
            "title": item.title,
            "url": item.url,
            "source_name": item.effective_source_name,
            "blurb": item.blurb,
            "recommended": item.recommended,
            "position": position,
        })
        position += 1

    # Retire candidates the editor de-duplicated against already-SENT coverage
    # (result.already_covered): left SCORED they would resurface in every
    # subsequent pool and the reviewer's REJECTED STORIES appendix until the
    # candidate window expires. A selected item wins a contradictory listing.
    # Maintainer picks retire too (2026-08-23 — they used to be exempt, which
    # parked every already-run tipped story atop the REJECTED appendix for the
    # whole window): the retirement is not silent — the preview's RETIRED
    # block shows them tagged YOUR TIP, a reply with the URL pulls one back,
    # and re-forwarding the tip re-activates it (tips' DROPPED→SCORED flip).
    # Retired items keep their >=threshold score, which is what distinguishes
    # them from scorer-DROPPED items (always sub-threshold) for the preview's
    # RETIRED section and enrich's karma-resurrect guard.
    spared: list[Item] = []
    if not retire_covered:
        if result.already_covered:
            logger.info(
                "Assembly: NOT retiring %d already-covered candidate(s) (test/dry run)",
                len(result.already_covered),
            )
    else:
        retired: list[Item] = []
        # The posts we already sent — as news (``recent``) or as cards
        # (``recent_quick_urls``) — keyed like the card dedup, so the SAME
        # tweet re-found as twitter.com / ``/i/web/status/`` / ``?s=20`` still
        # retires (that URL variance is how one post shipped as a card on
        # 2026-08-10 AND 2026-08-12).
        sent_post_keys = {
            quick_take_dedup_key(u)
            for u in [r.get("url") for r in recent] + list(recent_quick_urls)
            if u
        }
        for cid in result.already_covered:
            item = by_id.get(cid)
            if item is None or str(item.id) in placed:
                continue
            if (_is_quick_take_shaped(item)
                    and quick_take_dedup_key(item.url or "") not in sent_post_keys):
                # A Quick-Take-shaped post is a VOICE on a story, never the
                # story itself. Retiring one because its topic already ran
                # (2026-09-02..07: whole reaction threads on Hacker-Opus, the
                # wiki incident, Astra went DROPPED the morning after each
                # announcement) also pulled every above-threshold flagged row
                # out of the SCORED-only Quick Takes pool, silently emptying
                # the next day's cards. Leave the row in the pool; only a
                # post we actually sent (keys above) retires.
                spared.append(item)
                continue
            item.status = ItemStatus.DROPPED
            retired.append(item)
        if spared:
            logger.info(
                "Assembly: kept %d quotable post(s) the editor listed as "
                "already covered (takes on a covered story stay in the pool): %s",
                len(spared), "; ".join(repr(it.title[:80]) for it in spared),
            )
        if retired:
            # A retirement sweeping most of the pool is more likely a model
            # misfire than a mass-dup morning — retire anyway (the preview's
            # RETIRED section shows the reviewer exactly what went), but log
            # loudly enough for /check-logs to notice.
            log = (logger.warning
                   if len(retired) >= 3 and len(retired) * 2 >= len(candidate_items)
                   else logger.info)
            log(
                "Assembly: retired %d/%d already-covered candidate(s): %s",
                len(retired), len(candidate_items),
                "; ".join(repr(it.title[:80]) for it in retired),
            )

    # The subject is grounded in the model's OWN item list; if a story in one
    # of its first two slots didn't make it onto the issue (parser drop,
    # unknown id, stolen URL), the line may advertise a story readers can't
    # find (2026-08-28: "DeepMind pilots double-blind evals, …" over an
    # edition with no DeepMind item). Regenerate from what was actually placed
    # — plainer, never wrong — and say so in the preview's OPERATIONAL NOTES.
    # A tail drop (or a duplicate listing, or over-MAX truncation) leaves the
    # top two — and so the editor's subject — intact.
    if position and lead_dropped:
        issue.subject = grounded_subject(placed_titles)
        logger.warning(
            "Assembly: a lead-slot story the editor chose was not placed — subject "
            "regenerated from the placed items: %r", issue.subject,
        )
        note_anomaly("assembly",
                     "a lead-slot story the editor chose was not placed; "
                     "subject regenerated from the placed items")
    else:
        issue.subject = _ensure_digest_prefix(result.subject)
    # "Claude's Vibes" is written later, over the finished edition, by its own
    # stage (pipeline/vibes.py, after the check-ins) — cleared here so a
    # re-assembled edition can never carry a column about a different one.
    issue.vibes = None
    issue.vibes_spans = None
    issue.item_count = position
    issue.status = IssueStatus.ASSEMBLED
    # "Quick Takes" — attach the editor's chosen shortform picks. Advisory
    # flags (2026-08-05): a pick may also name a NEWS candidate (the editor
    # judged it a card, not a story), so the lookup covers both pools. The
    # dedup seed keeps one item from running twice: every URL placed in the
    # news list this run (news wins — a story must not also appear as its own
    # quote card).
    quick_by_id = {str(it.id): it for it in [*quick_items, *candidate_items]}
    used_quick = set(recent_quick_urls) | placed_urls
    # A news-pool pick never went through the flagged-pool repair above — run
    # it for just those picks so an X/HN news item quotes its real text and a
    # model-prose (scout/tip) row is refused, exactly like a flagged pick.
    # A pick the dedup below will drop anyway (already placed in the news
    # list, or a recent repeat) is filtered out first — no wasted
    # third-party page fetch on the critical path for a card that can't ship.
    quick_only_ids = {str(it.id) for it in quick_items}
    used_quick_keys = {quick_take_dedup_key(u) for u in used_quick}
    extra_pick_items = [
        quick_by_id[p.item_id] for p in (result.quick_takes or [])
        if p is not None and p.item_id and p.item_id in quick_by_id
        and p.item_id not in quick_only_ids
        and quick_take_dedup_key(quick_by_id[p.item_id].url) not in used_quick_keys
    ]
    if extra_pick_items:
        unquotable = unquotable | await ensure_verbatim_quotes(
            session, extra_pick_items)
    _attach_quick_takes(
        issue, result.quick_takes, quick_by_id, used_quick, unquotable=unquotable,
        seen_pictures=(toolkit.pictures.views.seen_posts()
                       if toolkit.pictures is not None else frozenset()))
    # "In Case You Missed It" — the editor's (rare) older-piece entries. The
    # whole-history covered map is only computed on a day there is something
    # to check; one appearance per piece across today's stories and cards.
    if result.icymi:
        used_icymi = placed_urls | {
            (qt.get("url") or "") for qt in (issue.quick_takes or [])
            if isinstance(qt, dict)
        }
        _attach_icymi(issue, result.icymi, quick_by_id, await covered_urls(session),
                      used_icymi)
    # "Notable AI Releases" — the editor's one-line register. Allowed to
    # share the day with its own story/card; refused only when a past
    # edition already listed the release (whole history, computed on demand).
    if result.releases:
        _attach_releases(
            issue, result.releases, quick_by_id, await listed_release_keys(session),
            targets=(await release_update_targets(session)
                     if any(p.update for p in result.releases) else None),
        )
    else:
        logger.info("Notable AI Releases for %s: 0 lines", issue.run_date)
    # Snapshot the assembled draft BEFORE the revise pass can overwrite the issue
    # in place — so a later edition can show what we drafted vs. what we published.
    # The cards ride along (2026-09-11): a card the reviewer cuts leaves no
    # other trace — the pick's item stays SCORED in the pool — so the Kerbal
    # card cut on 09-04 was drafted again on 09-06, and an author whose card
    # was drafted-and-cut never reached the rotate-the-voices list (Litt ×6).
    # `build_reviewer_rejections_context` and `_recent_quick_take_authors`
    # read these; display fields only, like the card snapshot itself.
    issue.draft_snapshot = {
        "subject": issue.subject,
        "items": snapshot_items,
        "quick_takes": [
            {"title": qt.get("title") or "", "url": qt.get("url") or "",
             "author": qt.get("author") or None}
            for qt in (issue.quick_takes or []) if isinstance(qt, dict)
        ],
        # The take-shaped posts the editor listed as already covered and the
        # code kept (the spare above). They stay in every pool for the rest
        # of the window looking exactly like repeats, so the preview's two
        # appendices tag them from this list (`review._covered_take_keys`) —
        # the reviewer sees the editor's call instead of an unexplained
        # leftover. URLs only; display-side, like the rest of the snapshot.
        "covered_takes": [it.url for it in spared if it.url],
        # The editor's few-word reason for each top-scored candidate it left
        # out (item id → reason), rendered under that entry in the preview's
        # REJECTED STORIES (`review._render_rejected_section`). A placed item
        # wins a contradictory listing, as with already_covered.
        "passed_over": {
            cid: why for cid, why in (result.passed_over or {}).items()
            if cid not in placed
        },
    }
    await session.flush()
    logger.info("Assembly: issue %s with %d items", run_date, position)
    return issue
