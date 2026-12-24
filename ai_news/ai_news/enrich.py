"""Best-effort engagement enrichment for freshly ingested items.

Some reception signals live on the item's own platform rather than in the
feed that surfaced it: LessWrong / Alignment Forum karma (their GraphQL API —
a permalink carrying a ``commentId`` reads the *comment's* karma, i.e. a
Quick Take's own score, never its shortform container post's) and arXiv
citation counts (Semantic Scholar). This module fills those into
``Item.engagement`` right after ingest, host-matched per item — an item on any
other host costs nothing.

Everything here is strictly best-effort: short timeouts, a failure logs and
moves on, and ``enrich_items`` never raises — missing engagement only means
the scoring/assembly prompts show no signals line for that item. The one
exception to quiet: when EVERY call of a signal fetch fails (a citation batch,
or all of a run's LW/AF karma reads) the module files a WARNING + an anomaly
note, so an outage is reviewer-visible the same morning. One retry in
exactly one place: the citation batch call retries a 429 once (a per-item
failure used to cost one paper; the batch call's failure costs the whole
run's citation signal, so it earns the hedge the per-item calls never did). Values are int-coerced before storage (engagement renders UNFENCED
in prompts, so nothing string-typed from these APIs may pass through).

Fresh-paper note: a day-old arXiv paper has no citations yet — the signal
matters for older papers resurfacing (is this a classic or noise?). So a paper
whose id says it was submitted this month or last is not asked about at all
(``_too_new_for_citations``), and a count of 0 is never stored: over 14 days
of production (to 2026-11-10) the daily ~60-paper call failed on 9 mornings
(429 / 400, each an OPERATIONAL NOTES line) and returned nothing but zeros on
the days it worked, which rode into both prompts as ``signals: citations 0``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from datetime import date, datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import httpx
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.models import Item, ItemStatus
from ai_news.sources.base import to_utc
from ai_news.sources.lesswrong_shortform import take_text
from ai_news.storable import storable_json

logger = logging.getLogger(__name__)

_TIMEOUT_S = 8.0
_MAX_CONCURRENCY = 4
# Plain identifying UA — the LW GraphQL and Semantic Scholar APIs are
# bot-friendly (no Cloudflare 403s like the feed hosts rss.py works around).
_USER_AGENT = "ai_news/0.1 (+https://news.integuide.com)"

# lesswrong.com and alignmentforum.org run the same ForumMagnum codebase; each
# host answers for its own posts (karma differs across the mirrored views, and
# the item's URL names the view the reader lands on).
_LW_HOSTS = {"lesswrong.com", "www.lesswrong.com"}
_AF_HOSTS = {"alignmentforum.org", "www.alignmentforum.org"}
_LW_POST_RE = re.compile(r"/posts/([A-Za-z0-9]+)(?:/|$)")

_ARXIV_HOSTS = {"arxiv.org", "www.arxiv.org"}
# /abs/2607.02770v2, /pdf/2607.02770v2.pdf, /html/2607.02770v1, /abs/cs/0112017
# — capture the id and drop the version suffix (Semantic Scholar's
# ``arXiv:<id>`` lookup and its ``externalIds.ArXiv`` echo are both
# version-less) and any ``.pdf`` tail. /pdf/ and /html/ links count since
# 2026-09-02: HN and tips routinely carry the PDF link. The trailing
# ``(?!\d)`` keeps a 6-digit tail from yielding a truncated bogus id.
_ARXIV_ID_RE = re.compile(
    r"/(?:abs|pdf|html)/([a-z-]+/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?(?!\d)", re.I
)


# A new-style id opens with its submission month: 2611.01234 = November 2026.
_ARXIV_YYMM_RE = re.compile(r"(\d{2})(\d{2})\.\d{4,5}\Z")

_LW_ID_RE = re.compile(r"[A-Za-z0-9]+\Z")


def _lw_endpoint(parsed) -> str | None:
    host = (parsed.hostname or "").lower()
    if host in _LW_HOSTS:
        return "https://www.lesswrong.com/graphql"
    if host in _AF_HOSTS:
        return "https://www.alignmentforum.org/graphql"
    return None


def _lw_post_id(url: str) -> tuple[str, str] | None:
    """(graphql_endpoint, post_id) for a LessWrong/AF *post* URL, else None.

    A permalink carrying a ``commentId`` is NOT a post reference: karma-wise
    it names the comment (a Quick Take — the lesswrong_shortform adapter's
    items), and answering with the shortform *container* post's karma here
    would silently overwrite the take's own score. ``_lw_comment_id`` claims
    those URLs; every caller checks it first via ``_lw_karma_ref``.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    endpoint = _lw_endpoint(parsed)
    if endpoint is None or _lw_comment_id(url) is not None:
        return None
    m = _LW_POST_RE.search(parsed.path or "")
    return (endpoint, m.group(1)) if m else None


def _lw_comment_id(url: str) -> tuple[str, str] | None:
    """(graphql_endpoint, comment_id) for a LW/AF comment permalink, else None."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    endpoint = _lw_endpoint(parsed)
    if endpoint is None:
        return None
    cid = (parse_qs(parsed.query or "").get("commentId") or [""])[0]
    return (endpoint, cid) if _LW_ID_RE.fullmatch(cid) else None


def _lw_karma_ref(url: str) -> tuple[str, str, str] | None:
    """(kind, endpoint, id) for any LW/AF karma-bearing URL — "comment" for a
    Quick Take permalink, "post" otherwise."""
    comment = _lw_comment_id(url)
    if comment is not None:
        return ("comment", *comment)
    post = _lw_post_id(url)
    if post is not None:
        return ("post", *post)
    return None


def lw_ref(url: str) -> tuple[str, str, str] | None:
    """Public: ``(kind, graphql_endpoint, id)`` for a LessWrong/AF post or
    comment permalink, ``kind`` being "post" or "comment"; None otherwise.
    The id is regex-restricted to ``[A-Za-z0-9]``, safe inside a query."""
    return _lw_karma_ref(url)


def is_lw_comment_url(url: str) -> bool:
    """Public predicate: a LessWrong/AF *comment* permalink — i.e. a Quick
    Take (or another comment; either way, shortform-shaped content whose own
    text lives behind the GraphQL comment query, not on the page's og tags)."""
    return _lw_comment_id(url) is not None


async def fetch_lw_comment_texts(urls: list[str]) -> dict[str, dict]:
    """Best-effort: each LW/AF comment permalink's own body text + author.

    ``{url: {"text": take_text(plaintext), "author": displayName}}`` — the
    text laid out and clamped as the shortform adapter stores it; entries are simply
    absent on any failure (no comment, API down, non-comment URL). The Quick-
    Take verbatim repair uses this the way the X repair uses ``fetch_statuses``:
    a tipped/scout-found take's stored summary is model prose *about* the take,
    and a card must quote the author's actual words. Never raises.
    """
    targets = [(u, ref) for u in urls if (ref := _lw_comment_id(u)) is not None]
    if not targets:
        return {}
    out: dict[str, dict] = {}
    sem = asyncio.Semaphore(_MAX_CONCURRENCY)
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT_S, follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        ) as client:

            async def _one(url: str, endpoint: str, cid: str) -> None:
                # cid is regex-restricted to [A-Za-z0-9] — no escaping needed.
                query = (
                    '{ comment(input: {selector: {_id: "%s"}}) { result '
                    "{ user { displayName } contents { plaintextMainText } } } }"
                    % cid
                )
                async with sem:
                    try:
                        resp = await client.post(endpoint, json={"query": query})
                        resp.raise_for_status()
                        result = (((storable_json(resp.json() or {}).get("data") or {})
                                   .get("comment") or {}).get("result") or {})
                    except Exception as exc:
                        logger.info("LW comment-text fetch failed for %s: %s", url, exc)
                        return
                text = take_text((result.get("contents") or {}).get("plaintextMainText"))
                if text:
                    author = ((result.get("user") or {}).get("displayName") or "").strip()
                    out[url] = {"text": text, "author": author}

            await asyncio.gather(*[_one(u, ep, cid) for u, (ep, cid) in targets])
    except Exception as exc:  # client construction / gather-level failure
        logger.warning("LW comment-text fetch skipped: %s", exc)
    return out


def _arxiv_id(url: str) -> str | None:
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    if (parsed.hostname or "").lower() not in _ARXIV_HOSTS:
        return None
    m = _ARXIV_ID_RE.search(parsed.path or "")
    return m.group(1) if m else None


def _too_new_for_citations(arxiv_id: str, today: date) -> bool:
    """True for a paper submitted in ``today``'s month or the one before: it
    cannot have citations yet, so asking Semantic Scholar buys a rate-limit
    failure or a zero. Legacy ids (``cs/0112017``) are 2007 or older."""
    m = _ARXIV_YYMM_RE.match(arxiv_id)
    if not m:
        return False
    prev = today.replace(day=1) - timedelta(days=1)
    return (int(m.group(1)), int(m.group(2))) in {
        (today.year % 100, today.month), (prev.year % 100, prev.month),
    }


def _citation_id(url: str, today: date) -> str | None:
    """The arXiv id to ask Semantic Scholar about for ``url``, or None when it
    is not an arXiv paper or is too new to have citations — the ONE predicate
    behind who is in the batch and who makes the run touch the network."""
    aid = _arxiv_id(url)
    if aid is None or _too_new_for_citations(aid, today):
        return None
    return aid


def _utc_today() -> date:
    return datetime.now(timezone.utc).date()


async def _fetch_lw_karma(
    client: httpx.AsyncClient, kind: str, endpoint: str, entity_id: str
) -> int | None:
    # posts and comments share the ForumMagnum single-entity query shape;
    # entity_id is regex-restricted to [A-Za-z0-9] — no escaping needed.
    field = "comment" if kind == "comment" else "post"
    query = (
        '{ %s(input: {selector: {_id: "%s"}}) { result { baseScore } } }'
        % (field, entity_id)
    )
    resp = await client.post(endpoint, json={"query": query})
    resp.raise_for_status()
    result = (((resp.json() or {}).get("data") or {}).get(field) or {}).get("result") or {}
    score = result.get("baseScore")
    # isfinite: json parsing can yield NaN/inf floats, and int(nan) raises.
    return int(score) if isinstance(score, (int, float)) and math.isfinite(score) else None


_S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
# Ids per batch request. S2's documented cap is 500, but the request shares the
# module's 8s timeout — comfortable at 100, optimistic at 500, and a timeout
# loses the whole chunk. A daily run's arXiv pool is ~50, so this still means
# one request per enrich pass.
_S2_BATCH_MAX = 100
_S2_RETRY_DELAY_S = 3.0


async def _fetch_citations_batch(
    client: httpx.AsyncClient, arxiv_ids: list[str]
) -> dict[str, int]:
    """``{arxiv_id: citationCount}`` via S2's batch endpoint — one request for
    the whole run's papers. Unknown papers come back null (verified live
    2026-08-29, legacy ``cs/0112017``-style ids included — they resolve
    normally, never 400 the chunk) and are simply absent from the result.

    A misattributed count is worse than a missing one (it rides unfenced into
    the scoring/assembly prompts as ``signals: citations N``), so the response
    is never trusted positionally alone: each row's ``externalIds.ArXiv`` must
    name the id its position claims, and a short/long row list drops the chunk.
    """
    # History: fired per paper until 2026-08-29, ~50 concurrent unauthenticated
    # GETs tripped Semantic Scholar's shared rate pool and every single one
    # 429'd, five days running — the citation signal was silently dead in
    # production. Hence the batch shape, the single 429 retry, and the optional
    # API key (config.SEMANTIC_SCHOLAR_API_KEY) that leaves the shared pool.
    headers = (
        {"x-api-key": config.SEMANTIC_SCHOLAR_API_KEY}
        if config.SEMANTIC_SCHOLAR_API_KEY else {}
    )
    out: dict[str, int] = {}
    for start in range(0, len(arxiv_ids), _S2_BATCH_MAX):
        chunk = arxiv_ids[start:start + _S2_BATCH_MAX]
        payload = {"ids": [f"arXiv:{aid}" for aid in chunk]}
        resp = await client.post(
            _S2_BATCH_URL, params={"fields": "citationCount,externalIds"},
            json=payload, headers=headers,
        )
        if resp.status_code == 429:
            await asyncio.sleep(_S2_RETRY_DELAY_S)
            resp = await client.post(
                _S2_BATCH_URL, params={"fields": "citationCount,externalIds"},
                json=payload, headers=headers,
            )
        resp.raise_for_status()
        rows = resp.json() or []
        if len(rows) != len(chunk):
            logger.warning(
                "S2 batch answered %d row(s) for %d id(s); dropping the chunk "
                "(positional attribution would be unsafe)", len(rows), len(chunk),
            )
            continue
        for aid, row in zip(chunk, rows):
            if not isinstance(row, dict):
                continue  # null: paper unknown to S2
            returned = str((row.get("externalIds") or {}).get("ArXiv") or "")
            if returned.lower() != aid.lower():
                # No ArXiv id at all is just as unverified as the wrong one:
                # positional attribution is exactly what this guard forbids.
                logger.warning(
                    "S2 batch row misaligned (asked arXiv:%s, row answers "
                    "arXiv:%s); dropping the row", aid, returned or "<none>",
                )
                continue
            count = row.get("citationCount")
            if isinstance(count, (int, float)) and math.isfinite(count):
                out[aid] = int(count)
    return out


def _note_all_failed(what: str, failed: int, attempted: int) -> None:
    """One WARNING + anomaly note when EVERY call of a best-effort signal fetch
    failed. The per-item lines stay INFO on purpose (best-effort, and noisy on
    a bad day) — which is exactly how the S2 citation signal stayed silently
    dead for five days: an outage must produce one loud, reviewer-visible line,
    not N quiet ones. Composed text only (a count), never response bytes."""
    if attempted and failed >= attempted:
        logger.warning("%s fetch failed for all %d item(s)", what, attempted)
        from ai_news.anomalies import note_anomaly

        note_anomaly("enrich", f"{what} fetch failed for all {attempted} item(s)")


def _karma_call_ref(item: Item) -> tuple | None:
    """The LW/AF karma call ``_enrich_one`` will make for ``item`` (its ref), or
    None when it won't — the ONE predicate behind both the call and the
    all-failed tripwire's denominator, so the two can't drift apart.

    Skips the call when the adapter already captured karma minutes ago (the
    shortform adapter stores baseScore at fetch) — this runs right after
    ingest, so a re-read would double the LW API load for a number that
    hasn't moved; the daily refresh_recent_karma keeps it current."""
    lw = _lw_karma_ref(item.url)
    if lw is not None and "lw_karma" not in (item.engagement or {}):
        return lw
    return None


async def _enrich_one(
    client: httpx.AsyncClient, item: Item, citations: dict[str, int]
) -> bool:
    """Fill platform signals for one item. Returns whether anything was added."""
    updates: dict = {}
    lw = _karma_call_ref(item)
    if lw is not None:
        karma = await _fetch_lw_karma(client, *lw)
        if karma is not None:
            updates["lw_karma"] = karma
    arxiv = _arxiv_id(item.url)
    # A zero is never stored: it would render as "signals: citations 0", which
    # says nothing an absent line doesn't (see the module's fresh-paper note).
    if arxiv is not None and citations.get(arxiv, 0) > 0:
        updates["citations"] = citations[arxiv]
    if not updates:
        return False
    # Reassign, don't mutate: a JSON column mutation isn't change-tracked.
    item.engagement = {**(item.engagement or {}), **updates}
    return True


async def enrich_items(items: list[Item]) -> int:
    """Best-effort platform-signal enrichment; returns how many items gained any.

    Never raises. Skipped entirely (0) when disabled or when no item's host
    matches an enricher — the common case costs no network at all.
    """
    if not config.ENGAGEMENT_ENRICH_ENABLED:
        return 0
    today = _utc_today()
    todo = [
        it for it in items
        if _lw_karma_ref(it.url) or _citation_id(it.url, today)
    ]
    if not todo:
        return 0
    # De-duped, order-preserving: one batch request answers every paper old
    # enough to have citations (on a usual day, none: the arXiv feed is
    # same-day, so the call happens only for an older tipped or linked paper).
    arxiv_ids = list(
        {aid: None for it in todo if (aid := _citation_id(it.url, today))}
    )
    sem = asyncio.Semaphore(_MAX_CONCURRENCY)
    enriched = 0
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT_S, follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        ) as client:
            citations: dict[str, int] = {}
            if arxiv_ids:
                try:
                    citations = await _fetch_citations_batch(client, arxiv_ids)
                except Exception as exc:
                    # One failure now costs every paper's citation signal for
                    # the run — and produces ONE log line where the per-paper
                    # shape produced ~50, so it must be loud: WARNING + an
                    # anomaly note (composed text only — a count and a code,
                    # never response bytes) or the next outage is ~20x fainter
                    # than the five-silent-day one this module just had.
                    logger.warning(
                        "Citation batch fetch failed for %d paper(s): %s",
                        len(arxiv_ids), exc,
                    )
                    if isinstance(exc, httpx.HTTPStatusError):
                        desc = f"HTTP {exc.response.status_code}"
                    else:
                        desc = type(exc).__name__
                    from ai_news.anomalies import note_anomaly

                    note_anomaly(
                        "enrich",
                        f"S2 citation batch failed ({desc}): no citation "
                        f"signal for {len(arxiv_ids)} paper(s)",
                    )

            # _enrich_one can only raise from the LW/AF karma call (the
            # citation lookup is a dict read), so its failures are countable
            # against the items that actually make that call.
            karma_calls = sum(1 for it in todo if _karma_call_ref(it) is not None)
            failures = 0

            async def _guarded(it: Item) -> bool:
                nonlocal failures
                async with sem:
                    try:
                        return await _enrich_one(client, it, citations)
                    except Exception as exc:
                        failures += 1
                        logger.info("Engagement enrich failed for %s: %s", it.url, exc)
                        return False

            results = await asyncio.gather(*[_guarded(it) for it in todo])
            enriched = sum(1 for r in results if r)
            _note_all_failed("LW/AF karma", failures, karma_calls)
    except Exception as exc:  # client construction / gather-level failure
        logger.warning("Engagement enrichment skipped: %s", exc)
    if enriched:
        logger.info("Engagement enrichment: %d/%d item(s) gained signals",
                    enriched, len(todo))
    return enriched


async def refresh_recent_karma(session: AsyncSession) -> int:
    """Daily LW/AF karma re-read for items still in play.

    Karma is first captured minutes-to-hours after a post appears, but a
    post's reception mostly arrives over the following days — so the number
    the scorer and the assembly editor saw goes stale exactly when it starts
    meaning something. This re-reads karma for every LessWrong / Alignment
    Forum item still in play — NEW / SCORED / DROPPED within
    ``CANDIDATE_WINDOW_DAYS``, and out to ``LW_KARMA_RECONSIDER_DAYS`` the two
    kinds that can still come back — preserving the first-seen value as
    ``lw_karma_first`` so the prompts can show the rise.

    Reconsideration: a post we passed on — scorer-DROPPED, or SCORED and
    aged out of the window without running (the editor's pass: Swarm
    Scaling scored 45 against the threshold of 40 on 09-21, sat in two
    days' pools, and later reached 285 karma) — whose refreshed karma clears
    ``LW_KARMA_RECONSIDER_MIN`` *and* has at least doubled since we last
    judged it goes back to ``NEW``: the same run's scoring pass re-judges it
    with the fresh signals line (the community's verdict is new evidence, but
    the editorial call stays with the scorer), and its ``fetched_at`` is
    re-stamped, so a post that climbs on day three or four re-enters every
    pool for one full candidate window (2026-10-03; the tips precedent: "seen
    today" is the honest read). The doubling bar keeps a post we already
    passed on *at* high karma from being re-asked daily; each further re-ask
    needs another doubling, so the loop stays a handful of re-scores.

    Best-effort like everything in this module: never raises, returns how
    many items had their karma updated.
    """
    if not config.ENGAGEMENT_ENRICH_ENABLED:
        return 0
    now = datetime.now(timezone.utc)
    window_start = now - timedelta(days=config.CANDIDATE_WINDOW_DAYS)
    horizon_start = now - timedelta(days=config.LW_KARMA_RECONSIDER_DAYS)
    rows = (
        await session.execute(
            select(Item).where(
                Item.status.in_((ItemStatus.NEW, ItemStatus.SCORED, ItemStatus.DROPPED)),
                Item.fetched_at >= horizon_start,
                # A cheap host prefilter (``_lw_karma_ref`` below is the real
                # test): the horizon reaches ~5 days of every source's rows.
                or_(Item.url.contains("lesswrong.com/"),
                    Item.url.contains("alignmentforum.org/")),
                # Past the candidate window only a post we passed on can come
                # back: scorer-rejected, or a candidate the editor never ran.
                # An assembly-retired one (DROPPED at/above threshold) or a
                # stuck NEW one would be an API call for nothing.
                or_(
                    Item.fetched_at >= window_start,
                    and_(
                        Item.status == ItemStatus.SCORED,
                        Item.maintainer_pick.is_not(True),
                    ),
                    and_(
                        Item.status == ItemStatus.DROPPED,
                        func.coalesce(Item.relevance_score, 0)
                        < config.RELEVANCE_THRESHOLD,
                    ),
                ),
            )
        )
    ).scalars().all()
    todo = [it for it in rows if _lw_karma_ref(it.url)]
    if not todo:
        return 0
    sem = asyncio.Semaphore(_MAX_CONCURRENCY)
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT_S, follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        ) as client:

            failures = 0

            async def _guarded(it: Item) -> int | None:
                nonlocal failures
                async with sem:
                    try:
                        return await _fetch_lw_karma(client, *_lw_karma_ref(it.url))
                    except Exception as exc:
                        failures += 1
                        logger.info("Karma refresh failed for %s: %s", it.url, exc)
                        return None

            karmas = await asyncio.gather(*[_guarded(it) for it in todo])
            _note_all_failed("LW/AF karma refresh", failures, len(todo))
    except Exception as exc:  # client construction / gather-level failure
        logger.warning("Karma refresh skipped: %s", exc)
        return 0

    refreshed = resurrected = 0
    for it, karma in zip(todo, karmas):
        if karma is None:
            continue
        eng = dict(it.engagement or {})
        old = eng.get("lw_karma")
        # The doubling baseline is the karma we last JUDGED the post at
        # (``lw_karma_judged``): the scorer's day-0 value, a re-score's, or —
        # for a live candidate — the editor's, stamped below on each day it
        # sits in the pool. A scorer-DROPPED post's baseline never ratchets
        # with refreshes (nobody re-judged it, and a ratchet would let a
        # gradual climber slip under the doubling bar forever); a candidate's
        # stops when it leaves the window. ``lw_karma_reconsidered`` is the
        # pre-2026-10-03 name of a re-score's stamp, still on older rows.
        baseline = eng.get(
            "lw_karma_judged",
            eng.get("lw_karma_reconsidered", eng.get("lw_karma_first", old)),
        )
        if isinstance(old, int) and "lw_karma_first" not in eng:
            eng["lw_karma_first"] = old
        eng["lw_karma"] = karma
        refreshed += 1
        in_window = to_utc(it.fetched_at) >= window_start
        if in_window and it.status in (ItemStatus.NEW, ItemStatus.SCORED):
            # Judged today at this karma: by the scorer (NEW, scored later
            # this run) or by the editor (a SCORED candidate in today's pool).
            eng["lw_karma_judged"] = karma
        # Quick Takes (comment permalinks) run on a smaller karma scale than
        # posts, so they resurrect at their own, lower floor.
        reconsider_min = (
            config.LW_SHORTFORM_RECONSIDER_MIN
            if _lw_comment_id(it.url) is not None
            else config.LW_KARMA_RECONSIDER_MIN
        )
        passed_on = (
            # Scorer-rejected (always sub-threshold). An assembly-retired
            # item — DROPPED at/above threshold because a SENT edition already
            # ran its story — is a different kind of DROPPED: rising karma is
            # the community contradicting the scorer's quality call, but it
            # can't un-publish a story we already covered.
            (it.status == ItemStatus.DROPPED
             and (it.relevance_score or 0) < config.RELEVANCE_THRESHOLD)
            # ...or a candidate that aged out unrun (a run or carded row is
            # INCLUDED; inside the window it is still in the pools anyway) —
            # never a maintainer pick: its score is the tips floor, and a
            # re-score would replace it with the plain verdict and could DROP
            # the maintainer's own pick (#744 review). It had its window.
            or (it.status == ItemStatus.SCORED and not in_window
                and not it.maintainer_pick)
        )
        if (
            passed_on
            and reconsider_min
            and karma >= reconsider_min
            and (not isinstance(baseline, int) or karma >= 2 * max(baseline, 1))
        ):
            it.status = ItemStatus.NEW
            # A fresh candidate window: without it a day-4 resurrection is
            # past scoring's stale-NEW sweep (re-dropped as "aged out
            # unscored", its real score clobbered) and every pool's window.
            it.fetched_at = now
            eng["lw_karma_judged"] = karma  # what the re-score is about to see
            resurrected += 1
            logger.info(
                "Karma reconsideration: %r back to NEW for re-scoring (karma %s -> %d)",
                (it.title or "")[:80], baseline, karma,
            )
        # Reassign, don't mutate: a JSON column mutation isn't change-tracked.
        it.engagement = eng
    if refreshed:
        logger.info(
            "Karma refresh: %d/%d LW/AF item(s) updated, %d resurrected for re-scoring",
            refreshed, len(todo), resurrected,
        )
    return refreshed
