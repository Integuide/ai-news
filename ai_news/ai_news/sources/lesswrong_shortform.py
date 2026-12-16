"""LessWrong "Quick Takes" (shortform) adapter.

The RSS adapter covers LessWrong *posts*; Quick Takes are shortform
**comments** (top-level comments on each user's shortform container post) and
never appear in the feed — so notable takes from researchers only reached the
digest when a scout or tip happened to surface one. This adapter reads the
ForumMagnum GraphQL API's ``recentShortform`` comment view (postedAt-desc,
no key — the same bot-friendly endpoint ``enrich.py`` uses for karma) and
emits each fresh top-level take as an ordinary item for the generic scorer,
which routes the substantive ones to the Quick Takes pool via its
``quick_take`` flag.

Recency runs on the HN accrual-grace pattern: the query window always reaches
at least ``_ACCRUAL_GRACE`` (48h) back even when the cursor is newer, because
karma accrues after posting while the cursor advances on ``postedAt`` — a
take that clears the floor late is re-offered to ingest, whose URL-dedup
drops the re-reads. Already-ingested takes that rise later are handled by
``enrich.refresh_recent_karma``'s comment-karma refresh + reconsideration
(``LW_SHORTFORM_RECONSIDER_MIN``) rather than by re-ingest.

The comment's own ``plaintextMainText`` becomes the item summary — the
author's verbatim words, laid out as written (``take_text``), captured by the
adapter, so ``itemops.is_verbatim_quotable`` admits a take as a Quick Take
card without any repair fetch. Degrades to ``[]`` on any fetch/parse failure,
like every adapter.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import httpx

from ai_news import config
from ai_news.sources.base import (
    RawItem,
    SourceAdapter,
    _note_fetch_failure,
    exc_text,
    filter_since,
    retry_transient,
    source_adapter,
    to_utc,
)

if TYPE_CHECKING:
    from ai_news.models import Source

logger = logging.getLogger(__name__)

_GRAPHQL_URL = "https://www.lesswrong.com/graphql"
# Plain identifying UA — the LW GraphQL API is bot-friendly (mirrors enrich.py;
# no Cloudflare 403s like the feed hosts rss.py works around).
_USER_AGENT = "ai_news/0.1 (+https://news.integuide.com)"
_FETCH_TIMEOUT = 20.0
_RETRY_WAIT = 2.0
# recentShortform rows per request. The view interleaves replies with the
# top-level takes we want (~3/4 of rows are replies), so this needs to cover
# ~4x the expected top-level volume: 600 reached ~3 days back when measured
# (2026-08-23), comfortably past the 48h grace window.
_FETCH_LIMIT = 600
# A storage guard, not a display cap: every reader clips the summary itself
# (the scorer at SCORING_OPENROUTER_SUMMARY_CHARS, a Quick-Take card at
# QUICK_TAKE_QUOTE_MAX_CHARS), as for an X post. At 1200 a 1727-char take
# shipped as a card cut at "3. If…" (2026-10-29) under the card's 2000 cap.
_MAX_SUMMARY = 10_000
_MAX_TITLE = 100
# Karma accrues after posting while the ingest cursor advances on postedAt —
# identical shape to HN's points accrual, same fix: every run re-reads at
# least this far back so the karma floor re-evaluates recent takes; ingest's
# URL-dedup makes the overlap idempotent.
_ACCRUAL_GRACE = timedelta(hours=48)

_QUERY = (
    '{ comments(input: {terms: {view: "recentShortform", limit: %d}}) '
    "{ results { _id pageUrl postedAt baseScore parentCommentId shortform "
    "user { displayName } contents { plaintextMainText } } } }"
) % _FETCH_LIMIT


def _window_start(since: datetime | None) -> datetime | None:
    """The effective recency window: the cursor, widened by the accrual grace."""
    since = to_utc(since)
    if since is None:
        return None
    return min(since, datetime.now(timezone.utc) - _ACCRUAL_GRACE)


def _parse_dt(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return to_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
    except ValueError:
        return None


def _excerpt(text: str, limit: int = _MAX_TITLE) -> str:
    """A headline-length excerpt of the take (takes have no title of their own)."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def take_text(plaintext: str | None) -> str:
    """A take's stored summary: ``plaintextMainText`` as the author laid it
    out — paragraphs, numbered lists, the indent of a sub-item — clamped at
    ``_MAX_SUMMARY`` on a word boundary. The adapter and the tip/scout repair
    (``itemops.ensure_verbatim_quotes``) both store this.

    Until 2026-10-29 both flattened the take onto one line, so a nested list
    reached its card as "…problem: 1. In some experiments … E.g. 1. You might
    … 2. Whenever … 2. Claude is on board …". The card keeps the breaks and
    the relative indent (``assemble._clean_lines``); leading spaces are kept
    here because they are part of that indent.
    """
    text = (plaintext or "").rstrip()
    if len(text) > _MAX_SUMMARY:
        text = text[:_MAX_SUMMARY].rsplit(None, 1)[0].rstrip() + "…"
    return text


def parse_shortform(payload: dict, source_key: str | None = None) -> list[RawItem]:
    """GraphQL response → RawItems for every top-level take (pure — no network).

    Two filters, both load-bearing (verified live 2026-08-23): replies (rows
    with a ``parentCommentId``) are discussion *of* a take, not takes; and the
    ``recentShortform`` view leaks ordinary *post* comments (~half the rows),
    so only rows the API itself marks ``shortform`` count as Quick Takes.
    Karma floor / caps are the caller's job — this keeps parsing testable
    against a captured payload.
    """
    results = (((payload or {}).get("data") or {}).get("comments") or {}).get("results")
    items: list[RawItem] = []
    for row in results or []:
        if (not isinstance(row, dict) or row.get("parentCommentId")
                or not row.get("shortform")):
            continue
        url = (row.get("pageUrl") or "").strip()
        summary = take_text((row.get("contents") or {}).get("plaintextMainText"))
        if not url or not summary:
            continue
        karma = row.get("baseScore")
        author = ((row.get("user") or {}).get("displayName") or "").strip()
        items.append(
            RawItem(
                url=url,
                title=_excerpt(" ".join(summary.split())),
                source_key=source_key,
                external_id=f"lw-qt-{row.get('_id') or url}",
                author=author or None,
                summary=summary,
                published_at=_parse_dt(row.get("postedAt")),
                engagement={"lw_karma": karma} if isinstance(karma, (int, float)) else None,
            )
        )
    return items


async def _post_graphql(endpoint: str, query: str) -> dict:
    """POST mirror of ``base.get_with_retry`` (the same ``retry_transient``
    core): one retry on transient failures — a 200-with-``errors`` GraphQL
    answer counts as one — a definitive 4xx raises immediately, and terminal
    failures hit the anomaly ledger via ``_note_fetch_failure`` so a dead API
    shows in the day's OPERATIONAL NOTES."""

    async def _attempt() -> dict:
        async with httpx.AsyncClient(
            timeout=_FETCH_TIMEOUT, headers={"User-Agent": _USER_AGENT}
        ) as client:
            resp = await client.post(endpoint, json={"query": query})
            resp.raise_for_status()
            payload = resp.json()
            # ForumMagnum answers a rejected query with HTTP 200 + an
            # "errors" array and data: null — and a renamed view/field
            # would otherwise degrade to a silent daily zero with nothing
            # in OPERATIONAL NOTES. Treat both shapes as fetch failures.
            if isinstance(payload, dict) and payload.get("errors"):
                raise ValueError("GraphQL reported errors")
            results = ((((payload or {}).get("data") or {})
                        .get("comments") or {}).get("results"))
            if not isinstance(results, list):
                raise ValueError("GraphQL response missing comments.results")
            return payload

    return await retry_transient(
        _attempt,
        retry_wait=_RETRY_WAIT,
        on_terminal=lambda exc: _note_fetch_failure(endpoint, exc, method="POST"),
    )


@source_adapter
class LessWrongShortformAdapter(SourceAdapter):
    type = "lesswrong_shortform"

    def _limits(self, source: "Source") -> tuple[int, int]:
        """(min_karma, max_items) — config defaults, overridable per seed row."""
        cfg = source.config or {}
        try:
            min_karma = int(cfg["min_karma"]) if cfg.get("min_karma") is not None \
                else config.LW_SHORTFORM_MIN_KARMA
        except (TypeError, ValueError):
            min_karma = config.LW_SHORTFORM_MIN_KARMA
        try:
            max_items = int(cfg["max_items"]) if cfg.get("max_items") is not None \
                else config.LW_SHORTFORM_MAX_ITEMS
        except (TypeError, ValueError):
            max_items = config.LW_SHORTFORM_MAX_ITEMS
        return min_karma, max(1, max_items)

    async def fetch_new(self, source: "Source", since: datetime | None) -> list[RawItem]:
        endpoint = (source.config or {}).get("graphql_url") or _GRAPHQL_URL
        min_karma, max_items = self._limits(source)
        try:
            payload = await _post_graphql(endpoint, _QUERY)
            items = parse_shortform(payload, source.key)
        except Exception as exc:  # network / HTTP / parse error — skip this source
            logger.warning("LW shortform fetch failed for %s: %s", source.key, exc_text(exc))
            return []
        items = filter_since(items, _window_start(since))
        items = [
            it for it in items
            if ((it.engagement or {}).get("lw_karma") or 0) >= min_karma
        ]
        # Cap only the fresh (post-cursor) segment, highest-karma kept; the
        # grace-zone re-reads ride along uncapped — the HN rule, and it bites
        # harder here because karma grows with age: a whole-window karma cut
        # would preferentially keep day-old already-ingested re-reads (which
        # URL-dedup drops anyway) and discard today's genuinely fresh takes.
        # At real volume (~10-20 takes/day) the cap shouldn't fire at all —
        # it exists to bound a pathological day.
        since_utc = to_utc(since)

        def _is_fresh(it: RawItem) -> bool:
            return (since_utc is None or it.published_at is None
                    or to_utc(it.published_at) > since_utc)

        fresh = [it for it in items if _is_fresh(it)]
        graced = [it for it in items if not _is_fresh(it)]
        if len(fresh) > max_items:
            fresh.sort(key=lambda it: (it.engagement or {}).get("lw_karma") or 0,
                       reverse=True)
            fresh = fresh[:max_items]
        return fresh + graced
