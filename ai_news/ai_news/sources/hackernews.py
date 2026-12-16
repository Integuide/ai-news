"""Hacker News adapter — front-page stories with real traction.

Hacker News surfaces a lot of links, most of them *not* about AI (Rust threads,
hardware teardowns, startup drama). Rather than dump the whole front page into
the scorer, this adapter reads the **headlines** of recent stories that gained
traction and lets the normal relevance scorer judge them — headlines are short, so
that's cheap, and no separate triage step is needed. Two bounds keep the volume
sane (and the noise out):

- a **points floor** (``config.HACKERNEWS_MIN_POINTS``) — only stories that
  cleared a minimum upvote count are considered; and
- a **per-run cap** (``config.HACKERNEWS_MAX_ITEMS``) — of those, keep the
  highest-voted, so a quiet day stays small and a busy one can't flood scoring.

Because the floor is judged at poll time while the ingest cursor advances on
creation time, the recency window is **widened by an accrual grace**
(``_ACCRUAL_GRACE``): every run re-reads the last ~2 days so a slow-burn story
that crosses the floor after the cursor passed its creation time is still
picked up (re-reads dedup at ingest; see ``fetch_new``).

Data comes from the **Algolia HN Search API** (``hn.algolia.com``, read-only, no
key): one ``search_by_date`` request returns title, external URL, points, comment
count, and creation time for every story in the window — far cheaper than the
official Firebase API's one-request-per-item front-page walk. Like every adapter
this is a pure reader (no DB writes); network/parse failures degrade to ``[]``
with a log line so one flaky poll never breaks a daily run.

A story's link is its **external article** when it has one; text posts (Ask/Show
HN with no URL) fall back to the HN discussion thread, and their ``story_text``
becomes the summary. An external article is **credited to the site that hosts
it** (via ``RawItem.source_label`` — a known outlet's name, else the bare
hostname), not to "Hacker News": HN is where we *found* the link, not the
source of the story (a recurring maintainer correction — see EDITORIAL_RETRO.md
2026-07-02). Only thread-linked text posts, where the discussion itself is the
story, stay credited "Hacker News".
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from urllib.parse import urlencode, urlparse

from ai_news import config
from ai_news.sources.base import (
    RawItem,
    SourceAdapter,
    exc_text,
    filter_since,
    get_with_retry,
    source_adapter,
    strip_html,
    to_utc,
)

if TYPE_CHECKING:
    from ai_news.models import Source

logger = logging.getLogger(__name__)

# A browser-like UA — mirrors the other HTTP adapters; the Algolia API doesn't
# require it, but a consistent identity is polite and harmless.
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 ai_news/0.1 (+https://news.integuide.com)"
)
_FETCH_TIMEOUT = 20.0
_MAX_SUMMARY = 600
_HN_ITEM_URL = "https://news.ycombinator.com/item?id={id}"

# HN points accrue over hours, but the floor is evaluated at poll time — so a
# story below the floor today can be the front page's #1 tomorrow. The ingest
# cursor advances on *creation* time (which never changes), so a window keyed
# to the cursor alone would exclude such a late crosser forever. The query
# window is therefore widened to reach at least this far back on every run,
# letting the floor re-evaluate recent stories. Re-reads of already-ingested
# stories are harmless: the stable ``hn-{objectID}`` external_id and ingest's
# global URL-dedup make the overlap idempotent.
_ACCRUAL_GRACE = timedelta(hours=48)


def _window_start(since: datetime | None) -> datetime | None:
    """The effective recency window: the cursor, widened by the accrual grace."""
    since = to_utc(since)
    if since is None:
        return None
    return min(since, datetime.now(timezone.utc) - _ACCRUAL_GRACE)


# Pretty names for hosts that would read poorly as a bare domain. Keyed by
# hostname with any "www." stripped; a miss falls back to the registrable-domain
# lookup, then to the bare hostname itself (honest, and never *wrong* the way
# "Hacker News" is for a Bloomberg story). Deliberately small — only outlets the
# digest actually meets; extend as corrections come in.
_HOST_LABELS = {
    "anthropic.com": "Anthropic",
    "arstechnica.com": "Ars Technica",
    "arxiv.org": "arXiv",
    "axios.com": "Axios",
    "bbc.co.uk": "BBC",
    "bbc.com": "BBC",
    "blog.google": "Google",
    "bloomberg.com": "Bloomberg",
    "cnbc.com": "CNBC",
    "deepmind.google": "Google DeepMind",
    "economist.com": "The Economist",
    "ft.com": "Financial Times",
    "github.com": "GitHub",
    "lesswrong.com": "LessWrong",
    "nature.com": "Nature",
    "npr.org": "NPR",
    "nytimes.com": "The New York Times",
    "openai.com": "OpenAI",
    "reuters.com": "Reuters",
    "semafor.com": "Semafor",
    "techcrunch.com": "TechCrunch",
    "theatlantic.com": "The Atlantic",
    "theguardian.com": "The Guardian",
    "theverge.com": "The Verge",
    "washingtonpost.com": "The Washington Post",
    "wired.com": "Wired",
    "wsj.com": "The Wall Street Journal",
}


def _source_label(resolved_url: str) -> str | None:
    """The hosting site's credit for an external article, or None for HN threads.

    ``None`` (thread links, unparseable hosts) leaves ``Item.source_label``
    unset so the item falls back to the feed name "Hacker News" — right for a
    text post whose discussion *is* the story, wrong for an external article.
    """
    host = (urlparse(resolved_url).hostname or "").lower().strip(".")
    if not host or host == "news.ycombinator.com":
        return None
    if host.startswith("www."):
        host = host[4:]
    label = _HOST_LABELS.get(host)
    if label is None and host.count(".") > 1:
        # e.g. "opinion.washingtonpost.com" → try the registrable domain too.
        label = _HOST_LABELS.get(".".join(host.rsplit(".", 2)[-2:]))
    return label or host


def _resolve_url(external_url: str, object_id: str) -> str:
    """The story's canonical link: its external article, else the HN thread.

    Text posts (Ask/Show/Tell HN) carry no ``url`` — for those the discussion
    thread *is* the story, so we link it. A non-http(s) external URL (rare, but
    the API is third-party) is treated as missing and also falls back to the
    thread, so we never store an unfollowable link."""
    parsed = urlparse(external_url or "")
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return external_url.strip()
    return _HN_ITEM_URL.format(id=object_id)


def _published(hit: dict) -> datetime | None:
    ts = hit.get("created_at_i")
    if isinstance(ts, (int, float)):
        try:
            return datetime.fromtimestamp(int(ts), tz=timezone.utc)
        except (ValueError, OSError, OverflowError):
            pass
    created = hit.get("created_at")
    if isinstance(created, str) and created:
        try:
            dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None


def _summary(hit: dict, points: int, num_comments: int) -> str:
    """A scorer-facing summary: a text post's body (when present) plus the
    traction line. For a link post there's no body, so just the traction —
    enough context for the scorer, which judges the headline."""
    traction = f"{points} points, {num_comments} comments on Hacker News"
    body = strip_html(hit.get("story_text"), max_len=_MAX_SUMMARY)
    return f"{body} — {traction}" if body else traction


def parse_search(content: bytes | str, source_key: str | None = None) -> list[RawItem]:
    """Parse an Algolia ``search``/``search_by_date`` response into RawItems.

    Pure — no network. Public for tests. Skips malformed hits and titleless
    stories; every kept item carries its points in ``raw['points']`` so the
    adapter can cap to the highest-voted after the since-filter.
    """
    if isinstance(content, (bytes, bytearray)):
        content = content.decode("utf-8", errors="replace")
    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return []
    hits = payload.get("hits") if isinstance(payload, dict) else None
    if not isinstance(hits, list):
        return []

    items: list[RawItem] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        object_id = str(hit.get("objectID") or "").strip()
        title = (hit.get("title") or "").strip()
        if not object_id or not title:
            continue
        points = hit.get("points")
        points = int(points) if isinstance(points, (int, float)) else 0
        num_comments = hit.get("num_comments")
        num_comments = int(num_comments) if isinstance(num_comments, (int, float)) else 0
        resolved_url = _resolve_url(hit.get("url") or "", object_id)
        items.append(
            RawItem(
                url=resolved_url,
                title=title,
                source_label=_source_label(resolved_url),
                source_key=source_key,
                external_id=f"hn-{object_id}",
                summary=_summary(hit, points, num_comments),
                published_at=_published(hit),
                # Poll-time traction → Item.engagement (importance evidence
                # for scoring/assembly; the summary line above is fenced text,
                # this is the structured copy).
                engagement={"hn_points": points, "hn_comments": num_comments},
                raw={"points": points, "num_comments": num_comments},
            )
        )
    return items


@source_adapter
class HackerNewsAdapter(SourceAdapter):
    type = "hackernews"

    def _bounds(self, source: "Source") -> tuple[int, int]:
        """(min_points, max_items) — config defaults, overridable per seed row."""
        cfg = source.config or {}
        try:
            min_points = int(cfg["min_points"]) if cfg.get("min_points") is not None \
                else config.HACKERNEWS_MIN_POINTS
        except (TypeError, ValueError):
            min_points = config.HACKERNEWS_MIN_POINTS
        try:
            max_items = int(cfg["max_items"]) if cfg.get("max_items") is not None \
                else config.HACKERNEWS_MAX_ITEMS
        except (TypeError, ValueError):
            max_items = config.HACKERNEWS_MAX_ITEMS
        return max(0, min_points), max(1, max_items)

    def _search_url(self, min_points: int, since: datetime | None, hits_per_page: int) -> str:
        # numericFilters AND together: traction floor + (when we have a cursor) a
        # server-side recency window, so the API itself drops stories older than
        # the (grace-widened) window.
        filters = [f"points>={min_points}"]
        since = to_utc(since)
        if since is not None:
            filters.append(f"created_at_i>{int(since.timestamp())}")
        params = {
            "tags": "story",
            "numericFilters": ",".join(filters),
            "hitsPerPage": str(hits_per_page),
        }
        return f"{config.HACKERNEWS_API_BASE}/search_by_date?{urlencode(params)}"

    async def fetch_new(self, source: "Source", since: datetime | None) -> list[RawItem]:
        min_points, max_items = self._bounds(source)
        # Fetch comfortably more than the cap so the top-by-points cut is taken
        # from the whole window, not just the newest page (Algolia returns
        # newest-first); capped at the API's 1000-hit ceiling.
        hits_per_page = min(1000, max(max_items * 4, 100))
        cursor = to_utc(since)
        window_start = _window_start(cursor)
        url = self._search_url(min_points, window_start, hits_per_page)
        try:
            resp = await get_with_retry(url, timeout=_FETCH_TIMEOUT, user_agent=_USER_AGENT)
            items = parse_search(resp.content, source.key)
            # Recency backstop (the API already filters, but a SQLite-roundtripped
            # cursor and the shared helper keep this robust), then keep the
            # highest-voted up to the cap — the bound that keeps a busy day in check.
            items = filter_since(items, window_start)
            items.sort(key=lambda it: it.raw.get("points", 0), reverse=True)
            if cursor is None or window_start == cursor:
                return items[:max_items]
            # The window was grace-widened past the cursor: cap only the
            # genuinely fresh (post-cursor) stories — the bound that keeps a
            # busy day in check. The grace zone (created before the cursor) is
            # returned UNCAPPED: it is almost all re-reads of yesterday's
            # toppers, which ingest's URL-dedup drops for free, and the adapter
            # (a pure reader) can't tell a dupe from the marginal late
            # floor-crosser this re-read exists to catch — any points-ranked
            # cut here would trim exactly that low-point tail before dedup ever
            # saw it. Volume stays bounded by hits_per_page.
            fresh: list[RawItem] = []
            graced: list[RawItem] = []
            for it in items:
                pub = to_utc(it.published_at)
                (fresh if pub is None or pub > cursor else graced).append(it)
            return fresh[:max_items] + graced
        except Exception as exc:  # network / HTTP / parse error — skip this source
            logger.warning("Hacker News fetch failed for %s (%s): %s", source.key, url, exc_text(exc))
            return []
