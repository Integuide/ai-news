"""RSS / Atom / Substack / org-blog adapter.

Fetches the feed over async httpx, parses with feedparser (off-thread, since
feedparser is blocking), and returns items newer than the cursor. Network and
parse failures are swallowed to an empty list with a log line — one flaky feed
never breaks a daily run.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from html import unescape
from time import struct_time
from typing import TYPE_CHECKING

import feedparser

from ai_news.sources.base import (
    RawItem,
    SourceAdapter,
    exc_text,
    filter_since,
    get_with_retry,
    source_adapter,
    strip_html,
)

if TYPE_CHECKING:
    from ai_news.models import Source

logger = logging.getLogger(__name__)

# A browser-like UA — several feed hosts (e.g. Substack/Cloudflare) 403 plain
# bot agents. We still identify ourselves in the comment suffix.
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 ai_news/0.1 (+https://news.integuide.com)"
)
_FETCH_TIMEOUT = 20.0
_MAX_ENTRIES = 60  # safety cap per feed per run


def _to_utc(parsed: struct_time | None) -> datetime | None:
    if not parsed:
        return None
    try:
        return datetime(*parsed[:6], tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def _entry_published(entry) -> datetime | None:
    return _to_utc(
        getattr(entry, "published_parsed", None)
        or getattr(entry, "updated_parsed", None)
    )


def parse_feed(content: bytes | str, source_key: str | None = None) -> list[RawItem]:
    """Parse raw feed bytes into RawItems (pure — no network). Public for tests."""
    feed = feedparser.parse(content)
    items: list[RawItem] = []
    for entry in feed.entries[:_MAX_ENTRIES]:
        url = (getattr(entry, "link", "") or "").strip()
        # Unescape-and-collapse only, NOT strip_html: its tag regex would eat
        # a literal angle-bracket token ("<thinking>" is a plausible headline
        # on an alignment blog), and headlines are the most visible carrier of
        # WordPress's double-escaped entities (the MIRI dc:creator &nbsp; case).
        title = " ".join(unescape(getattr(entry, "title", "") or "").split())
        if not url or not title:
            continue
        entry_content = entry.get("content")
        summary = strip_html(
            getattr(entry, "summary", None)
            or (entry_content[0].get("value") if entry_content else None)
        )
        items.append(
            RawItem(
                url=url,
                title=title,
                source_key=source_key,
                external_id=(getattr(entry, "id", None) or url),
                # strip_html for the entity-unescape: MIRI's dc:creator carries
                # literal &nbsp; between coauthor names. Length is ingest's job
                # (its column clamp), hence max_len=None.
                author=strip_html(getattr(entry, "author", None), max_len=None)
                or None,
                summary=summary,
                published_at=_entry_published(entry),
            )
        )
    return items


@source_adapter
class RSSAdapter(SourceAdapter):
    type = "rss"

    def _feed_url(self, source: "Source") -> str | None:
        return (source.config or {}).get("feed_url") or source.url

    async def fetch_new(self, source: "Source", since: datetime | None) -> list[RawItem]:
        feed_url = self._feed_url(source)
        if not feed_url:
            logger.warning("RSS source %s has no feed url", source.key)
            return []
        try:
            resp = await get_with_retry(
                feed_url, timeout=_FETCH_TIMEOUT, user_agent=_USER_AGENT
            )
            items = await asyncio.to_thread(parse_feed, resp.content, source.key)
            return filter_since(items, since)
        except Exception as exc:  # network / HTTP / parse error — skip this source
            logger.warning("RSS fetch failed for %s (%s): %s", source.key, feed_url, exc_text(exc))
            return []
