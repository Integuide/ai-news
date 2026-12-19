"""Ingestion stage — read 'what's new since last run' from every source.

For each enabled source: look up its adapter, ask for items newer than the
stored cursor (or a first-run window), persist the genuinely-new ones (dedup by
URL globally), and advance the cursor. Sources run concurrently; one failing
source never aborts the run.
"""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.models import Item, ItemStatus, Source, SourceCursor, ITEM_AUTHOR_MAX_LEN
from ai_news.sources import get_adapter, has_adapter
from ai_news.sources.base import (
    RawItem, first_read_scope, strip_tracking_params, to_utc,
)
from ai_news.sources import x as x_source
from ai_news.sources.x_stats import record_x_ingest_stats

logger = logging.getLogger(__name__)

_MAX_CONCURRENCY = 8
# Defence-in-depth cap on title length (the column is Text/uncapped).
_MAX_TITLE_LEN = 2000
# The bounded VARCHAR columns on Item — external data must be clamped to fit,
# or one oversized field aborts the whole ingest transaction (learned live:
# a LessWrong post's >300-char author list raised StringDataRightTruncationError
# at the bulk INSERT and rolled back the entire morning run, scouts included).
# Derived from the model so a column resize propagates here automatically.
_MAX_AUTHOR_LEN = ITEM_AUTHOR_MAX_LEN  # Text column; clamp is our own bound
_MAX_SOURCE_LABEL_LEN = Item.__table__.c.source_label.type.length
_MAX_EXTERNAL_ID_LEN = Item.__table__.c.external_id.type.length
_MAX_URL_LEN = Item.__table__.c.url.type.length
_MAX_CURSOR_KEY_LEN = SourceCursor.__table__.c.last_item_key.type.length


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _clean_engagement(raw: dict | None) -> dict | None:
    """Numbers-only sanitation of an adapter's engagement dict.

    Engagement values render UNFENCED in prompts (as importance evidence), so
    nothing string-typed from a feed/API may pass through here — keys are
    clamped, values coerced to int, everything else dropped. The isfinite
    check matters: Python's json parser happily yields NaN/inf floats, and
    ``int(nan)`` raising here would abort the whole ingest transaction."""
    if not isinstance(raw, dict):
        return None
    out: dict = {}
    for k, v in raw.items():
        if len(out) >= 12:
            break
        if (isinstance(k, str) and isinstance(v, (int, float))
                and not isinstance(v, bool) and math.isfinite(v)):
            out[k[:50]] = int(v)
    return out or None


def _with_media(engagement: dict | None, media: list[dict] | None) -> dict | None:
    """``engagement`` plus an X post's attached media under ``x.X_MEDIA_KEY``,
    through ``x.clean_media`` (the one door). Not a signal: the prompts'
    signals whitelist never renders it; ``prompts.media_lines`` does, fenced."""
    entries = x_source.clean_media(media) if media else []
    if not entries:
        return engagement
    return {**(engagement or {}), x_source.X_MEDIA_KEY: entries}


def _publication_key(source: Source) -> str:
    """The key a source goes by in the corroboration ledger: its own, or the
    key of the row it is a second feed of (``config["same_publication_as"]``).

    Two rows that read one publication are one voice. ``lesswrong_top`` is
    LessWrong's karma-threshold feed and returns the URLs ``lesswrong`` does,
    so counted as itself it would put "independently surfaced by 1 other
    source(s)" on every LessWrong post that passes 75 karma (2026-11-20)."""
    alias = (source.config or {}).get("same_publication_as")
    key = alias if isinstance(alias, str) and alias else (source.key or str(source.id))
    return key[:100]


def _record_corroboration(
    item: Item, source: Source, owner: Source | None = None
) -> bool:
    """A source returned a URL we already hold — record the duplicate as
    corroboration ("multiple sources carried this") instead of discarding it.

    Only a DIFFERENT source corroborates: the item's own source re-returning
    its URL (cursor re-reads, HN's grace-window re-reads) proves nothing, and
    neither does a second feed of the same publication (``owner`` is the
    item's own Source row when the caller holds it; both rows are read
    through ``_publication_key``). The set of keys is self-deduping, so a
    scout re-finding the same story on consecutive days can't inflate the
    count, and two feeds of one publication returning a third party's item
    count once. Returns whether anything was actually recorded (callers that
    count corroborations must not count the no-op paths).
    """
    if item.source_id is not None and source.id == item.source_id:
        return False
    key = _publication_key(source)
    if owner is not None and _publication_key(owner) == key:
        return False
    eng = dict(item.engagement or {})
    seen = eng.get("corroborated_by")
    seen = [s for s in seen if isinstance(s, str)] if isinstance(seen, list) else []
    if key in seen or len(seen) >= 20:
        return False
    eng["corroborated_by"] = sorted([*seen, key])
    # Reassign, don't mutate: a JSON column mutation isn't change-tracked.
    item.engagement = eng
    return True


async def _fetch_source(source: Source, cursor: SourceCursor | None) -> tuple[Source, list[RawItem]]:
    if not has_adapter(source.type):
        logger.warning("No adapter for source %s (type=%s) — skipping", source.key, source.type)
        return source, []
    # No cursor yet = this source's first read: it gets a lookback window, not
    # None, so the adapter is told separately (the X cap note is about posts
    # lost "since the last run", and here there was none).
    first_read = not (cursor and cursor.last_seen_at)
    since = (
        _utcnow() - timedelta(days=config.FIRST_RUN_LOOKBACK_DAYS)
        if first_read else cursor.last_seen_at
    )
    adapter = get_adapter(source.type)
    try:
        with first_read_scope(first_read):
            items = await adapter.fetch_new(source, since)
    except Exception as exc:  # defensive: adapters already guard, but be safe
        logger.warning("Adapter error for %s: %s", source.key, exc)
        items = []
    return source, items


async def ingest(session: AsyncSession) -> list[Item]:
    """Run all enabled sources, persist new items, advance cursors."""
    # Every row, not only the enabled ones: the corroboration ledger needs an
    # item's own source to tell a second feed of the same publication from a
    # second voice, and that row may since have been disabled.
    source_by_id = {
        s.id: s for s in (await session.execute(select(Source))).scalars().all()
    }
    sources = [s for s in source_by_id.values() if s.enabled]
    cursors = {
        c.source_id: c
        for c in (await session.execute(select(SourceCursor))).scalars().all()
    }

    sem = asyncio.Semaphore(_MAX_CONCURRENCY)

    async def _guarded(src: Source):
        async with sem:
            return await _fetch_source(src, cursors.get(src.id))

    fetched = await asyncio.gather(*[_guarded(s) for s in sources])

    # Global URL dedup — load the items we already hold for any fetched URL
    # (not just the URL strings): a duplicate from a DIFFERENT source is
    # corroboration evidence ("multiple sources carried this"), recorded on the
    # kept item instead of silently discarded.
    # Trackers off FIRST, before dedup: the stored URL is the one the digest
    # links, and the same article arriving with two different utm_ tags is
    # one story, not two (a feed's ?utm_source=rss vs a scout's clean link).
    for _, items in fetched:
        for ri in items:
            if ri.url:
                ri.url = strip_tracking_params(ri.url)
    all_urls = {ri.url for _, items in fetched for ri in items if ri.url}
    existing_by_url: dict[str, Item] = {}
    if all_urls:
        existing_by_url = {
            it.url: it
            for it in (
                await session.execute(select(Item).where(Item.url.in_(all_urls)))
            ).scalars()
        }

    new_items: list[Item] = []
    seen_this_run: dict[str, Item] = {}
    for source, raw_items in fetched:
        newest_seen: datetime | None = None
        newest_key: str | None = None
        for ri in raw_items:
            # The cursor tracks the newest dated item the fetch *returned* —
            # including ones deduped below: a known item still proves the feed
            # was readable through that date, so the window needn't be re-read.
            if ri.published_at and (newest_seen is None or ri.published_at > newest_seen):
                newest_seen = ri.published_at
                newest_key = ri.external_id or ri.url
            if not ri.url:
                continue
            dup = existing_by_url.get(ri.url) or seen_this_run.get(ri.url)
            if dup is not None:
                _record_corroboration(dup, source, source_by_id.get(dup.source_id))
                continue
            if len(ri.url) > _MAX_URL_LEN:
                # Truncating a URL corrupts the link (and we never store an
                # item whose source can't be followed); URLs past 1000 chars
                # are tracking junk in practice. Skip the item, keep the run.
                logger.warning(
                    "Skipping %s item with %d-char URL: %.120s…",
                    source.key, len(ri.url), ri.url,
                )
                continue
            item = Item(
                source_id=source.id,
                # external_id is an opaque per-source dedup key — truncation
                # only weakens dedup for pathological ids (the global URL
                # dedup above still holds).
                external_id=(ri.external_id or None) and ri.external_id[:_MAX_EXTERNAL_ID_LEN],
                url=ri.url,
                title=ri.title[:_MAX_TITLE_LEN] or ri.url,
                author=(ri.author or None) and ri.author[:_MAX_AUTHOR_LEN],
                source_label=(ri.source_label or None) and ri.source_label[:_MAX_SOURCE_LABEL_LEN],
                summary=ri.summary,
                published_at=ri.published_at,
                categories={},
                engagement=_with_media(_clean_engagement(ri.engagement), ri.media),
                status=ItemStatus.NEW,
            )
            session.add(item)
            new_items.append(item)
            seen_this_run[ri.url] = item

        # Advance the cursor only when the fetch returned items. An empty
        # batch is indistinguishable from a failed one (_fetch_source swallows
        # adapter errors to []), so jumping to "now" on empty would skip the
        # outage window — everything published between the old cursor and the
        # failure would be dropped by filter_since forever. Leaving the cursor
        # put just re-reads the window next run; filter_since + the global
        # URL-dedup make the re-read idempotent. A NON-empty batch proves the
        # source was readable: advance to the newest dated item, or to "now"
        # when nothing carried a date — the web_search scout's results are
        # often undated, and never advancing would pin its since window at the
        # first-run lookback forever (undated items are always kept anyway).
        cursor = cursors.get(source.id)
        if cursor is None:
            cursor = SourceCursor(source_id=source.id)
            session.add(cursor)
            cursors[source.id] = cursor
        if newest_seen is not None:
            # Clamp to now: published_at can be third-party-controlled (a
            # model-reported web_search date, a page-supplied <time>), and one
            # future-dated item would otherwise freeze the since window past it
            # — filter_since would drop everything until that date arrives.
            # And never backwards: a fetch can return only rows from before
            # the cursor (HN's grace-zone re-reads; a date-only row on the
            # cursor's day, which filter_since keeps and stamps midnight), and
            # rewinding to them would make the next run re-read, and count
            # against a source's fresh-row cap, rows it already took
            # (2026-11-07 audit, ITEM-7). The old value is clamped too, so a
            # cursor written before the clamp existed heals instead of pinning.
            now = _utcnow()
            new = min(to_utc(newest_seen), now)
            old = to_utc(cursor.last_seen_at)
            cursor.last_seen_at = new if old is None else max(min(old, now), new)
            if newest_key:
                # newest_key is captured before the oversized-URL skip above, so
                # it can exceed the column even when the item itself was dropped.
                # The key is a write-only marker (nothing reads it back), so
                # truncation is harmless — an unclamped write would abort the
                # flush exactly like the Item fields this module already clamps.
                cursor.last_item_key = newest_key[:_MAX_CURSOR_KEY_LEN]
        elif raw_items:
            cursor.last_seen_at = _utcnow()

    # Durable per-account, per-type X cost ledger (no-op when no x sources ran).
    await record_x_ingest_stats(session, fetched)

    await session.flush()
    logger.info("Ingest: %d new items from %d sources", len(new_items), len(sources))
    return new_items
