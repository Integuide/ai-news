"""Roundup-explosion stage — unpack newsletter roundups into individual candidates.

Roundup newsletters (Transformer Weekly, Import AI, Good Ancestors' monthly)
cover many separate stories per issue, but ingest stores each issue as ONE
item — so the digest could only ever consider the roundup as a whole. This
step — run daily between ingest and scoring — takes each freshly-ingested
issue from a source flagged ``{"roundup": true}`` in its config and asks the
provider (``extract_roundup_items``, a search-tier call that ``web_fetch``es
the issue page — the feed carries only a teaser) to extract each individual
story: its own outbound URL, a headline, and a short summary.

Extracted stories become ordinary ``NEW`` items (via ``itemops.get_or_create``,
attributed to the newsletter's Source row with the linked page's publication
as ``source_label``) so the generic relevance scorer judges them like anything
ingest found — and they ride the raw feed once scored. The roundup issue
itself stays a candidate too, unchanged. A story URL the pipeline already
holds is recorded as corroboration ("the newsletter carried it too") instead
of duplicated — the same ledger ingest's URL-dedup writes.

Idempotence/retry: ``Item.roundup_extracted_at`` is the watermark. It is
stamped after a successful extraction (even an empty one — "considered"), and
after a ``roundup_title_pattern`` miss (a Transformer article that isn't the
Weekly — the pattern is tried against the title and the stored summary, since
the Weekly now names itself only in its subtitle); an extraction FAILURE
leaves it NULL so the next run retries, until the issue ages past the
candidate window like any other item.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.llm.provider import LLMProvider, _same_page
from ai_news.models import Item, ItemStatus, Source
from ai_news.pipeline.ingest import _record_corroboration
from ai_news.pipeline.itemops import get_or_create

logger = logging.getLogger(__name__)


async def explode_roundups(session: AsyncSession, provider: LLMProvider) -> dict:
    """Unpack pending roundup issues; return ``{"roundups", "items",
    "corroborated"}`` for the run log.

    Raises only on infrastructure failure (the caller SAVEPOINT-guards it);
    a per-issue extraction failure is logged and the issue left unstamped
    for the next run's retry.
    """
    summary = {"roundups": 0, "items": 0, "corroborated": 0}
    if not config.ROUNDUP_EXTRACT_ENABLED:
        return summary
    sources = (
        await session.execute(select(Source).where(Source.enabled.is_(True)))
    ).scalars().all()
    roundup_sources = {s.id: s for s in sources if (s.config or {}).get("roundup")}
    if not roundup_sources:
        return summary

    window_start = datetime.now(timezone.utc) - timedelta(
        days=config.CANDIDATE_WINDOW_DAYS
    )
    parents = (
        await session.execute(
            select(Item)
            .where(
                Item.source_id.in_(roundup_sources.keys()),
                Item.roundup_extracted_at.is_(None),
                Item.fetched_at >= window_start,
            )
            .order_by(Item.fetched_at)
        )
    ).scalars().all()

    unpacked = corroborated = 0
    created_items: list[Item] = []
    now = datetime.now(timezone.utc)
    for parent in parents:
        src = roundup_sources[parent.source_id]
        pattern = (src.config or {}).get("roundup_title_pattern")
        if pattern:
            # The title OR the stored summary (an RSS item's subtitle):
            # Transformer moved "Transformer Weekly: …" from the title into
            # the subtitle by 2026-09-25, and a title-only gate stamped every
            # Weekly "not a roundup" for six weeks (selection audit 2026-11-07).
            try:
                is_roundup = any(
                    re.search(pattern, text)
                    for text in (parent.title or "", parent.summary or "")
                )
            except re.error:
                logger.warning(
                    "Bad roundup_title_pattern for %s: %r — skipping the gate",
                    src.key, pattern,
                )
                is_roundup = True
            if not is_roundup:
                # A single-story article from a mixed feed — considered, not
                # a roundup. Stamp so it isn't re-examined every run.
                parent.roundup_extracted_at = now
                continue
        try:
            extracts = await provider.extract_roundup_items({
                "title": parent.title,
                "url": parent.url,
                "summary": parent.summary or "",
                "source_name": parent.effective_source_name or "",
            })
        except Exception:
            # Leave unstamped: retried next run while the issue is still
            # inside the candidate window, then lapses with it.
            logger.warning(
                "Roundup extraction failed for %s (%.80s); will retry next run",
                src.key, parent.title, exc_info=True,
            )
            continue

        kept = [
            ex for ex in extracts[: config.ROUNDUP_MAX_ITEMS]
            if not _same_page(ex.url, parent.url)  # belt to the provider-side drop
        ]
        n_created = 0
        for ex in kept:
            # ONE lookup decides child vs. known story: get_or_create's own
            # (tracker-stripped, race-aware). A separate pre-lookup on the raw
            # URL used to disagree with it — a utm-tagged link to a row we
            # held missed, came back as that row, and was stamped and counted
            # as a new child with no corroboration (2026-11-07 audit, ITEM-4).
            item, created = await get_or_create(
                session, url=ex.url, title=ex.title, summary=ex.summary,
                source_name=ex.source_name, provider=provider,
                score=False, status=ItemStatus.NEW,
                source_id=src.id, author=ex.author,
            )
            if item is None:
                continue
            if not created:
                # Another source already carried this story — the newsletter
                # covering it too is reception evidence, not a new item. Count
                # only real recordings (the helper no-ops on the item's own
                # source — a child this issue already listed — a repeat key,
                # or a full ledger).
                if _record_corroboration(item, src):
                    corroborated += 1
                continue
            # Stamp the child too: it carries the roundup source's id, a NULL
            # watermark, and a fresh fetched_at — exactly the parents query
            # above — so left unstamped it would burn an extraction call on
            # its own single-story page next run.
            item.roundup_extracted_at = now
            created_items.append(item)
            n_created += 1
        unpacked += 1
        parent.roundup_extracted_at = now
        logger.info(
            "Roundup %s (%.80s): %d stories extracted -> %d new item(s)",
            src.key, parent.title, len(extracts), n_created,
        )

    # Children were born after run.py's enrichment pass over ingest's items, so
    # give them the same best-effort platform signals (arXiv citations, LW/AF
    # karma — Import AI links arXiv constantly) before the scorer sees them.
    # enrich_items never raises and is host-matched (no matching host, no
    # network).
    if created_items and config.ENGAGEMENT_ENRICH_ENABLED:
        from ai_news.enrich import enrich_items

        await enrich_items(created_items)

    await session.flush()
    if unpacked:
        logger.info(
            "Roundups: %d issue(s) unpacked -> %d new item(s), %d corroboration(s)",
            unpacked, len(created_items), corroborated,
        )
    summary.update(
        roundups=unpacked, items=len(created_items), corroborated=corroborated
    )
    return summary
