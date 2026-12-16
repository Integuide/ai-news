"""Scoring stage — relevance-score new items against the editorial lens.

Loads ``NEW`` items, scores them through the LLM provider, writes back the
score / reason / categorisation, and moves each item to ``SCORED`` (or
``DROPPED`` if it falls below the relevance threshold). Items whose LLM call
failed outright get no result and stay ``NEW`` — they retry next run rather
than being permanently dropped by a transient outage.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import config
from ai_news.anomalies import note_anomaly
from ai_news.llm import ScoreInput, get_provider
from ai_news.llm.provider import LLMProvider
from ai_news.models import Item, ItemStatus

logger = logging.getLogger(__name__)

# The reason stamped on an item that aged out of the candidate window still
# unscored — its score of 0 is not a verdict, and the selection audit
# (ai_news.selection_audit) keys on this text to count it as unscored.
AGED_OUT_REASON = "aged out unscored (scoring kept failing)"


async def score_new_items(
    session: AsyncSession, provider: LLMProvider | None = None
) -> list[Item]:
    """Score every ``NEW`` item; return the items that passed the threshold."""

    provider = provider or get_provider()

    # Retry-with-a-horizon: a failed-group item stays NEW to retry (below),
    # but an item older than the assembly candidate window can never ship —
    # without this cutoff, one pathological item deterministically poisoning
    # its group would re-burn LLM spend every run forever. Age it out loudly.
    window_start = datetime.now(timezone.utc) - timedelta(days=config.CANDIDATE_WINDOW_DAYS)
    stale = (
        await session.execute(
            select(Item).where(Item.status == ItemStatus.NEW, Item.fetched_at < window_start)
        )
    ).scalars().all()
    for it in stale:
        it.relevance_score = 0
        it.relevance_reason = AGED_OUT_REASON
        it.status = ItemStatus.DROPPED
    if stale:
        logger.warning(
            "Dropped %d item(s) that aged out of the %d-day candidate window unscored",
            len(stale), config.CANDIDATE_WINDOW_DAYS,
        )

    items = (
        await session.execute(
            select(Item)
            .where(Item.status == ItemStatus.NEW)
            .options(selectinload(Item.source))
        )
    ).scalars().all()
    if not items:
        return []

    inputs = [
        ScoreInput(
            item_id=str(it.id),
            title=it.title,
            url=it.url,
            summary=it.summary or "",
            source_name=it.effective_source_name,
            engagement=it.engagement,
        )
        for it in items
    ]
    results = {r.item_id: r for r in await provider.score_items(inputs)}

    passed: list[Item] = []
    unscored = 0
    for it in items:
        r = results.get(str(it.id))
        if r is None:
            # No result means the group's LLM call failed (transport/parse) —
            # leave the item NEW so the next run retries it. DROPPING here
            # would be permanent (URL-dedup blocks re-ingest), turning a
            # transient outage into deleted news.
            unscored += 1
            continue
        it.relevance_score = r.relevance_score
        it.relevance_reason = r.relevance_reason
        it.categories = r.categories
        it.quick_take = r.quick_take
        # The authors' organisation, when the scorer could tell — one input to
        # the digest's "Author, Affiliation via Site" attribution line.
        it.author_affiliation = r.author_affiliation or it.author_affiliation
        # A Quick-Take-flagged item stays a candidate even below the news
        # threshold (it's quotable, not newsworthy — the assembly editor may
        # pick it for its section); only un-flagged sub-threshold items are
        # dropped.
        if r.relevance_score >= config.RELEVANCE_THRESHOLD:
            it.status = ItemStatus.SCORED
            passed.append(it)
        elif r.quick_take:
            it.status = ItemStatus.SCORED
        else:
            it.status = ItemStatus.DROPPED

    await session.flush()
    if unscored:
        logger.warning(
            "Scoring left %d/%d item(s) NEW (failed LLM group) — they retry next run",
            unscored, len(items),
        )
        note_anomaly(
            "scoring",
            f"{unscored} of {len(items)} new item(s) could not be scored (a "
            "scoring call failed) — they are missing from today's pools and "
            "retry tomorrow",
        )
    logger.info(
        "Scored %d items, %d above threshold (%d)",
        len(items) - unscored, len(passed), config.RELEVANCE_THRESHOLD,
    )
    return passed
