"""Maintainer-tips stage — turn forwarded links into pre-scored candidates.

The maintainer forwards links (a tweet, a newsletter item, an article) to the
tips address; the inbound webhook (``server/tips_routes.py``) stores each mail
as a :class:`TipSubmission`. This step — run daily between ingest and scoring —
extracts the links (``provider.extract_tips``, which may ``web_fetch`` each one
to write a real headline) and materialises them as ``maintainer_pick`` Items:

- **pre-scored** (``status=SCORED``, score floored at ``TIPS_ITEM_SCORE``) so
  the generic relevance scorer can never bin a pick — the Manifold precedent;
- **flagged** (``Item.maintainer_pick``) so the assembly prompt treats them as
  a strong inclusion default. The editorial cut stays with the assembly editor:
  a dropped pick stays visible in the preview, tagged ``YOUR TIP`` — a news
  tip in the REJECTED STORIES appendix, a tweet tip (``quick_take``-routed
  below) in the QUICK TAKE CANDIDATES appendix, and a tip whose story a sent
  edition already ran in the RETIRED AS ALREADY COVERED block (assembly
  retires already-covered picks like any candidate since 2026-08-23; the
  DROPPED → SCORED flip below means re-forwarding pulls one back, as does a
  reply) — and the maintainer can pull it back with a reply.

A tipped URL the pipeline already ingested is *boosted* (flag + score floor +
re-surfaced into the candidate window) rather than duplicated; one already in
an issue — or already run as a Quick-Take card / ICYMI entry (``INCLUDED``
with no ``issue_id``) — is left alone (it ran, or is about to). ``consumed_at`` is the
idempotence watermark — a re-run only processes unstamped submissions, and a
consumed tip is never lost: it lives on as the Item it produced, a candidate
for the standard ``CANDIDATE_WINDOW_DAYS`` (default 2 — the same freshness
rule as every other item; re-forwarding the link re-dates a lapsed one via
the DROPPED → SCORED flip below).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.anomalies import note_anomaly
from ai_news.enrich import is_lw_comment_url
from ai_news.llm.provider import LLMProvider, ScoreInput, scan_tip_urls
from ai_news.models import Item, ItemStatus, TipSubmission
from ai_news.pipeline.itemops import get_or_create_item
from ai_news.sources.x import parse_status_url
from integuide.privacy import mask_email

logger = logging.getLogger(__name__)


def _candidate_link_count(tip: TipSubmission) -> str:
    """How many distinct http(s) URLs the mail itself carried, rendered for
    the anomaly note — the same scan the extractor's deterministic fallback
    runs, so "had links" is judged the way the step would find them. Capped
    at ``TIPS_MAX_LINKS`` ("10+"): the extractor never considers more, and a
    forwarded newsletter's 34 footer/tracking links would otherwise put a
    number in OPERATIONAL NOTES that matches nothing the reviewer can act on
    (2026-09-02 review). Empty means an ordinary linkless mail."""
    text = f"{tip.subject or ''}\n{tip.body or ''}"
    n = len(scan_tip_urls("", text))
    if not n:
        return ""
    return f"{config.TIPS_MAX_LINKS}+" if n > config.TIPS_MAX_LINKS else str(n)


async def process_tips(session: AsyncSession, provider: LLMProvider) -> dict:
    """Consume pending TipSubmissions into maintainer_pick items.

    Returns a summary dict ``{"submissions": n, "items": m}`` for the run log.
    Raises only on infrastructure failure (the caller SAVEPOINT-guards it);
    extraction itself is failure-tolerant (the provider falls back to
    deterministic link extraction).
    """
    pending = (
        await session.execute(
            select(TipSubmission)
            .where(TipSubmission.consumed_at.is_(None))
            .order_by(TipSubmission.received_at)
        )
    ).scalars().all()
    if not pending:
        return {"submissions": 0, "items": 0}

    payload = [
        {"id": str(t.id), "sender": t.sender or "", "subject": t.subject or "",
         "body": t.body or ""}
        for t in pending
    ]
    extracts = await provider.extract_tips(payload)
    by_submission: dict[str, list] = {}
    for ex in extracts:
        by_submission.setdefault(ex.submission_id, []).append(ex)

    now = datetime.now(timezone.utc)
    # All items this run will flag, keyed by id (the same URL tipped twice —
    # within one email or across two — must not double-count or double-apply).
    picked: dict[str, Item] = {}
    for tip in pending:
        links = by_submission.get(str(tip.id), [])[: config.TIPS_MAX_LINKS]
        results: list[dict] = []
        for ex in links:
            # score=False: scoring is folded into ONE combined call below,
            # so a morning's tipped links cost one LLM round-trip rather
            # than one per URL. That call opts out of the batch queue
            # explicitly (see below), whatever the day's volume.
            item = await get_or_create_item(
                session, url=ex.url, title=ex.title, summary=ex.summary,
                source_name=ex.source_name, provider=provider, score=False,
            )
            if item is None:  # not a usable http(s) URL
                results.append({"url": ex.url, "skipped": "no usable URL"})
                continue
            if item.issue_id is not None or item.status == ItemStatus.INCLUDED:
                # Already placed in an issue (sent, or assembling right now),
                # or already run as a Quick-Take card / ICYMI entry (INCLUDED
                # with no issue_id — `assemble.mark_carded_items_included`) —
                # the tip is moot; don't yank it around. Before 2026-09-17 a
                # re-tipped carded tweet re-dated itself into the pool and
                # rode both reviewer appendices tagged YOUR TIP.
                how = "in an issue" if item.issue_id is not None else "as a card/entry"
                logger.info("Tip URL already ran (%s) — leaving it: %s", how, ex.url)
                results.append({"url": ex.url, "skipped": f"already ran {how}"})
                if item.issue_id is None:
                    # Before 2026-09-17 re-forwarding a carded post re-surfaced
                    # it as a maintainer pick the editor could run as a story;
                    # now it is a no-op, so say so where the maintainer reads
                    # (OPERATIONAL NOTES) and name the path that still works.
                    # Composed text only — never the mail's URL.
                    note_anomaly(
                        "tips",
                        "a forwarded tip's post already ran as a Quick-Take card "
                        "or In Case You Missed It entry — reply to the preview "
                        "to run it as a story",
                    )
                continue
            picked[str(item.id)] = item
            results.append({"item_id": str(item.id), "url": item.url})
        if not links:
            logger.warning(
                "Tip %s from %s contained no extractable news link; consuming anyway",
                tip.id, mask_email(tip.sender),
            )
        # A mail that DID carry links but produced no candidate is consumed
        # like any other (a deterministic fallback would admit footer/
        # unsubscribe links as score-90 picks) — but it must be reviewer-
        # visible the same morning, not a journald-only WARNING: the
        # maintainer's fix is a re-forward, and they can't know to do that
        # from silence. A link the pipeline already placed in an issue is
        # the tip being moot, not a failure. Composed text only (a count) —
        # the ledger renders unfenced, never the mail's URLs.
        produced = any("item_id" in r for r in results)
        moot = any((r.get("skipped") or "").startswith("already ran") for r in results)
        if not produced and not moot:
            n_links = _candidate_link_count(tip)
            if n_links:
                logger.warning(
                    "Tip %s from %s carried %s link(s) but produced no candidate item",
                    tip.id, mask_email(tip.sender), n_links,
                )
                note_anomaly(
                    "tips",
                    f"A forwarded tip with {n_links} link(s) produced no "
                    "candidate item — re-forward it to retry",
                )
        # Consume even a linkless/failed submission: retrying it daily would
        # re-burn extraction on mail that will never yield more (the maintainer
        # can always re-forward), and the row + result stay as the audit trail.
        tip.consumed_at = now
        tip.result = {"items": results}

    await _score_unscored(session, provider, list(picked.values()))
    for item in picked.values():
        item.maintainer_pick = True
        # A tipped tweet defaults to Quick Takes (the maintainer's standing
        # instruction, 2026-08-18: "when I send a tip to a tweet, you should
        # consider if it's a Quick Take"), and so does a tipped LessWrong
        # Quick Take (2026-08-23 — a tipped take ran as a story because only
        # X URLs got the flag; a comment permalink is the same shortform
        # shape). The flag is a routing HINT, not a
        # wall — the pick scores above threshold, so it sits in the news pool
        # too and the editor can still run a truly major thread as a story.
        if parse_status_url(item.url) or is_lw_comment_url(item.url):
            item.quick_take = True
        # Floor, not overwrite: an item the scorer already rated higher keeps it.
        item.relevance_score = max(item.relevance_score or 0, config.TIPS_ITEM_SCORE)
        if not item.relevance_reason:
            item.relevance_reason = "Submitted directly by the maintainer."
        if item.status in (ItemStatus.NEW, ItemStatus.DROPPED):
            item.status = ItemStatus.SCORED
        # Re-surface into the assembly candidate window (it filters on
        # fetched_at): the maintainer re-raised this today, so "seen today" is
        # the honest read — without it, tipping a 5-day-old URL the pipeline
        # once ingested would be a silent no-op. (A previously-broadcast
        # raw-feed item stays stamped, so this can't re-send it there.)
        item.fetched_at = now

    await session.flush()
    logger.info("Tips: %d submission(s) -> %d maintainer-pick item(s)",
                len(pending), len(picked))
    return {"submissions": len(pending), "items": len(picked)}


async def _score_unscored(
    session: AsyncSession, provider: LLMProvider, items: list[Item]
) -> None:
    """One combined, best-effort scoring call for reason/categories.

    Covers items ``get_or_create_item`` just created (``score=False``) and
    already-ingested rows the scorer hasn't reached yet (still NEW) — flipping
    those SCORED below takes them out of the generic scoring pass, so the
    trends contract (categories) is filled here instead. The relevance score
    itself is advisory only (the caller floors it at TIPS_ITEM_SCORE); a
    scoring failure just leaves the default reason and empty categories.
    """
    unscored = [
        it for it in items
        if it.relevance_score is None or it.status == ItemStatus.NEW
    ]
    if not unscored:
        return
    try:
        # use_batch=False: this runs inside the morning's critical path, so it
        # must never sit in the batch queue — a 45-min tail there held the
        # 2026-09-04 digest. Saying so outright beats relying on the group
        # threshold, which a busy tips morning (several submissions x
        # TIPS_MAX_LINKS) could climb past.
        scored = await provider.score_items([
            ScoreInput(str(it.id), it.title, it.url, it.summary or "",
                       it.effective_source_name or "web")
            for it in unscored
        ], use_batch=False)
    except Exception as exc:
        logger.warning("Couldn't score %d tipped item(s): %s", len(unscored), exc)
        return
    by_id = {s.item_id: s for s in scored}
    for it in unscored:
        s = by_id.get(str(it.id))
        if s is not None:
            it.relevance_score = s.relevance_score
            it.relevance_reason = s.relevance_reason
            it.categories = s.categories
