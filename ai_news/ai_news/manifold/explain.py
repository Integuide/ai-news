"""Turn a detected swing into a 'suspected reason + sources'.

Thin orchestration: pull the market's recent comments (one of the two things the
user asked us to read — "google around or read comments"), hand them plus the
swing details to the LLM provider, and get back a short explanation with any
corroborating sources it found via web search. Everything degrades gracefully —
a swing is still worth reporting even if we can't pin down why.
"""

from __future__ import annotations

import logging

from ai_news import config
from ai_news.llm.provider import LLMProvider, SwingExplainInput, SwingExplanation
from ai_news.manifold.client import ManifoldClient
from ai_news.manifold.detect import SwingDelta, format_estimate

logger = logging.getLogger(__name__)


async def investigate_swing(
    *,
    question: str,
    url: str,
    manifold_id: str,
    swing: SwingDelta,
    client: ManifoldClient,
    provider: LLMProvider,
    close_date: str | None = None,
) -> SwingExplanation:
    """Investigate one swing. Never raises — returns an empty explanation on error."""
    try:
        comments = await client.get_comments(manifold_id, limit=10)
    except Exception as exc:  # client already guards, but be safe
        logger.warning("comment fetch failed for %s: %s", manifold_id, exc)
        comments = []

    if swing.kind == "numeric":
        move_summary = (
            f"the market's expected value {swing.direction} from "
            f"{format_estimate(swing.value_before)} to {format_estimate(swing.value_after)}"
        )
    elif swing.milestone:
        side = (
            f"above {round(config.MANIFOLD_MILESTONE_HIGH * 100)}%"
            if swing.milestone == "high"
            else f"below {round(config.MANIFOLD_MILESTONE_LOW * 100)}%"
        )
        move_summary = (
            f"the probability reached {round(swing.prob_after * 100)}% — crossing "
            f"{side} for the first time (it was {round(swing.prob_before * 100)}%)"
        )
    elif swing.is_new_entrant:
        move_summary = f"a new option appeared at {round(swing.prob_after * 100)}%"
    else:
        move_summary = None

    ctx = SwingExplainInput(
        question=question,
        url=url,
        answer_text=swing.answer_text,
        direction=swing.direction,
        points=swing.points,
        prob_before=swing.prob_before,
        prob_after=swing.prob_after,
        comments=[c.text for c in comments],
        close_date=close_date,
        move_summary=move_summary,
    )
    try:
        return await provider.explain_swing(ctx)
    except Exception as exc:
        logger.warning("explain_swing errored for %s: %s", manifold_id, exc)
        return SwingExplanation(reason="", sources=[])
