"""Claude's Vibes stage — the edition's first-person closing column.

Runs after the check-ins and BEFORE preview/send, so the writer reads the
edition exactly as a reader will (every section — stories, releases, cards,
ICYMI, check-ins — in reader order) and the reviewer's preview carries the
column. Until 2026-09-27 the column was a field of the assembly answer: it
never saw the check-ins (written later) or what the attach guards kept of its
own picks, and it never saw its own earlier columns — a reader called it
"almost too predictable". This stage fixes both: the finished edition, plus
our last few columns (``archive_tools.render_recent_vibes_block``).

Best-effort at every level: the provider call never raises (an empty result
omits the column, and a failure files a ``vibes`` anomaly), and the
``run_daily`` call-site wraps the stage in a SAVEPOINT — the column can never
hold the digest.
"""

from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.archive_tools import (
    archive_toolkit,
    render_edition_block,
    render_recent_vibes_block,
)
from ai_news.llm.provider import LLMProvider, VibesInput
from ai_news.models import Issue

logger = logging.getLogger(__name__)


async def generate_vibes(
    session: AsyncSession, issue: Issue, provider: LLMProvider
) -> bool:
    """Write ``issue.vibes`` (+ ``issue.vibes_spans``) over the finished edition.

    Returns whether a column was written. Skips cleanly (False) when the
    feature is off or the issue is empty (an empty edition doesn't send).
    A re-run for the same issue replaces the column (or clears it on a day
    the writer declines), so it always reflects the edition as it stands.
    """
    if not config.VIBES_ENABLED or not issue.item_count:
        return False

    # Today's edition as a reader sees it: every section, card quotes at the
    # length readers get them. The items are passed explicitly — the issue's
    # relationship isn't loaded on a just-assembled issue (MissingGreenlet).
    from ai_news.digest import _ordered_items

    items = await _ordered_items(session, issue)
    edition_block = render_edition_block(
        issue, items=items, include_checkins=True, include_quick_takes=True,
        quote_limit=config.QUICK_TAKE_QUOTE_MAX_CHARS,
    )
    recent_block = await render_recent_vibes_block(
        session, before=issue.run_date, editions=config.VIBES_RECENT_EDITIONS,
        exclude_issue_ids={issue.id},
    )
    result = await provider.write_vibes(
        VibesInput(edition_block=edition_block, recent_vibes_block=recent_block),
        toolkit=archive_toolkit(session),
    )
    issue.vibes = result.text or None
    issue.vibes_spans = (result.spans or None) if result.text else None
    await session.flush()
    if result.text:
        logger.info(
            "Claude's Vibes: wrote %d chars, %d link(s) (recent columns shown: %s)",
            len(result.text),
            sum(1 for runs in (result.spans or []) for r in runs if r.get("u")),
            "yes" if recent_block else "none",
        )
    else:
        logger.info("Claude's Vibes: no column today")
    return bool(result.text)
