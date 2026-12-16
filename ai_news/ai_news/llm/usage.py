"""Persist the provider's in-memory LLM cost ledger to ``llm_usage``.

The provider is session-free by design (a process-global singleton), so it
accumulates usage records in memory (``ClaudeProvider._note_usage``) and the
pipeline drains them here at its commit points — the end of the daily run and
the finalize/revise path. Best-effort like every telemetry write: a flush
failure is logged and the records dropped, never allowed to abort a run. The
stub provider has no ledger (``drain_usage`` absent), so tests and degraded
runs flush nothing.
"""

from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from ai_news.models import LlmUsage

logger = logging.getLogger(__name__)


async def flush_llm_usage(session: AsyncSession, provider) -> int:
    """Drain ``provider``'s recorded usage into the DB. Returns rows written."""
    drain = getattr(provider, "drain_usage", None)
    if drain is None:
        return 0
    records = drain()
    if not records:
        return 0
    try:
        # SAVEPOINT: a bad row (or a session already poisoned by the caller)
        # must roll back only the ledger write, never the run's real work.
        async with session.begin_nested():
            session.add_all(LlmUsage(**r) for r in records)
    except Exception:
        logger.exception(
            "failed to persist %d LLM usage record(s); dropping them", len(records)
        )
        return 0
    logger.info("recorded %d LLM usage row(s)", len(records))
    return len(records)
