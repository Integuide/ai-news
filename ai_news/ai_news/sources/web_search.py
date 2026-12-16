"""General web-search adapter — the 'anything the source list missed' agent.

Delegates to the LLM provider's web search. With a live Anthropic key this uses
Claude's server-side web_search tool to surface recent AI capability/safety
news; under the stub provider (the test suite) it returns nothing, so the rest
of the pipeline still runs without network.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from ai_news import config
from ai_news.sources.base import (
    RawItem,
    SourceAdapter,
    exc_text,
    filter_since,
    source_adapter,
)

if TYPE_CHECKING:
    from ai_news.models import Source

logger = logging.getLogger(__name__)


@source_adapter
class WebSearchAdapter(SourceAdapter):
    type = "web_search"

    async def fetch_new(self, source: "Source", since: datetime | None) -> list[RawItem]:
        # Lazy import to avoid a hard dependency cycle (llm imports nothing here).
        from ai_news.llm.provider import get_provider

        provider = get_provider()
        cfg = source.config or {}
        query = cfg.get(
            "query",
            "latest AI developments relevant to AI capabilities, safety, and governance",
        )
        # Per-row search-breadth override: the scoped single-org rows set
        # config["max_uses"] (a smaller-than-general budget sized in seed.py,
        # where the 20260209 filtering-overhead history lives); the general
        # scout omits it and gets the full WEB_SEARCH_MAX_USES budget. `is not None`, not
        # truthiness — a configured 0 means "don't search this row at all",
        # never "fall back to the full default budget".
        try:
            max_uses = int(cfg["max_uses"]) if cfg.get("max_uses") is not None else None
        except (TypeError, ValueError):
            max_uses = None
        if max_uses is not None and max_uses <= 0:
            logger.info(
                "web_search source %s has max_uses=%d — skipping the search",
                source.key, max_uses,
            )
            return []
        try:
            # label: the source key rides into the provider's anomaly notes so
            # a zeroed scout is attributable ("which coverage went thin") in
            # the preview's OPERATIONAL NOTES — the provider can't know it,
            # and this adapter can't tell a failure from an empty search.
            results = await provider.search_web(
                query=query, since=since, max_uses=max_uses, label=source.key
            )
        except Exception as exc:  # never let search break a run
            logger.warning("web_search failed: %s", exc_text(exc))
            return []

        items: list[RawItem] = []
        for r in results:
            if not isinstance(r, dict):
                continue
            url = (r.get("url") or "").strip()
            title = (r.get("title") or "").strip()
            if not url or not title:
                continue
            published_at = r.get("published_at")
            if not isinstance(published_at, datetime):
                published_at = None
            items.append(
                RawItem(
                    url=url,
                    title=title,
                    source_key=source.key,
                    # The model's per-result publisher — credits the individual
                    # lab/outlet instead of this (possibly grouped) scout's name.
                    source_label=r.get("source_name"),
                    author=r.get("author"),
                    summary=r.get("summary"),
                    published_at=published_at,
                )
            )
        # Filter provably-stale items FIRST, then cap — capping before filtering
        # could spend the cap on stale items the model put ahead of fresh ones,
        # shrinking the fresh yield. The recency prompt in ``search_web`` is the
        # first line of defence; this is the in-code backstop (undated items are
        # kept, mirroring the RSS/X adapters — the model isn't reliable about
        # dates and ingest's global URL-dedup catches repeats).
        # The cap is the provider's: the Luna scout reads wider and keeps more
        # (SCOUT_OPENROUTER_MAX_RESULTS) than the Claude one (WEB_SEARCH_MAX_RESULTS).
        cap = getattr(provider, "scout_result_cap", None)
        return filter_since(items, since)[: cap() if cap else config.WEB_SEARCH_MAX_RESULTS]
