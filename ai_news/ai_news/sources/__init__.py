"""Source-adapter layer — the pluggable ingestion seam.

Each source type (``rss``, ``html``, ``web_search``, ``hackernews``,
``lesswrong_shortform``, ``x``) is a ``SourceAdapter`` registered by its
``SourceType``. The ingest pipeline looks an adapter up by the source's
``type`` and asks it for what's new since the last cursor. Adding a new source
*type* later is: write an adapter, register it — no pipeline changes.
"""

from ai_news.sources.base import (
    RawItem,
    SourceAdapter,
    get_adapter,
    has_adapter,
    register_adapter,
    source_adapter,
)

# Import adapter modules for their registration side effects.
from ai_news.sources import hackernews  # noqa: F401
from ai_news.sources import html  # noqa: F401
from ai_news.sources import lesswrong_shortform  # noqa: F401
from ai_news.sources import rss  # noqa: F401
from ai_news.sources import web_search  # noqa: F401
from ai_news.sources import x  # noqa: F401

__all__ = [
    "RawItem",
    "SourceAdapter",
    "get_adapter",
    "has_adapter",
    "register_adapter",
    "source_adapter",
]
