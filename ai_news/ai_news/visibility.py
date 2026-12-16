"""Which editions the public may see: the ONE statement of the rule.

SENT, and on or after the archive floor (``config.ARCHIVE_MIN_RUN_DATE``) when
one is set, so the early low-quality editions stay hidden without being
deleted. Every public read of an edition applies these conditions: the archive
and its JSON API (``archive_routes._visible_conditions``), the MCP tools, MCP
Events (``mcp_events``), and the audio edition (``audio.build`` and
``audio_routes``). A new public surface reads through them too.
"""

from __future__ import annotations

from ai_news import config
from ai_news.models import Issue, IssueStatus


def visible_conditions() -> list:
    """SQLAlchemy WHERE conditions for a publicly visible edition."""
    conds = [Issue.status == IssueStatus.SENT]
    if config.ARCHIVE_MIN_RUN_DATE is not None:
        conds.append(Issue.run_date >= config.ARCHIVE_MIN_RUN_DATE)
    return conds
