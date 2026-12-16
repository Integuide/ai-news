"""The daily pipeline: ingest → score → assemble → (send).

Each stage is a plain async function taking a session; ``run.run_daily`` wires
them together. Stages persist as they go, so a failure mid-run leaves partial
progress in the DB rather than losing everything.
"""

from ai_news.pipeline.assemble import assemble_issue
from ai_news.pipeline.ingest import ingest
from ai_news.pipeline.review import (
    finalize_due_reviews,
    finalize_issue,
    send_preview,
    today_edition_sent,
)
from ai_news.pipeline.run import run_daily
from ai_news.pipeline.score import score_new_items

__all__ = [
    "ingest",
    "score_new_items",
    "assemble_issue",
    "run_daily",
    "send_preview",
    "finalize_issue",
    "finalize_due_reviews",
    "today_edition_sent",
]
