"""Trends aggregation over the sent-issue history.

It turns the ``Item.categories`` contract — tagged on every item at scoring
time — into counts per category over the sent history, and
``render_trend_context`` hands the editor a compact summary of them: the one
thing a trajectory clause in a blurb may ground in. Nothing public reads it:
trend charts were declined and ``GET /api/trends`` was removed on 2026-11-15
(PLAN.md component 10).

Aggregation is done in Python (not JSON SQL operators) so it runs identically on
SQLite (tests) and Postgres (runtime). Volume is tiny — one issue/day, ~10
items each — so loading the included items and counting in memory is cheap.
"""

from __future__ import annotations

from collections import Counter

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news.models import Issue, IssueStatus, Item, ItemStatus

# Category fields (single-valued) we surface a top-list for, plus the
# multi-valued ``tags`` handled separately.
_CATEGORY_FIELDS = ("capability_area", "risk_type", "governance_area", "lab", "topic")


def _top(counter: Counter, top_n: int) -> list[dict]:
    """Most-common (value, count) as a list of dicts, highest first.

    ``Counter.most_common`` already orders by count; ties keep insertion order,
    which is deterministic for a given input.
    """
    return [{"value": value, "count": count} for value, count in counter.most_common(top_n)]


async def compute_trends(session: AsyncSession, *, top_n: int = 10) -> dict:
    """Aggregate the categorised history of **sent** issues into trend data.

    The whole sent history, hidden early editions included: its one reader is
    the editor's trend context, which is not public.

    Returns a JSON-serialisable dict:

        {
          "issue_count": int,
          "item_count": int,                       # items across sent issues
          "date_range": {"from": iso|None, "to": iso|None},
          "volume": [{"run_date": iso, "item_count": int}, ...],   # oldest→newest
          "categories": {field: [{"value", "count"}, ...]},        # top_n each
          "tags": [{"value", "count"}, ...],                       # top_n
        }
    """
    # Sent issues, oldest → newest, so the volume series reads left-to-right.
    conds = [Issue.status == IssueStatus.SENT]
    issues = (
        await session.execute(
            select(Issue)
            .where(*conds)
            .order_by(Issue.run_date.asc(), Issue.created_at.asc())
        )
    ).scalars().all()

    volume = [
        {"run_date": issue.run_date.isoformat(), "item_count": issue.item_count}
        for issue in issues
    ]

    field_counters: dict[str, Counter] = {f: Counter() for f in _CATEGORY_FIELDS}
    tag_counter: Counter = Counter()
    item_count = 0

    if issues:
        issue_ids = [issue.id for issue in issues]
        # Only the items that actually made each issue. Today the assemble step
        # sets issue_id solely on INCLUDED items, but this seam is a long-lived
        # contract — pinning status here keeps the trends honest if a future
        # change ever back-links non-included items to an issue for traceability.
        cats_rows = (
            await session.execute(
                select(Item.categories).where(
                    Item.issue_id.in_(issue_ids),
                    Item.status == ItemStatus.INCLUDED,
                )
            )
        ).scalars().all()
        item_count = len(cats_rows)
        for cats in cats_rows:
            cats = cats or {}
            for field in _CATEGORY_FIELDS:
                value = cats.get(field)
                if value:
                    field_counters[field][str(value)] += 1
            for tag in cats.get("tags") or []:
                if tag:
                    tag_counter[str(tag)] += 1

    return {
        "issue_count": len(issues),
        "item_count": item_count,
        "date_range": {
            "from": issues[0].run_date.isoformat() if issues else None,
            "to": issues[-1].run_date.isoformat() if issues else None,
        },
        "volume": volume,
        "categories": {f: _top(field_counters[f], top_n) for f in _CATEGORY_FIELDS},
        "tags": _top(tag_counter, top_n),
    }


# How many sent editions the archive needs before trend claims have any ground
# to stand on — below this, render_trend_context withholds the block entirely
# rather than let the model assert "trends" off a handful of data points.
TREND_CONTEXT_MIN_ISSUES = 10


async def render_trend_context(session: AsyncSession) -> str | None:
    """Compact plain-text trend summary for the assembly/revise prompts.

    This is OUR OWN sent-issue history (trusted internal data, so the prompts
    don't fence it). It's what lets a blurb say "the third frontier-capability
    jump we've covered since May" — the product's framed-against-trends promise
    — while keeping every trend claim grounded in supplied data, not the
    model's imagination. Returns None while the archive is too young.
    """
    t = await compute_trends(session)
    if t["issue_count"] < TREND_CONTEXT_MIN_ISSUES:
        return None
    lines = [
        f"Covers {t['issue_count']} sent editions, "
        f"{t['date_range']['from']} to {t['date_range']['to']}. "
        "Counts = how many items in those editions carried each category value:"
    ]
    for field in _CATEGORY_FIELDS:
        tops = t["categories"].get(field) or []
        if tops:
            lines.append(
                f"- {field}: "
                + ", ".join(f"{c['value']} ({c['count']})" for c in tops[:8])
            )
    if t["tags"]:
        lines.append(
            "- tags: " + ", ".join(f"{c['value']} ({c['count']})" for c in t["tags"][:10])
        )
    return "\n".join(lines)
