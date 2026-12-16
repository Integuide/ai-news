"""Unit tests for the trends aggregation (the chart feature's data seam)."""

from datetime import date, datetime, timezone

from ai_news.models import Issue, IssueStatus, Item, ItemStatus
from ai_news.trends import compute_trends, render_trend_context


async def _sent_issue(session, *, run_date, items):
    """Create a SENT issue with categorised INCLUDED items. ``items`` is a list of
    (url, categories) tuples."""
    issue = Issue(
        run_date=run_date,
        status=IssueStatus.SENT,
        subject=f"Issue {run_date.isoformat()}",
        sent_at=datetime(run_date.year, run_date.month, run_date.day, 13, tzinfo=timezone.utc),
        item_count=len(items),
    )
    session.add(issue)
    await session.flush()
    for pos, (url, cats) in enumerate(items):
        session.add(Item(
            url=url, title=f"t{pos}", categories=cats, status=ItemStatus.INCLUDED,
            issue_id=issue.id, position=pos, relevance_score=80,
        ))
    await session.flush()
    return issue


async def test_compute_trends_empty(session):
    t = await compute_trends(session)
    assert t["issue_count"] == 0
    assert t["item_count"] == 0
    assert t["volume"] == []
    assert t["tags"] == []
    assert t["date_range"] == {"from": None, "to": None}
    # every category key is present (the stable shape the chart layer relies on)
    assert set(t["categories"]) == {
        "capability_area", "risk_type", "governance_area", "lab", "topic"
    }


async def test_compute_trends_aggregates_and_orders(session):
    await _sent_issue(session, run_date=date(2026, 5, 30), items=[
        ("https://e/a1", {"risk_type": "cyber misuse", "lab": "Anthropic", "tags": ["evals", "cyber"]}),
        ("https://e/a2", {"capability_area": "agentic coding", "lab": "OpenAI", "tags": ["agentic"]}),
    ])
    await _sent_issue(session, run_date=date(2026, 6, 1), items=[
        ("https://e/b1", {"risk_type": "cyber misuse", "lab": "Anthropic", "tags": ["cyber"]}),
        ("https://e/b2", {"risk_type": "deception", "lab": "Anthropic", "tags": ["evals"]}),
        ("https://e/b3", {"governance_area": "EU AI Act", "tags": []}),
    ])

    t = await compute_trends(session)
    assert t["issue_count"] == 2
    assert t["item_count"] == 5
    # volume is oldest → newest
    assert t["volume"] == [
        {"run_date": "2026-05-30", "item_count": 2},
        {"run_date": "2026-06-01", "item_count": 3},
    ]
    assert t["date_range"] == {"from": "2026-05-30", "to": "2026-06-01"}

    # risk_type: cyber misuse (2) ranks above deception (1)
    risk = t["categories"]["risk_type"]
    assert risk[0] == {"value": "cyber misuse", "count": 2}
    assert {"value": "deception", "count": 1} in risk
    # lab Anthropic appears 3x
    assert {"value": "Anthropic", "count": 3} in t["categories"]["lab"]
    # tags flattened across items
    tag_counts = {d["value"]: d["count"] for d in t["tags"]}
    assert tag_counts["cyber"] == 2
    assert tag_counts["evals"] == 2
    assert tag_counts["agentic"] == 1


async def test_compute_trends_excludes_unsent(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), items=[
        ("https://e/sent", {"risk_type": "deception", "tags": ["x"]}),
    ])
    # A draft/assembled issue with items must NOT contribute to the archive trends.
    draft = Issue(run_date=date(2026, 6, 2), status=IssueStatus.ASSEMBLED, item_count=1)
    session.add(draft)
    await session.flush()
    session.add(Item(
        url="https://e/draft", title="draft", categories={"risk_type": "cyber misuse", "tags": ["y"]},
        status=ItemStatus.INCLUDED, issue_id=draft.id, position=0,
    ))
    await session.flush()

    t = await compute_trends(session)
    assert t["issue_count"] == 1
    assert t["item_count"] == 1
    assert {"value": "cyber misuse", "count": 1} not in t["categories"]["risk_type"]
    assert all(d["value"] != "y" for d in t["tags"])


async def test_compute_trends_only_counts_included_items(session):
    # Defence in depth: only INCLUDED items count, even if a non-included item
    # were ever back-linked to a sent issue.
    issue = Issue(run_date=date(2026, 6, 1), status=IssueStatus.SENT, item_count=1)
    session.add(issue)
    await session.flush()
    session.add(Item(
        url="https://e/inc", title="inc", categories={"risk_type": "deception", "tags": ["a"]},
        status=ItemStatus.INCLUDED, issue_id=issue.id, position=0,
    ))
    session.add(Item(
        url="https://e/drop", title="drop", categories={"risk_type": "cyber misuse", "tags": ["b"]},
        status=ItemStatus.DROPPED, issue_id=issue.id,
    ))
    await session.flush()

    t = await compute_trends(session)
    assert t["item_count"] == 1
    assert {"value": "cyber misuse", "count": 1} not in t["categories"]["risk_type"]
    assert all(d["value"] != "b" for d in t["tags"])


async def test_compute_trends_top_n_caps(session):
    # 12 distinct topics, one item each → top_n should cap the returned list.
    await _sent_issue(session, run_date=date(2026, 6, 1), items=[
        (f"https://e/{i}", {"topic": f"topic-{i}", "tags": []}) for i in range(12)
    ])
    t = await compute_trends(session, top_n=5)
    assert len(t["categories"]["topic"]) == 5


async def test_render_trend_context_withheld_while_archive_young(session):
    """Below the minimum sent history there's no ground for trend claims —
    the prompt block must be withheld entirely, not rendered thin."""
    for i in range(3):
        await _sent_issue(session, run_date=date(2026, 6, 1 + i), items=[
            (f"https://e/{i}", {"capability_area": "agents", "tags": []}),
        ])
    assert await render_trend_context(session) is None


async def test_render_trend_context_summarises_history(session):
    for i in range(10):
        await _sent_issue(session, run_date=date(2026, 6, 1 + i), items=[
            (f"https://e/{i}a", {"capability_area": "agents", "lab": "OpenAI", "tags": ["evals"]}),
            (f"https://e/{i}b", {"risk_type": "misuse", "tags": []}),
        ])
    ctx = await render_trend_context(session)
    assert ctx is not None
    assert "10 sent editions" in ctx
    assert "2026-06-01 to 2026-06-10" in ctx
    assert "agents (10)" in ctx        # counts ground "Nth time we've covered X"
    assert "misuse (10)" in ctx
    assert "evals (10)" in ctx
