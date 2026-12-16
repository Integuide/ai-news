"""Tests for the models — defaults, tokens, categorisation contract."""

from datetime import date

from sqlalchemy import select

from ai_news.models import (
    EMPTY_CATEGORIES,
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    Source,
    SourceType,
    Subscriber,
    SubscriberStatus,
)


async def test_subscriber_defaults(session):
    sub = Subscriber(email="A@B.com", email_normalized="a@b.com")
    session.add(sub)
    await session.flush()
    assert sub.status == SubscriberStatus.ACTIVE
    assert sub.is_active is True
    assert sub.unsubscribe_token and len(sub.unsubscribe_token) >= 32
    assert sub.created_at is not None


async def test_unsubscribe_tokens_unique(session):
    a = Subscriber(email="a@x.com", email_normalized="a@x.com")
    b = Subscriber(email="b@x.com", email_normalized="b@x.com")
    session.add_all([a, b])
    await session.flush()
    assert a.unsubscribe_token != b.unsubscribe_token


async def test_item_categories_contract(session):
    src = Source(key="k", name="n", type=SourceType.RSS, url="http://x")
    session.add(src)
    await session.flush()
    item = Item(
        source_id=src.id, url="http://x/1", title="t",
        categories=dict(EMPTY_CATEGORIES), status=ItemStatus.NEW,
    )
    session.add(item)
    await session.flush()
    fetched = (await session.execute(select(Item))).scalars().one()
    assert set(fetched.categories) == {
        "capability_area", "risk_type", "governance_area", "lab", "topic", "tags"
    }
    assert fetched.categories["tags"] == []
    assert fetched.categories["governance_area"] is None


async def test_item_effective_source_name(session):
    """source_label wins; else the Source name; else "" (no source)."""
    src = Source(key="china_labs", name="Chinese AI labs (Qwen · Kimi · …)",
                 type=SourceType.WEB_SEARCH, url="http://x")
    # source_label overrides the (grouped) Source name.
    labelled = Item(source=src, url="http://x/1", title="t",
                    source_label="Alibaba Qwen", categories={})
    assert labelled.effective_source_name == "Alibaba Qwen"
    # No label → the feed-level Source name.
    plain = Item(source=src, url="http://x/2", title="t", categories={})
    assert plain.effective_source_name == "Chinese AI labs (Qwen · Kimi · …)"
    # No label and no source → empty string.
    orphan = Item(url="http://x/3", title="t", categories={})
    assert orphan.effective_source_name == ""


async def test_issue_item_relationship_ordering(session):
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.ASSEMBLED)
    session.add(issue)
    await session.flush()
    for i in range(3):
        session.add(Item(url=f"http://x/{i}", title=f"t{i}", issue_id=issue.id, position=2 - i, status=ItemStatus.INCLUDED, categories={}))
    await session.flush()
    loaded = (
        await session.execute(
            select(Item).where(Item.issue_id == issue.id).order_by(Item.position)
        )
    ).scalars().all()
    assert [i.position for i in loaded] == [0, 1, 2]


async def test_source_cursor_cascade(session):
    from ai_news.models import SourceCursor

    src = Source(key="k2", name="n", type=SourceType.RSS, url="http://x")
    session.add(src)
    await session.flush()
    session.add(SourceCursor(source_id=src.id))
    await session.flush()
    cur = (await session.execute(select(SourceCursor))).scalars().one()
    assert cur.source_id == src.id
