"""itemops.get_or_create(_item): resolving a model-found URL to an Item row.

The rest of the module (verbatim-quote repair, page fetch guard) is covered
in test_pipeline.py / test_assemble*.py; this file holds the lookup's own
lifecycle rules (docs/state-machines.md, "Item status × issue membership").
"""

from datetime import date

import pytest
from sqlalchemy import select

from ai_news.llm.provider import StubProvider
from ai_news.models import Issue, IssueStatus, Item, ItemStatus
from ai_news.pipeline.itemops import get_or_create, get_or_create_item
from ai_news.pipeline.score import AGED_OUT_REASON


class CountingStub(StubProvider):
    def __init__(self):
        self.scored: list[list[str]] = []

    async def score_items(self, items, *, use_batch=None):
        self.scored.append([it.url for it in items])
        return await super().score_items(items, use_batch=use_batch)


async def _held(session, url="https://lab.example.com/frontier-eval", **kw) -> Item:
    item = Item(url=url,
                title="Frontier lab publishes a dangerous-capability evaluation",
                summary="AI safety evaluation of a frontier model.",
                categories={}, **kw)
    session.add(item)
    await session.flush()
    return item


async def test_an_existing_unscored_row_is_scored_and_keeps_its_status(session):
    """2026-11-07 audit, ITEM-6: a NEW row whose scoring group failed, found
    by URL (an editor-found story, a reviewer-added one), was returned as-is
    and placed with no score or categories. Every score=True caller places
    the row next, so it is scored here; its status stays the caller's."""
    held = await _held(session, status=ItemStatus.NEW)
    provider = CountingStub()

    item = await get_or_create_item(
        session, url=held.url + "?utm_source=x", title="Editor's headline",
        summary="", source_name="Lab blog", provider=provider,
    )
    assert item is held
    assert provider.scored == [[held.url]]
    assert held.relevance_score is not None and held.relevance_reason
    assert held.categories and held.categories != {}
    assert held.status == ItemStatus.NEW          # placement sets it, not us
    assert held.title.startswith("Frontier lab")  # an existing row keeps its own


async def test_an_aged_out_row_counts_as_never_scored(session):
    held = await _held(session, status=ItemStatus.DROPPED, relevance_score=0,
                       relevance_reason=AGED_OUT_REASON)
    provider = CountingStub()
    await get_or_create_item(session, url=held.url, title="t", summary="",
                             source_name="Lab", provider=provider)
    assert provider.scored == [[held.url]]
    assert held.relevance_reason != AGED_OUT_REASON
    assert held.status == ItemStatus.DROPPED


async def test_a_scored_row_is_never_rescored_and_score_false_scores_nothing(session):
    held = await _held(session, status=ItemStatus.SCORED, relevance_score=71,
                       relevance_reason="kept")
    provider = CountingStub()
    await get_or_create_item(session, url=held.url, title="t", summary="",
                             source_name="Lab", provider=provider)
    unscored = await _held(session, url="https://lab.example.com/other",
                           status=ItemStatus.NEW)
    await get_or_create_item(session, url=unscored.url, title="t", summary="",
                             source_name="Lab", provider=provider, score=False)
    assert provider.scored == []
    assert (held.relevance_score, held.relevance_reason) == (71, "kept")
    assert unscored.relevance_score is None


async def test_get_or_create_reports_whether_it_created_the_row(session):
    held = await _held(session, status=ItemStatus.SCORED, relevance_score=60)
    provider = CountingStub()
    found, created = await get_or_create(
        session, url=held.url + "?utm_medium=email", title="t", summary="",
        source_name="Lab", provider=provider, score=False,
    )
    assert (found, created) == (held, False)
    fresh, created = await get_or_create(
        session, url="https://lab.example.com/new", title="New", summary="",
        source_name="Lab", provider=provider, score=False,
    )
    assert created is True and fresh.url == "https://lab.example.com/new"
    again, created = await get_or_create(
        session, url="https://lab.example.com/new", title="New", summary="",
        source_name="Lab", provider=provider, score=False,
    )
    assert (again, created) == (fresh, False)
    assert await get_or_create(
        session, url="javascript:alert(1)", title="x", summary="",
        source_name="", provider=provider,
    ) == (None, False)
    rows = (await session.execute(select(Item))).scalars().all()
    assert len(rows) == 2


async def test_the_suite_guard_catches_an_unpaired_item_write(session):
    """ITEM-8: the status / issue_id / position pairing has no DB CHECK (an
    UPDATE of a pre-existing odd prod row would abort a run), so conftest's
    before_flush guard holds every product writer the suite runs to it. This
    proves the guard is live (the write is made through a product module, as
    a real writer would be), and that a test's own hand-built placement is
    not judged."""
    issue = Issue(run_date=date(2026, 6, 1), status=IssueStatus.DRAFT)
    session.add(issue)
    await session.flush()
    placed = await _held(session, status=ItemStatus.INCLUDED, issue_id=issue.id, position=0)

    # A detach that forgets the position, as product code would write it.
    _assign_as_product(placed, issue_id=None)
    with pytest.raises(AssertionError, match="ITEM-8"):
        await session.flush()
    await session.rollback()

    loose = await _held(session, url="https://lab.example.com/loose", status=ItemStatus.SCORED)
    issue2 = Issue(run_date=date(2026, 6, 2), status=IssueStatus.DRAFT)
    session.add(issue2)
    await session.flush()
    _assign_as_product(loose, issue_id=issue2.id, position=0)   # status left SCORED
    with pytest.raises(AssertionError, match="ITEM-8"):
        await session.flush()
    await session.rollback()

    # The same odd write made by a test is a fixture, not a writer: allowed.
    odd = await _held(session, url="https://lab.example.com/odd", status=ItemStatus.SCORED)
    issue3 = Issue(run_date=date(2026, 6, 3), status=IssueStatus.DRAFT)
    session.add(issue3)
    await session.flush()
    odd.issue_id = issue3.id
    await session.flush()


def _assign_as_product(item, **values):
    """Assign attributes from a frame whose code lives in ai_news/, the way a
    product writer's assignment looks to the guard."""
    import ai_news.pipeline.itemops as product_module

    code = compile("for k, v in values.items(): setattr(item, k, v)",
                   product_module.__file__, "exec")
    exec(code, {}, {"item": item, "values": values})
