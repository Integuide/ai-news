"""Tests for the roundup-explosion stage (pipeline/roundups.py): unpacking a
newsletter roundup issue into its individual stories as ordinary NEW
candidates, with the issue item itself staying a candidate too.

All offline: a fake provider returns canned RoundupExtracts (the stub default
is none — the live extraction needs web_fetch, which tests never do).
"""

from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from ai_news import config
from ai_news.llm import prompts
from ai_news.llm.provider import (
    RoundupExtract,
    StubProvider,
    _parse_roundup_extracts,
)
from ai_news.models import Item, ItemStatus, Source
from ai_news.pipeline.roundups import explode_roundups

PARENT_URL = "https://jack-clark.net/2026/07/17/import-ai-460/"


class FakeRoundupProvider(StubProvider):
    """StubProvider (deterministic scoring/assembly) + canned roundup extracts."""

    def __init__(self, extracts=None, fail=False):
        self.extracts = list(extracts or [])
        self.fail = fail
        self.calls = 0

    async def extract_roundup_items(self, roundup: dict) -> list[RoundupExtract]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("extraction exploded")
        return self.extracts


def _extract(n: int = 1, **kw) -> RoundupExtract:
    defaults = dict(
        url=f"https://lab{n}.example.com/paper",
        title=f"Lab {n} releases a frontier eval",
        summary="A capability benchmark result.",
        source_name=f"Lab {n}",
        author=None,
    )
    defaults.update(kw)
    return RoundupExtract(**defaults)


async def _add_source(session, key="importai", cfg=None, type="rss") -> Source:
    src = Source(
        key=key, name="Import AI (Jack Clark)", type=type,
        url="https://jack-clark.net/feed/", enabled=True,
        config={"roundup": True, **(cfg or {})},
    )
    session.add(src)
    await session.flush()
    return src


async def _add_parent(session, src, title="Import AI 460: frontier evals",
                      url=PARENT_URL,
                      summary="This week: evals, policy, and a robot.",
                      **kw) -> Item:
    item = Item(
        source_id=src.id, url=url, title=title, status=ItemStatus.NEW,
        summary=summary, **kw,
    )
    session.add(item)
    await session.flush()
    return item


# --- explode_roundups --------------------------------------------------------


async def test_explode_creates_new_candidates(session):
    src = await _add_source(session)
    parent = await _add_parent(session, src)
    provider = FakeRoundupProvider([_extract(1, author="G. Researcher"), _extract(2)])

    summary = await explode_roundups(session, provider)
    assert summary == {"roundups": 1, "items": 2, "corroborated": 0}

    child = (
        await session.execute(
            select(Item).where(Item.url == "https://lab1.example.com/paper")
        )
    ).scalars().one()
    # Ordinary NEW candidate — the generic scorer judges it like any ingested
    # item — attributed to the newsletter's Source row, with the linked page's
    # publication as source_label (the scout precedent) and the author kept.
    assert child.status == ItemStatus.NEW
    assert child.source_id == src.id
    assert child.source_label == "Lab 1"
    assert child.author == "G. Researcher"
    # The issue item itself is untouched as a candidate, just watermarked.
    assert parent.status == ItemStatus.NEW
    assert parent.roundup_extracted_at is not None
    # The child is stamped too — it matches the parents query (roundup
    # source_id, fresh fetched_at), so unstamped it would be re-extracted as a
    # "roundup issue" on the next run.
    assert child.roundup_extracted_at is not None

    # And a second run finds nothing left to unpack — no burned LLM calls.
    provider2 = FakeRoundupProvider([_extract(3)])
    assert (await explode_roundups(session, provider2))["roundups"] == 0
    assert provider2.calls == 0


async def test_known_url_becomes_corroboration_not_duplicate(session):
    src = await _add_source(session)
    await _add_parent(session, src)
    existing = Item(
        url="https://lab1.example.com/paper", title="Already ingested",
        status=ItemStatus.SCORED, relevance_score=55,
    )
    session.add(existing)
    await session.flush()

    summary = await explode_roundups(session, FakeRoundupProvider([_extract(1)]))
    assert summary == {"roundups": 1, "items": 0, "corroborated": 1}

    rows = (
        await session.execute(
            select(Item).where(Item.url == "https://lab1.example.com/paper")
        )
    ).scalars().all()
    assert len(rows) == 1  # corroborated, not duplicated
    assert rows[0].engagement["corroborated_by"] == [src.key]
    assert rows[0].title == "Already ingested"  # untouched otherwise


async def test_own_source_duplicate_is_not_counted_as_corroboration(session):
    src = await _add_source(session)
    await _add_parent(session, src)
    # The newsletter's own earlier item (e.g. last week's issue already carried
    # this link as a child): re-finding it proves nothing, and the run summary
    # must not claim a corroboration that was never recorded.
    own = Item(
        url="https://lab1.example.com/paper", title="Own earlier child",
        source_id=src.id, status=ItemStatus.SCORED,
        # Stamped, as a real child is at birth — otherwise it would itself be
        # selected as a pending "roundup issue" here.
        roundup_extracted_at=datetime.now(timezone.utc) - timedelta(days=1),
    )
    session.add(own)
    await session.flush()

    summary = await explode_roundups(session, FakeRoundupProvider([_extract(1)]))
    assert summary == {"roundups": 1, "items": 0, "corroborated": 0}
    assert own.engagement is None


async def test_a_tracker_tagged_link_to_a_known_story_corroborates_it(session):
    """2026-11-07 audit, ITEM-4: the roundup step looked its URLs up raw while
    get_or_create strips trackers, so a utm-tagged link to a story we already
    held missed the lookup, came back as the existing row, and was stamped and
    counted as a new child (with a watermark models.py says is always NULL on
    a non-roundup row) instead of recording the corroboration."""
    src = await _add_source(session)
    await _add_parent(session, src)
    existing = Item(
        url="https://lab1.example.com/paper", title="Already ingested",
        status=ItemStatus.SCORED, relevance_score=55,
    )
    session.add(existing)
    await session.flush()

    tagged = _extract(1, url="https://lab1.example.com/paper?utm_source=importai&utm_medium=email")
    summary = await explode_roundups(session, FakeRoundupProvider([tagged]))
    assert summary == {"roundups": 1, "items": 0, "corroborated": 1}
    assert existing.roundup_extracted_at is None
    assert existing.engagement["corroborated_by"] == [src.key]
    rows = (await session.execute(
        select(Item).where(Item.url.like("https://lab1.example.com/paper%"))
    )).scalars().all()
    assert rows == [existing]


async def test_a_story_listed_twice_in_one_issue_is_one_child(session):
    """The same story twice in one issue (once tracker-tagged) is one child,
    counted once, never a corroboration of itself."""
    src = await _add_source(session)
    await _add_parent(session, src)
    provider = FakeRoundupProvider([
        _extract(1),
        _extract(1, url="https://lab1.example.com/paper?utm_campaign=weekly"),
    ])
    summary = await explode_roundups(session, provider)
    assert summary == {"roundups": 1, "items": 1, "corroborated": 0}
    [child] = (await session.execute(
        select(Item).where(Item.url == "https://lab1.example.com/paper")
    )).scalars().all()
    assert child.engagement is None


async def test_title_pattern_gates_mixed_feeds(session):
    src = await _add_source(
        session, key="transformer",
        cfg={"roundup_title_pattern": r"(?i)^transformer\s+weekly"},
    )
    article = await _add_parent(
        session, src, title="One deep-dive article",
        url="https://www.transformernews.ai/p/deep-dive",
    )
    weekly = await _add_parent(
        session, src, title="Transformer Weekly: July 17",
        url="https://www.transformernews.ai/p/weekly-july-17",
    )
    provider = FakeRoundupProvider([_extract(1)])

    summary = await explode_roundups(session, provider)
    # Only the Weekly is unpacked; the article is stamped considered without
    # burning an extraction call, and doesn't re-surface next run.
    assert provider.calls == 1
    assert summary["roundups"] == 1
    assert article.roundup_extracted_at is not None
    assert weekly.roundup_extracted_at is not None


async def test_title_pattern_also_matches_the_subtitle(session):
    """Transformer's feed (probed 2026-11-06) titles the Weekly with its lead
    headline and puts "Transformer Weekly: …" in the <description> — which
    the RSS adapter stores as the summary. A title-only gate stamped every
    Weekly "not a roundup" (selection audit 2026-11-07: 0 of 100 roundup
    stories came from Transformer)."""
    src = await _add_source(
        session, key="transformer",
        cfg={"roundup_title_pattern": r"(?i)^transformer\s+weekly"},
    )
    weekly = await _add_parent(
        session, src, title="Was this the AI election?",
        url="https://www.transformernews.ai/p/was-this-the-ai-election",
        summary="Transformer Weekly: Anthropic files for an IPO, and more",
    )
    article = await _add_parent(
        session, src, title="Will Anthropic's post-IPO governance protect it?",
        url="https://www.transformernews.ai/p/anthropic-post-ipo-governance",
        summary="The company has devised an incredibly complex structure",
    )
    provider = FakeRoundupProvider([_extract(1)])

    summary = await explode_roundups(session, provider)
    assert provider.calls == 1  # the Weekly only; the article is skipped
    assert summary["roundups"] == 1
    assert summary["items"] == 1
    assert weekly.roundup_extracted_at is not None
    assert article.roundup_extracted_at is not None


async def test_extraction_failure_leaves_watermark_for_retry(session):
    src = await _add_source(session)
    parent = await _add_parent(session, src)

    summary = await explode_roundups(session, FakeRoundupProvider(fail=True))
    assert summary == {"roundups": 0, "items": 0, "corroborated": 0}
    assert parent.roundup_extracted_at is None  # retried next run

    summary = await explode_roundups(session, FakeRoundupProvider([_extract(1)]))
    assert summary["items"] == 1
    assert parent.roundup_extracted_at is not None


async def test_self_link_and_cap(session, monkeypatch):
    monkeypatch.setattr(config, "ROUNDUP_MAX_ITEMS", 1)
    src = await _add_source(session)
    await _add_parent(session, src)
    provider = FakeRoundupProvider([
        _extract(1, url=PARENT_URL),  # self-link: never a child
        _extract(2),  # over the cap once the self-link consumed slot 1
    ])

    summary = await explode_roundups(session, provider)
    assert summary["items"] == 0


async def test_disabled_or_unflagged_is_a_noop(session, monkeypatch):
    src = await _add_source(session, key="plain", cfg=None)
    src.config = {}  # not a roundup source
    parent = await _add_parent(session, src)
    provider = FakeRoundupProvider([_extract(1)])

    assert (await explode_roundups(session, provider))["roundups"] == 0
    src.config = {"roundup": True}
    monkeypatch.setattr(config, "ROUNDUP_EXTRACT_ENABLED", False)
    assert (await explode_roundups(session, provider))["roundups"] == 0
    assert provider.calls == 0
    assert parent.roundup_extracted_at is None


async def test_stale_parent_outside_candidate_window_skipped(session):
    src = await _add_source(session)
    old = datetime.now(timezone.utc) - timedelta(
        days=config.CANDIDATE_WINDOW_DAYS + 1
    )
    parent = await _add_parent(session, src, fetched_at=old)
    provider = FakeRoundupProvider([_extract(1)])

    summary = await explode_roundups(session, provider)
    assert provider.calls == 0
    assert summary["roundups"] == 0
    assert parent.roundup_extracted_at is None  # lapsed, not considered


async def test_children_flow_through_generic_scoring(session):
    src = await _add_source(session)
    await _add_parent(session, src)
    provider = FakeRoundupProvider([_extract(1)])
    await explode_roundups(session, provider)

    from ai_news.pipeline.score import score_new_items

    await score_new_items(session, provider)
    child = (
        await session.execute(
            select(Item).where(Item.url == "https://lab1.example.com/paper")
        )
    ).scalars().one()
    assert child.status in (ItemStatus.SCORED, ItemStatus.DROPPED)
    assert child.relevance_score is not None


async def test_run_daily_runs_roundup_step(session, monkeypatch):
    async def _noop_seed(_s):
        return 0

    monkeypatch.setattr("ai_news.pipeline.run.ensure_sources_seeded", _noop_seed)
    # type without an adapter: ingest skips the source (no network in tests);
    # the explosion step keys on config["roundup"], not the adapter type.
    src = await _add_source(session, type="noadapter")
    await _add_parent(session, src)
    from ai_news.pipeline.run import run_daily

    summary = await run_daily(session, provider=FakeRoundupProvider([_extract(1)]))
    assert summary.roundups == {"roundups": 1, "items": 1, "corroborated": 0}


# --- parse + prompt ----------------------------------------------------------


def test_parse_roundup_extracts_validates_and_clamps():
    parsed = [
        {"url": "https://a.com/x", "title": "Real story", "summary": "s",
         "source_name": "A", "author": "Jo"},
        {"url": "https://a.com/x", "title": "Same URL again"},  # dup
        {"url": PARENT_URL, "title": "The issue itself"},  # self-link
        # Self-link variants an exact compare would miss: the prompt tells the
        # model to strip tracking params, so its echo of the issue URL can
        # differ from the stored one.
        {"url": PARENT_URL.rstrip("/") + "?utm_source=rss", "title": "Variant"},
        {"url": PARENT_URL.rstrip("/"), "title": "No trailing slash"},
        {"url": "notaurl", "title": "No URL"},
        {"url": "https://b.com/y", "title": ""},  # no title
        "not a dict",
        {"url": "https://c.com/z", "title": "T" * 600, "author": None},
    ]
    out = _parse_roundup_extracts(parsed, PARENT_URL)
    assert [e.url for e in out] == ["https://a.com/x", "https://c.com/z"]
    assert out[0].author == "Jo"
    assert out[1].author is None
    assert len(out[1].title) == 500


def test_roundup_user_prompt_fences_issue_fields():
    user = prompts.format_roundup_user_prompt(
        {"title": "Import AI 460", "url": PARENT_URL,
         "summary": "teaser text", "source_name": "Import AI"},
        max_items=7,
    )
    assert prompts._FENCE_OPEN in user and prompts._FENCE_CLOSE in user
    assert "Import AI 460" in user and PARENT_URL in user
    assert "at most 7 entries" in user
    # The cap is per-call (user prompt); the system prompt stays static/cached.
    assert "{max" not in prompts.ROUNDUP_EXTRACT_SYSTEM_PROMPT


async def test_stub_provider_extracts_nothing():
    assert await StubProvider().extract_roundup_items({"url": "x"}) == []
