"""Engagement enrichment (ai_news/enrich.py): LW/AF karma + arXiv citations.

All offline: the URL parsers are pure, the fetchers run against an
httpx.MockTransport, and the enrich_items tests monkeypatch the fetchers.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from ai_news import config, enrich
from ai_news.models import Item, ItemStatus
from ai_news.sources.base import to_utc

pytestmark = pytest.mark.anyio


# --- URL parsers ---------------------------------------------------------------


def test_lw_post_id_parses_both_hosts_and_rejects_others():
    ep, pid = enrich._lw_post_id("https://www.lesswrong.com/posts/abcDEF123/some-slug")
    assert ep == "https://www.lesswrong.com/graphql" and pid == "abcDEF123"
    ep, pid = enrich._lw_post_id("https://alignmentforum.org/posts/xYz9/title")
    assert ep == "https://www.alignmentforum.org/graphql" and pid == "xYz9"
    # Trailing-slash-less post URLs parse too.
    assert enrich._lw_post_id("https://lesswrong.com/posts/abc123") is not None
    assert enrich._lw_post_id("https://example.com/posts/abc123/x") is None
    assert enrich._lw_post_id("https://www.lesswrong.com/tag/ai") is None
    assert enrich._lw_post_id("not a url") is None


def test_arxiv_id_parses_modern_and_legacy_ids():
    assert enrich._arxiv_id("https://arxiv.org/abs/2607.02770") == "2607.02770"
    assert enrich._arxiv_id("https://arxiv.org/abs/2607.02770v2") == "2607.02770"
    assert enrich._arxiv_id("https://www.arxiv.org/abs/cs/0112017") == "cs/0112017"
    # /pdf/ and /html/ links carry the same id (HN and tips usually link the
    # PDF); the version and the .pdf tail are dropped for the S2 lookup.
    assert enrich._arxiv_id("https://arxiv.org/pdf/2607.02770") == "2607.02770"
    assert enrich._arxiv_id("https://arxiv.org/pdf/2501.01234v2.pdf") == "2501.01234"
    assert enrich._arxiv_id("https://arxiv.org/html/2501.01234v1") == "2501.01234"
    assert enrich._arxiv_id("https://arxiv.org/pdf/hep-th/9901001v2.pdf") == "hep-th/9901001"
    assert enrich._arxiv_id("https://arxiv.org/abs/2501.012345") is None  # not an id shape
    assert enrich._arxiv_id("https://arxiv.org/list/cs.AI/recent") is None
    assert enrich._arxiv_id("https://example.org/abs/2607.02770") is None


# --- Fetchers (MockTransport) ----------------------------------------------------


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_fetch_lw_karma_reads_base_score():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://www.lesswrong.com/graphql"
        body = json.loads(request.content)
        assert 'selector: {_id: "abc123"}' in body["query"]
        return httpx.Response(200, json={
            "data": {"post": {"result": {"baseScore": 95}}}
        })

    async with _client(handler) as client:
        karma = await enrich._fetch_lw_karma(
            client, "post", "https://www.lesswrong.com/graphql", "abc123"
        )
    assert karma == 95


async def test_fetch_lw_karma_none_on_missing_post():
    async with _client(
        lambda r: httpx.Response(200, json={"data": {"post": None}})
    ) as client:
        assert await enrich._fetch_lw_karma(
            client, "post", "https://www.lesswrong.com/graphql", "gone"
        ) is None


def _s2_row(aid: str, count: int) -> dict:
    return {"paperId": "x", "externalIds": {"ArXiv": aid}, "citationCount": count}


async def test_fetch_citations_batch_one_request_for_all_papers():
    """One batch POST for the whole run's papers — a request per paper tripped
    Semantic Scholar's shared unauthenticated rate pool (every call 429'd,
    2026-08-24..28, so the citation signal was silently dead in prod). Legacy
    ids ride the same chunk (they resolve normally — verified live); unknown
    papers come back null in the aligned list and are simply absent."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.url.path == "/graph/v1/paper/batch"
        assert request.url.params["fields"] == "citationCount,externalIds"
        assert "x-api-key" not in request.headers  # no key configured
        body = json.loads(request.content)
        assert body["ids"] == ["arXiv:2607.02770", "arXiv:cs/0112017", "arXiv:2608.00001"]
        return httpx.Response(200, json=[
            _s2_row("2607.02770", 12), _s2_row("cs/0112017", 6), None,
        ])

    async with _client(handler) as client:
        out = await enrich._fetch_citations_batch(
            client, ["2607.02770", "cs/0112017", "2608.00001"])
    assert out == {"2607.02770": 12, "cs/0112017": 6}
    assert len(calls) == 1


async def test_fetch_citations_batch_chunks_at_cap():
    ids = [f"26{i:02d}.{i:05d}" for i in range(enrich._S2_BATCH_MAX * 2 + 1)]
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body["ids"])
        return httpx.Response(200, json=[
            _s2_row(i.removeprefix("arXiv:"), 1) for i in body["ids"]
        ])

    async with _client(handler) as client:
        out = await enrich._fetch_citations_batch(client, ids)
    assert [len(c) for c in calls] == [enrich._S2_BATCH_MAX, enrich._S2_BATCH_MAX, 1]
    assert [i.removeprefix("arXiv:") for c in calls for i in c] == ids
    assert out == {aid: 1 for aid in ids}


async def test_fetch_citations_batch_retries_a_429_once(monkeypatch):
    async def instant_sleep(_s):
        return None

    monkeypatch.setattr(enrich.asyncio, "sleep", instant_sleep)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429)
        return httpx.Response(200, json=[_s2_row("2607.02770", 12)])

    async with _client(handler) as client:
        out = await enrich._fetch_citations_batch(client, ["2607.02770"])
    assert out == {"2607.02770": 12}
    assert len(calls) == 2

    # A second 429 raises — best-effort ends at one retry.
    calls.clear()
    async with _client(lambda r: (calls.append(r), httpx.Response(429))[1]) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await enrich._fetch_citations_batch(client, ["2607.02770"])
    assert len(calls) == 2


async def test_fetch_citations_batch_sends_api_key_when_configured(monkeypatch):
    monkeypatch.setattr(config, "SEMANTIC_SCHOLAR_API_KEY", "s2-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "s2-key"
        return httpx.Response(200, json=[_s2_row("2607.02770", 12)])

    async with _client(handler) as client:
        assert await enrich._fetch_citations_batch(client, ["2607.02770"]) == {
            "2607.02770": 12}


async def test_fetch_citations_batch_never_misattributes_counts():
    """The batch response is order-preserving per S2's docs, but a silent
    misalignment would feed WRONG counts into the prompts as ``signals:``
    lines — worse than the missing-signal bug the batch shape fixed. A row
    whose externalIds names a different paper is dropped; a response with the
    wrong row count drops the whole chunk."""
    def misaligned(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[
            _s2_row("9999.99999", 500), _s2_row("2608.00001", 3)])

    async with _client(misaligned) as client:
        out = await enrich._fetch_citations_batch(client, ["2607.02770", "2608.00001"])
    assert out == {"2608.00001": 3}  # the verified row survives

    def unverifiable(request: httpx.Request) -> httpx.Response:
        # A row with a count but no ArXiv external id can't be checked against
        # its position; it must not be attributed positionally.
        return httpx.Response(200, json=[
            {"paperId": "x", "externalIds": {}, "citationCount": 500},
            _s2_row("2608.00001", 3)])

    async with _client(unverifiable) as client:
        out = await enrich._fetch_citations_batch(client, ["2607.02770", "2608.00001"])
    assert out == {"2608.00001": 3}

    def short(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[_s2_row("2607.02770", 12)])

    async with _client(short) as client:
        assert await enrich._fetch_citations_batch(
            client, ["2607.02770", "2608.00001"]) == {}


# --- enrich_items ----------------------------------------------------------------


def _item(url: str, engagement=None) -> Item:
    it = Item(url=url, title="t", categories={})
    it.engagement = engagement
    return it


async def test_enrich_items_disabled_or_no_matching_hosts(monkeypatch):
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", False)
    assert await enrich.enrich_items(
        [_item("https://www.lesswrong.com/posts/a1/x")]
    ) == 0
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    # No LW/arXiv host in the batch → zero network, zero enriched.
    assert await enrich.enrich_items([_item("https://example.com/story")]) == 0


async def test_enrich_items_merges_into_existing_engagement(monkeypatch):
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)

    async def fake_karma(client, kind, endpoint, entity_id):
        return 95

    async def fake_citations(client, arxiv_ids):
        return {aid: 3 for aid in arxiv_ids}

    monkeypatch.setattr(enrich, "_fetch_lw_karma", fake_karma)
    monkeypatch.setattr(enrich, "_fetch_citations_batch", fake_citations)

    lw = _item("https://www.lesswrong.com/posts/a1/x",
               engagement={"corroborated_by": ["hn"]})
    paper = _item("https://arxiv.org/abs/2607.02770")
    other = _item("https://example.com/story")
    assert await enrich.enrich_items([lw, paper, other]) == 2
    # Merged, not replaced — ingest's corroboration ledger survives.
    assert lw.engagement == {"corroborated_by": ["hn"], "lw_karma": 95}
    assert paper.engagement == {"citations": 3}
    assert other.engagement is None


async def test_enrich_items_never_raises(monkeypatch):
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)

    async def boom(client, *a):
        raise RuntimeError("API down")

    monkeypatch.setattr(enrich, "_fetch_lw_karma", boom)
    monkeypatch.setattr(enrich, "_fetch_citations_batch", boom)
    lw = _item("https://www.lesswrong.com/posts/a1/x")
    paper = _item("https://arxiv.org/abs/2607.02770")
    assert await enrich.enrich_items([lw, paper]) == 0
    assert lw.engagement is None
    assert paper.engagement is None
    # A batch failure zeroes the run's whole citation signal in ONE log line
    # (vs ~50 in the per-paper shape) — the anomaly note is what keeps it
    # reviewer-visible at that volume.
    from ai_news.anomalies import drain_anomalies

    notes = drain_anomalies()
    assert any(
        n["stage"] == "enrich" and "1 paper(s)" in n["message"] for n in notes
    ), notes


async def test_enrich_items_fetches_citations_once_for_all_papers(monkeypatch):
    """THE invariant the batch shape exists for: N papers, one fetcher call —
    at the enrich_items level, where the ~50-requests-per-run regression
    actually lived. Version-suffixed duplicates de-dup into one id in the
    request, and every item still gets its count."""
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    calls: list[list[str]] = []

    async def fake_citations(client, arxiv_ids):
        calls.append(list(arxiv_ids))
        return {aid: 7 for aid in arxiv_ids}

    monkeypatch.setattr(enrich, "_fetch_citations_batch", fake_citations)
    a = _item("https://arxiv.org/abs/2607.02770")
    a_v2 = _item("https://arxiv.org/abs/2607.02770v2")
    b = _item("https://arxiv.org/abs/2608.00001")
    assert await enrich.enrich_items([a, a_v2, b]) == 3
    assert calls == [["2607.02770", "2608.00001"]]
    for it in (a, a_v2, b):
        assert it.engagement["citations"] == 7


# --- refresh_recent_karma ---------------------------------------------------------


def _db_item(url: str, status: ItemStatus, karma=None, days_old=1, score=30) -> Item:
    it = Item(
        url=url, title=f"post {url[-6:]}", categories={}, status=status,
        relevance_score=score, relevance_reason="test",
        fetched_at=datetime.now(timezone.utc) - timedelta(days=days_old),
    )
    if karma is not None:
        it.engagement = {"lw_karma": karma}
    return it


async def _refresh(session, items, karma_by_url, monkeypatch, reconsider_min=50):
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    monkeypatch.setattr(config, "LW_KARMA_RECONSIDER_MIN", reconsider_min, raising=False)

    async def fake_karma(client, kind, endpoint, entity_id):
        return karma_by_url.get(entity_id)

    monkeypatch.setattr(enrich, "_fetch_lw_karma", fake_karma)
    session.add_all(items)
    await session.flush()
    return await enrich.refresh_recent_karma(session)


async def test_refresh_updates_karma_and_preserves_first_seen(session, monkeypatch):
    scored = _db_item("https://www.lesswrong.com/posts/aaa111/x", ItemStatus.SCORED, karma=12)
    assert await _refresh(session, [scored], {"aaa111": 95}, monkeypatch) == 1
    # A live candidate is judged by the editor at today's karma — the
    # baseline any later second look must double.
    assert scored.engagement == {"lw_karma": 95, "lw_karma_first": 12,
                                 "lw_karma_judged": 95}
    # A second refresh keeps the day-0 baseline, not the last refresh's value.
    async def fake2(client, kind, endpoint, entity_id):
        return 140
    monkeypatch.setattr(enrich, "_fetch_lw_karma", fake2)
    await enrich.refresh_recent_karma(session)
    assert scored.engagement == {"lw_karma": 140, "lw_karma_first": 12,
                                 "lw_karma_judged": 140}
    assert scored.status == ItemStatus.SCORED  # still a candidate, untouched


async def test_refresh_resurrects_blown_up_dropped_post(session, monkeypatch):
    # Dropped at karma 10, now 80: over the floor AND doubled → back to NEW.
    up = _db_item("https://alignmentforum.org/posts/bbb222/x", ItemStatus.DROPPED, karma=10)
    # Dropped when the scorer already SAW karma 60, now 70: floor cleared but
    # not doubled — the scorer already judged it at high karma, don't re-ask.
    flat = _db_item("https://www.lesswrong.com/posts/ccc333/x", ItemStatus.DROPPED, karma=60)
    # High karma but never enriched before (no baseline) → resurrect.
    blind = _db_item("https://www.lesswrong.com/posts/ddd444/x", ItemStatus.DROPPED)
    # Below the floor → stays dropped no matter the rise.
    low = _db_item("https://www.lesswrong.com/posts/eee555/x", ItemStatus.DROPPED, karma=3)
    await _refresh(
        session, [up, flat, blind, low],
        {"bbb222": 80, "ccc333": 70, "ddd444": 55, "eee555": 30}, monkeypatch,
    )
    assert up.status == ItemStatus.NEW
    # The marker records what the re-score is about to see — the next re-ask
    # needs another doubling from here.
    assert up.engagement == {"lw_karma": 80, "lw_karma_first": 10,
                             "lw_karma_judged": 80}
    assert flat.status == ItemStatus.DROPPED
    assert blind.status == ItemStatus.NEW
    assert low.status == ItemStatus.DROPPED
    assert low.engagement["lw_karma"] == 30  # karma still refreshed


async def test_refresh_never_resurrects_assembly_retired_item(session, monkeypatch):
    """An assembly-retired item (DROPPED at/above threshold — a SENT edition
    already ran its story) must not come back on a karma rise: the community
    contradicting the scorer's quality call can't un-publish a story. Karma
    still refreshes (it's in the NEW/SCORED/DROPPED window sweep)."""
    retired = _db_item("https://www.lesswrong.com/posts/fff666/x",
                       ItemStatus.DROPPED, karma=10, score=80)
    assert await _refresh(session, [retired], {"fff666": 95}, monkeypatch) == 1
    assert retired.status == ItemStatus.DROPPED
    assert retired.engagement["lw_karma"] == 95  # refreshed, not resurrected
    assert "lw_karma_judged" not in retired.engagement


async def test_refresh_reask_requires_another_doubling(session, monkeypatch):
    """A post re-rejected AT high karma isn't re-asked every run — only a
    further doubling from the karma the re-score saw reopens the question."""
    it = _db_item("https://www.lesswrong.com/posts/iii999/x", ItemStatus.DROPPED, karma=10)
    await _refresh(session, [it], {"iii999": 80}, monkeypatch)
    assert it.status == ItemStatus.NEW
    it.status = ItemStatus.DROPPED  # the re-score rejected it again

    async def near_flat(client, kind, endpoint, entity_id):
        return 85

    monkeypatch.setattr(enrich, "_fetch_lw_karma", near_flat)
    await enrich.refresh_recent_karma(session)
    assert it.status == ItemStatus.DROPPED  # 85 < 2×80 — scorer already saw ~this
    assert it.engagement["lw_karma"] == 85
    assert it.engagement["lw_karma_first"] == 10  # display baseline never ratchets

    async def doubled(client, kind, endpoint, entity_id):
        return 170

    monkeypatch.setattr(enrich, "_fetch_lw_karma", doubled)
    await enrich.refresh_recent_karma(session)
    assert it.status == ItemStatus.NEW  # 170 ≥ 2×80 — genuinely new evidence
    assert it.engagement["lw_karma_judged"] == 170


async def test_run_daily_refreshes_karma_and_rescores_resurrected_post(session, monkeypatch):
    """End-to-end wiring: the run step refreshes karma, resurrects the
    blown-up dropped post, and the same run's scoring pass re-judges it."""

    async def _noop_seed(_s):
        return 0

    monkeypatch.setattr("ai_news.pipeline.run.ensure_sources_seeded", _noop_seed)
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    monkeypatch.setattr(config, "LW_KARMA_RECONSIDER_MIN", 50, raising=False)

    async def fake_karma(client, kind, endpoint, entity_id):
        return 90

    monkeypatch.setattr(enrich, "_fetch_lw_karma", fake_karma)
    # Keyword-rich title so the stub scorer clears the threshold on re-judge.
    it = Item(
        url="https://www.lesswrong.com/posts/jjj000/x",
        title="Interpretability evals find deceptive alignment in frontier model",
        categories={}, status=ItemStatus.DROPPED,
        relevance_score=20, relevance_reason="scored low on day 0",
        fetched_at=datetime.now(timezone.utc) - timedelta(days=1),
    )
    session.add(it)
    await session.flush()

    from ai_news.pipeline.run import run_daily

    await run_daily(session)
    assert it.status != ItemStatus.DROPPED  # resurrected and re-scored
    assert it.relevance_reason != "scored low on day 0"
    assert it.relevance_score >= config.RELEVANCE_THRESHOLD
    assert it.engagement["lw_karma"] == 90
    assert it.engagement["lw_karma_judged"] == 90


async def test_refresh_resurrects_a_day_four_climber_into_a_fresh_window(
    session, monkeypatch,
):
    """The maintainer's 09-28 ask (retro 2026-10-02): a forum post that climbs
    on day two, three or four still gets considered — but the refresh only
    reached the 2-day candidate window. Out to LW_KARMA_RECONSIDER_DAYS a
    scorer-DROPPED post is re-read, and a resurrection re-stamps fetched_at: every pool keys
    its window on it, and so does scoring's stale-NEW sweep, which would
    otherwise re-drop it as "aged out unscored" in the same run."""
    monkeypatch.setattr(config, "LW_KARMA_RECONSIDER_DAYS", 5)
    climber = _db_item("https://www.lesswrong.com/posts/kkk111/x",
                       ItemStatus.DROPPED, karma=45, days_old=4)
    # The edge case the old 2h headroom guarded: resurrected right at the
    # candidate window's edge — the fresh stamp makes the headroom moot.
    edge = _db_item("https://www.lesswrong.com/posts/kkk222/x", ItemStatus.DROPPED, karma=10)
    edge.fetched_at = (
        datetime.now(timezone.utc)
        - timedelta(days=config.CANDIDATE_WINDOW_DAYS)
        + timedelta(minutes=30)
    )
    before = datetime.now(timezone.utc)
    assert await _refresh(
        session, [climber, edge], {"kkk111": 285, "kkk222": 200}, monkeypatch
    ) == 2
    for it in (climber, edge):
        assert it.status == ItemStatus.NEW
        assert to_utc(it.fetched_at) >= before
    assert climber.engagement == {"lw_karma": 285, "lw_karma_first": 45,
                                  "lw_karma_judged": 285}

    # The same run's scoring pass judges it rather than aging it out.
    from ai_news.pipeline.score import score_new_items

    await score_new_items(session)
    assert climber.relevance_reason != "aged out unscored (scoring kept failing)"


async def test_refresh_resurrects_a_candidate_the_editor_passed_over(session, monkeypatch):
    """Swarm Scaling, the 09-28 ask's own example: it scored 45 against prod's
    threshold of 40, sat in two days' pools unpicked, aged out — and reached
    285 karma. A SCORED post past the window that never ran gets the same
    second look as a scorer-DROPPED one, its baseline the karma the EDITOR
    last saw it at (stamped on each in-window refresh), not day-0: a post the
    editor passed on at 60 needs 120, not 2x its first-seen 20."""
    monkeypatch.setattr(config, "LW_KARMA_RECONSIDER_DAYS", 5)
    swarm = _db_item("https://www.lesswrong.com/posts/nnn111/x",
                     ItemStatus.SCORED, karma=45, days_old=1, score=45)
    seen_high = _db_item("https://www.lesswrong.com/posts/nnn222/x",
                         ItemStatus.SCORED, karma=20, days_old=1, score=55)
    assert await _refresh(
        session, [swarm, seen_high], {"nnn111": 70, "nnn222": 60}, monkeypatch
    ) == 2
    # Still live candidates: refreshed, judged at today's karma, untouched.
    assert (swarm.status, swarm.engagement["lw_karma_judged"]) == (ItemStatus.SCORED, 70)
    assert seen_high.engagement["lw_karma_judged"] == 60

    # Three days later both have aged out of the window unpicked.
    for it in (swarm, seen_high):
        it.fetched_at = datetime.now(timezone.utc) - timedelta(days=4)

    async def later(client, kind, endpoint, entity_id):
        return {"nnn111": 285, "nnn222": 100}[entity_id]

    monkeypatch.setattr(enrich, "_fetch_lw_karma", later)
    before = datetime.now(timezone.utc)
    await enrich.refresh_recent_karma(session)
    assert swarm.status == ItemStatus.NEW  # 285 >= 2x70: back for a re-score
    assert to_utc(swarm.fetched_at) >= before
    assert swarm.engagement["lw_karma_judged"] == 285
    # 100 doubles the first-seen 20 but not the 60 the editor passed it at.
    assert seen_high.status == ItemStatus.SCORED
    assert seen_high.engagement["lw_karma_judged"] == 60  # frozen out of window


async def test_refresh_never_resurrects_an_aged_out_maintainer_pick(session, monkeypatch):
    """#744 review: a tipped post's score is the tips floor, and a re-score
    would replace it with the plain verdict — possibly DROPPING the
    maintainer's own pick. It had its window; a climb doesn't reopen it."""
    monkeypatch.setattr(config, "LW_KARMA_RECONSIDER_DAYS", 5)
    pick = _db_item("https://www.lesswrong.com/posts/ppp111/x", ItemStatus.SCORED,
                    karma=10, days_old=4, score=90)
    pick.maintainer_pick = True
    read: list[str] = []

    async def fake_karma(client, kind, endpoint, entity_id):
        read.append(entity_id)
        return 500

    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    monkeypatch.setattr(enrich, "_fetch_lw_karma", fake_karma)
    session.add(pick)
    await session.flush()
    await enrich.refresh_recent_karma(session)
    assert read == []  # not even re-read
    assert (pick.status, pick.relevance_score) == (ItemStatus.SCORED, 90)


async def test_refresh_horizon_reads_only_what_can_still_come_back(session, monkeypatch):
    """Past the candidate window only a post we passed on is re-read
    (scorer-DROPPED, or a SCORED candidate that never ran) — an
    assembly-retired one is an API call for nothing; past
    LW_KARMA_RECONSIDER_DAYS nothing is; non-LW items never are."""
    monkeypatch.setattr(config, "LW_KARMA_RECONSIDER_DAYS", 5)
    days = config.CANDIDATE_WINDOW_DAYS + 1
    retired = _db_item("https://www.lesswrong.com/posts/mmm222/x",
                       ItemStatus.DROPPED, karma=10, days_old=days, score=80)
    ran = _db_item("https://www.lesswrong.com/posts/mmm444/x",
                   ItemStatus.INCLUDED, karma=10, days_old=days, score=80)
    too_old = _db_item("https://www.lesswrong.com/posts/mmm333/x",
                       ItemStatus.DROPPED, karma=5, days_old=6)
    other = _db_item("https://example.com/story", ItemStatus.DROPPED, days_old=days)
    read: list[str] = []

    async def fake_karma(client, kind, endpoint, entity_id):
        read.append(entity_id)
        return 500

    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    monkeypatch.setattr(enrich, "_fetch_lw_karma", fake_karma)
    session.add_all([retired, ran, too_old, other])
    await session.flush()
    assert await enrich.refresh_recent_karma(session) == 0
    assert read == []
    assert too_old.status == ItemStatus.DROPPED
    assert too_old.engagement == {"lw_karma": 5}


async def test_refresh_reads_a_legacy_reconsidered_stamp_as_the_baseline(
    session, monkeypatch,
):
    """Rows resurrected before 2026-10-03 carry the old key name; it still
    counts as the karma the re-score judged them at."""
    it = _db_item("https://www.lesswrong.com/posts/ooo111/x", ItemStatus.DROPPED, karma=10)
    it.engagement = {"lw_karma": 80, "lw_karma_first": 10, "lw_karma_reconsidered": 80}
    await _refresh(session, [it], {"ooo111": 120}, monkeypatch)
    assert it.status == ItemStatus.DROPPED  # 120 < 2x80


async def test_refresh_disabled_and_reconsider_off(session, monkeypatch):
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", False)
    assert await enrich.refresh_recent_karma(session) == 0
    # Floor 0 = resurrection off, but karma still refreshes.
    dropped = _db_item("https://www.lesswrong.com/posts/ggg777/x", ItemStatus.DROPPED, karma=5)
    assert await _refresh(session, [dropped], {"ggg777": 400}, monkeypatch,
                          reconsider_min=0) == 1
    assert dropped.status == ItemStatus.DROPPED
    assert dropped.engagement["lw_karma"] == 400


async def test_refresh_never_raises_on_fetch_failure(session, monkeypatch):
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)

    async def boom(client, *a):
        raise RuntimeError("API down")

    monkeypatch.setattr(enrich, "_fetch_lw_karma", boom)
    it = _db_item("https://www.lesswrong.com/posts/hhh888/x", ItemStatus.DROPPED, karma=5)
    session.add(it)
    await session.flush()
    assert await enrich.refresh_recent_karma(session) == 0
    assert it.engagement == {"lw_karma": 5}
    assert it.status == ItemStatus.DROPPED


# --- Quick Take (shortform comment) karma ------------------------------------


_QT_URL = "https://www.lesswrong.com/posts/HbkNAyAoa4gCnuzwa/wei-dai-s-shortform?commentId=FcnjgBzqBxJswa8RM"


def test_lw_comment_id_claims_permalinks_and_post_id_defers():
    """A commentId permalink is a *comment* karma reference — routing it to the
    post query would overwrite the take's karma with its shortform container
    post's (the pre-2026-08-23 latent bug)."""
    ep, cid = enrich._lw_comment_id(_QT_URL)
    assert ep == "https://www.lesswrong.com/graphql" and cid == "FcnjgBzqBxJswa8RM"
    assert enrich._lw_post_id(_QT_URL) is None  # comment ref wins outright
    assert enrich._lw_karma_ref(_QT_URL) == (
        "comment", "https://www.lesswrong.com/graphql", "FcnjgBzqBxJswa8RM")
    # A plain post URL still resolves as a post.
    assert enrich._lw_karma_ref("https://www.lesswrong.com/posts/abc1/x") == (
        "post", "https://www.lesswrong.com/graphql", "abc1")
    # AF mirror, other hosts, malformed ids.
    assert enrich._lw_comment_id(
        "https://alignmentforum.org/posts/a/x?commentId=Zz9")[1] == "Zz9"
    assert enrich._lw_comment_id("https://example.com/p?commentId=abc") is None
    assert enrich._lw_comment_id(
        "https://www.lesswrong.com/posts/a/x?commentId=<bad>") is None
    assert enrich._lw_comment_id("https://www.lesswrong.com/posts/a/x") is None


async def test_fetch_lw_karma_comment_kind_queries_comment():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["query"].lstrip("{ ").startswith("comment(")
        assert 'selector: {_id: "FcnjgBzqBxJswa8RM"}' in body["query"]
        return httpx.Response(200, json={
            "data": {"comment": {"result": {"baseScore": 21}}}
        })

    async with _client(handler) as client:
        karma = await enrich._fetch_lw_karma(
            client, "comment", "https://www.lesswrong.com/graphql", "FcnjgBzqBxJswa8RM"
        )
    assert karma == 21


async def test_refresh_resurrects_quick_take_at_shortform_floor(session, monkeypatch):
    """A DROPPED Quick Take reconsiders at the (lower) shortform floor while a
    post at the same karma stays put under the post floor."""
    monkeypatch.setattr(config, "LW_SHORTFORM_RECONSIDER_MIN", 20, raising=False)
    take = _db_item(_QT_URL, ItemStatus.DROPPED, karma=10)
    post = _db_item("https://www.lesswrong.com/posts/kkk111/x", ItemStatus.DROPPED, karma=10)
    assert await _refresh(
        session, [take, post],
        {"FcnjgBzqBxJswa8RM": 25, "kkk111": 25}, monkeypatch, reconsider_min=50,
    ) == 2
    assert take.status == ItemStatus.NEW      # 25 ≥ 20 and ≥ 2×10
    assert post.status == ItemStatus.DROPPED  # 25 < the 50 post floor


async def test_enrich_skips_karma_call_when_adapter_already_captured(monkeypatch):
    """A freshly-ingested Quick Take already carries its baseScore from the
    adapter's bulk query — re-fetching it per item minutes later would double
    the LW API load for a number that hasn't moved (the daily refresh keeps
    it current)."""
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    calls = {"n": 0}

    async def counting_karma(client, kind, endpoint, entity_id):
        calls["n"] += 1
        return 42

    monkeypatch.setattr(enrich, "_fetch_lw_karma", counting_karma)
    take = _item(_QT_URL, engagement={"lw_karma": 7})
    post = _item("https://www.lesswrong.com/posts/a1/x")  # no karma yet — fetched
    assert await enrich.enrich_items([take, post]) == 1
    assert calls["n"] == 1
    assert take.engagement == {"lw_karma": 7}   # untouched
    assert post.engagement == {"lw_karma": 42}


async def test_fetch_lw_comment_texts_reads_body_and_author(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "plaintextMainText" in body["query"]
        return httpx.Response(200, json={"data": {"comment": {"result": {
            "user": {"displayName": "Wei Dai"},
            "contents": {"plaintextMainText": "The  take\nitself."},
        }}}})

    real_client = httpx.AsyncClient

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(enrich.httpx, "AsyncClient", fake_client)
    out = await enrich.fetch_lw_comment_texts(
        [_QT_URL, "https://example.com/not-a-comment"])
    # Laid out as the shortform adapter stores it (take_text), not flattened.
    assert out == {_QT_URL: {"text": "The  take\nitself.", "author": "Wei Dai"}}
    # Failures/non-comment URLs are simply absent; never raises.
    monkeypatch.setattr(
        enrich.httpx, "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(
            lambda r: httpx.Response(500))))
    assert await enrich.fetch_lw_comment_texts([_QT_URL]) == {}


async def test_fetch_lw_comment_texts_are_storable(monkeypatch):
    """The quote repair stores both as they come, and one flush writes them all."""
    body = json.dumps({"data": {"comment": {"result": {
        "user": {"displayName": "Ann\0 Example"},
        "contents": {"plaintextMainText": "A\0 take\ud800."},
    }}}})
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        enrich.httpx, "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=body))))
    assert await enrich.fetch_lw_comment_texts([_QT_URL]) == {
        _QT_URL: {"text": "A take.", "author": "Ann Example"}}


# --- the all-failed tripwire (2026-09-02) ------------------------------------


async def test_enrich_items_notes_only_when_every_karma_call_fails(monkeypatch):
    """Per-item karma failures stay INFO (best-effort, noisy on a bad day);
    an LW/AF outage — EVERY karma call failing — earns one WARNING + anomaly
    note, the way the S2 batch failure does, so it is reviewer-visible."""
    from ai_news.anomalies import drain_anomalies

    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)

    async def no_citations(client, arxiv_ids):
        return {}

    monkeypatch.setattr(enrich, "_fetch_citations_batch", no_citations)

    async def one_of_two(client, kind, endpoint, entity_id):
        if entity_id == "bad":
            raise RuntimeError("down")
        return 40

    monkeypatch.setattr(enrich, "_fetch_lw_karma", one_of_two)
    good = _item("https://www.lesswrong.com/posts/ok1/x")
    bad = _item("https://www.lesswrong.com/posts/bad/x")
    paper = _item("https://arxiv.org/abs/2607.02770")
    assert await enrich.enrich_items([good, bad, paper]) == 1
    assert drain_anomalies() == []  # a partial failure is not an outage

    async def down(client, kind, endpoint, entity_id):
        raise RuntimeError("down")

    monkeypatch.setattr(enrich, "_fetch_lw_karma", down)
    a = _item("https://www.lesswrong.com/posts/aaa/x")
    b = _item("https://alignmentforum.org/posts/bbb/x")
    # Already-captured karma (the shortform adapter's rows) makes no call, so
    # it neither counts as attempted nor as failed.
    captured = _item("https://www.lesswrong.com/posts/ccc/x", engagement={"lw_karma": 5})
    assert await enrich.enrich_items([a, b, captured, paper]) == 0
    notes = drain_anomalies()
    assert [n["message"] for n in notes] == [
        "LW/AF karma fetch failed for all 2 item(s)"
    ]


async def test_refresh_notes_only_when_every_call_fails(session, monkeypatch):
    from ai_news.anomalies import drain_anomalies

    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    items = [
        _db_item("https://www.lesswrong.com/posts/fff666/x", ItemStatus.SCORED, karma=12),
        _db_item("https://www.lesswrong.com/posts/ggg777/x", ItemStatus.SCORED, karma=3),
    ]
    session.add_all(items)
    await session.flush()

    async def half(client, kind, endpoint, entity_id):
        if entity_id == "fff666":
            raise RuntimeError("down")
        return 9

    monkeypatch.setattr(enrich, "_fetch_lw_karma", half)
    assert await enrich.refresh_recent_karma(session) == 1
    assert drain_anomalies() == []

    async def down(client, kind, endpoint, entity_id):
        raise RuntimeError("down")

    monkeypatch.setattr(enrich, "_fetch_lw_karma", down)
    assert await enrich.refresh_recent_karma(session) == 0
    assert [n["message"] for n in drain_anomalies()] == [
        "LW/AF karma refresh fetch failed for all 2 item(s)"
    ]
