"""Tests for the LLM cost ledger: pricing math, provider recording, the
flush-to-DB helper, and the /admin/api/costs aggregation."""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import pytest

import server.admin as admin
from ai_news import config
from ai_news.llm import pricing
from ai_news.llm.provider import ClaudeProvider, StubProvider, _usage_stage
from ai_news.llm.usage import flush_llm_usage
from ai_news.models import LlmUsage


# --- pricing ----------------------------------------------------------------


def test_rates_prefix_matching():
    assert pricing.rates_for("claude-fable-5").input == 10.0
    # Fable 5.1 beats the "claude-fable-5" key on longest prefix — same
    # per-token rates, but a QUARTER of the cache-read price. Getting this
    # wrong is a 4x overstatement of the biggest editorial line, so it's
    # asserted against the Fable 5 rate, not just against a constant.
    assert pricing.rates_for("claude-fable-5-1").input == 10.0
    assert pricing.rates_for("claude-fable-5-1").output == 50.0
    assert pricing.rates_for("claude-fable-5-1").cache_read == 0.25
    assert pricing.rates_for("claude-fable-5-1").cache_read == (
        pricing.rates_for("claude-fable-5").cache_read / 4
    )
    # Cache WRITES are unchanged at 1.25x — only reads moved.
    assert pricing.rates_for("claude-fable-5-1").cache_write_5m == (
        pricing.rates_for("claude-fable-5").cache_write_5m
    )
    # Fable 5.2 is its own row ($8/$40, cache reads $0.20, 5m writes $10):
    # falling through to "claude-fable-5" would price reads five-fold.
    fable52 = pricing.rates_for("claude-fable-5-2")
    assert (fable52.input, fable52.output) == (8.0, 40.0)
    assert fable52.cache_read == pytest.approx(0.20)
    assert fable52.cache_write_5m == 10.0
    assert pricing.rates_for("claude-opus-4-8").input == 5.0
    # Opus 5.5 is cheaper than Opus 5 and must not fall through to its prefix.
    opus55 = pricing.rates_for("claude-opus-5-5")
    assert (opus55.input, opus55.output) == (4.0, 20.0)
    assert opus55.cache_write_5m == 5.0
    # Asserted against Opus 5's rate, not just a constant: cache reads are the
    # 0.05x exception (0.4x of Opus 5's $0.50), and normalising the multiplier
    # back to 0.1x must fail here.
    assert opus55.cache_read == pytest.approx(
        pricing.rates_for("claude-opus-5").cache_read * 0.4
    )
    assert pricing.rates_for("claude-opus-5").input == 5.0
    # A dated snapshot id resolves through the Opus 5.5 key, not Opus 5's.
    assert pricing.rates_for("claude-opus-5-5-20260930") == opus55
    # Opus 5.6 has a row of its own at the same rates (model page, read
    # 2026-12-22). Checked against the table's keys as well: without the row
    # it would resolve, at Opus 5's rates, and nothing would error.
    assert "claude-opus-5-6" in pricing._RATES
    assert pricing.rates_for("claude-opus-5-6") == opus55
    assert pricing.compute_cost_usd(
        "claude-opus-5-6", input_tokens=1_000_000, output_tokens=1_000_000,
        cache_read_tokens=1_000_000, cache_write_tokens=1_000_000,
    ) == pytest.approx(4 + 20 + 0.20 + 5)
    # Longest prefix wins: opus 4.1 (legacy pricing) over the opus-4 tier.
    assert pricing.rates_for("claude-opus-4-1").input == 15.0
    # Dated full ids resolve through the prefix.
    assert pricing.rates_for("claude-haiku-4-5-20251001").output == 5.0
    # Unknown models price at the top tier — visible, never silently $0.
    assert pricing.rates_for("some-new-model").input == 10.0


def test_sonnet5_is_flat_two_ten_on_every_date():
    """The launch "intro" $2/$10 became the standard price; the $3/$15 this
    table had scheduled for 2026-09-01 never happened (pricing page, read
    2026-09-11). Pin every date on both sides of the cancelled cutover — a
    re-derivation of stored rows passes each row's ``run_date`` and must land
    on the same number regardless."""
    for on in (date(2026, 7, 29), date(2026, 8, 31), date(2026, 9, 1), date(2026, 9, 11), None):
        r = pricing.rates_for("claude-sonnet-5", on=on)
        assert (r.input, r.output) == (2.0, 10.0), on
        assert r.cache_read == pytest.approx(0.2)
    # A dated snapshot id resolves through the prefix like every other family.
    assert pricing.rates_for("claude-sonnet-5-20260601").input == 2.0
    # Sonnet 5.5 is the same price except cache reads: 0.05x, $0.10/MTok,
    # half Sonnet 5's (pricing page, read 2026-11-13). The row carried the
    # 0.1x default until then and this test pinned the wrong number with it.
    r = pricing.rates_for("claude-sonnet-5-5")
    assert (r.input, r.output) == (2.0, 10.0)
    assert r.cache_read == pytest.approx(0.10)
    assert r.cache_write_5m == pytest.approx(2.50)
    assert pricing.rates_for("claude-sonnet-5-5-20260929") == r
    assert pricing.compute_cost_usd(
        "claude-sonnet-5-5", cache_read_tokens=1_000_000) == pytest.approx(0.10)
    assert pricing.compute_cost_usd(
        "claude-sonnet-5", cache_read_tokens=1_000_000) == pytest.approx(0.20)
    # Sonnet 5.6: a row of its own at Sonnet 5.5's rates (model page, read
    # 2026-12-22), or its cache reads would price at Sonnet 5's, double.
    assert "claude-sonnet-5-6" in pricing._RATES
    assert pricing.compute_cost_usd(
        "claude-sonnet-5-6", input_tokens=1_000_000, output_tokens=1_000_000,
        cache_read_tokens=1_000_000, cache_write_tokens=1_000_000,
    ) == pytest.approx(2 + 10 + 0.10 + 2.50)
    # Sonnet 4.x stays on the $3/$15 tier — the longest prefix must not be
    # "claude-sonnet-5" for a "claude-sonnet-4-6" id.
    assert pricing.rates_for("claude-sonnet-4-6").input == 3.0


def test_every_configured_model_prices_at_a_real_tier():
    """Every model id config can put on the wire resolves to its own rate —
    never the unknown-model fallback (a top-tier overestimate that would
    inflate the dashboard) and never $0."""
    models = {config.MODEL_HAIKU, config.MODEL_SONNET, config.MODEL_OPUS,
              config.MODEL_FABLE, config.MODEL_EDITORIAL, config.AUDIO_SCRIPT_MODEL}
    models |= {
        config._default_model_for_stage(stage)
        for stage in ("scoring", "assembly", "search")
    }
    # GPT-6 Luna via OpenRouter (the scouts + scoring).
    models.add(config.MODEL_LUNA)
    for model in models:
        r = pricing.rates_for(model, on=date(2026, 9, 2))
        assert r is not pricing._FALLBACK, model
        assert r.input > 0 and r.output > 0, model


def test_compute_cost_token_categories():
    # Opus tier: $5 in, $25 out, cache read 0.1x, cache write 1.25x.
    cost = pricing.compute_cost_usd(
        "claude-opus-4-8",
        input_tokens=1_000_000, output_tokens=1_000_000,
        cache_read_tokens=1_000_000, cache_write_tokens=1_000_000,
    )
    assert cost == pytest.approx(5 + 25 + 0.5 + 6.25)


def test_haiku55_long_context_card_prices_the_whole_call():
    # $0.10/$0.50 up to a 100K-token prompt; past it the WHOLE call moves to
    # $0.50/$2.50, and the prompt counts cache reads + writes, not just input.
    short = pricing.compute_cost_usd(
        "claude-haiku-5-5", input_tokens=100_000, output_tokens=1_000)
    assert short == pytest.approx((100_000 * 0.10 + 1_000 * 0.50) / 1e6)
    long = pricing.compute_cost_usd(
        "claude-haiku-5-5", input_tokens=100_001, output_tokens=1_000)
    assert long == pytest.approx((100_001 * 0.50 + 1_000 * 2.50) / 1e6)
    cached = pricing.compute_cost_usd(
        "claude-haiku-5-5", input_tokens=10_000, cache_read_tokens=95_000,
        cache_write_tokens=1_000, output_tokens=1_000)
    assert cached == pytest.approx(
        (10_000 * 0.50 + 95_000 * 0.05 + 1_000 * 0.625 + 1_000 * 2.50) / 1e6)
    # Haiku 4.5 and every other row have one card at any length.
    assert pricing.compute_cost_usd("claude-haiku-4-5", input_tokens=500_000) == \
        pytest.approx(0.5)


def test_compute_cost_batch_discount_spares_search_fee():
    # Batch halves tokens; the per-search fee is flat and NOT discounted.
    cost = pricing.compute_cost_usd(
        "claude-haiku-4-5", input_tokens=1_000_000, web_search_requests=3, batch=True,
    )
    assert cost == pytest.approx(0.5 + 3 * 0.01)


# --- provider recording -----------------------------------------------------


def _fake_resp(*, inp=100, out=50, cr=0, cw=0, searches=0, fetches=0):
    return SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=inp, output_tokens=out,
            cache_read_input_tokens=cr, cache_creation_input_tokens=cw,
            server_tool_use=SimpleNamespace(web_search_requests=searches,
                                            web_fetch_requests=fetches),
        )
    )


def _provider() -> ClaudeProvider:
    return ClaudeProvider(api_key="test-key")


def test_note_usage_records_and_drains():
    p = _provider()
    _usage_stage.set("scoring")
    p._note_usage(_fake_resp(inp=1000, out=200, searches=2, fetches=7),
                  model="claude-sonnet-5")
    p._note_usage(_fake_resp(), model="claude-haiku-4-5", batch=True)
    records = p.drain_usage()
    assert len(records) == 2 and p.drain_usage() == []
    first = records[0]
    assert first["stage"] == "scoring"
    assert first["model"] == "claude-sonnet-5"
    assert first["batch"] is False
    assert first["input_tokens"] == 1000
    assert first["web_search_requests"] == 2
    # Fetch counts are recorded (free — observability: "does the editor
    # actually read the articles?" is answerable from the ledger, 0023).
    assert first["web_fetch_requests"] == 7
    assert first["run_date"] == config.editorial_today()
    # Cost includes the two searches' flat fee.
    assert first["cost_usd"] > 2 * 0.01
    assert records[1]["batch"] is True


def test_note_usage_tolerates_missing_usage():
    p = _provider()
    p._note_usage(SimpleNamespace(), model="claude-haiku-4-5")  # no .usage
    p._note_usage(SimpleNamespace(usage=None), model="claude-haiku-4-5")
    assert p.drain_usage() == []


async def test_public_methods_label_and_reset_stage():
    """Each public method labels its wire calls via ``_stage`` — set on entry,
    RESET on exit. The reset half is what makes the ``stage="other"`` tripwire
    real: a bare set would leak the label into the task context, so a future
    unlabelled call path would inherit whichever stage ran before it instead of
    surfacing as an honest "other" row."""
    p = _provider()
    _usage_stage.set("other")
    observed: list[str] = []

    async def observe(*a, **k):
        observed.append(_usage_stage.get())
        return ""

    p._complete = observe  # the distillation's wire call
    await p.distill_editorial_notes(["keep it short"], window_days=14)
    assert observed == ["editorial_memo"]  # labelled DURING the call...
    assert _usage_stage.get() == "other"  # ...and reset after it returns

    # Early-exit paths reset too, and restore the CALLER's label, not "other".
    token = _usage_stage.set("assembly")
    await p.score_items([])  # empty input returns before any API call
    assert await p.search_web("q", None, max_uses=0) == []
    assert await p.extract_tips([]) == []
    assert _usage_stage.get() == "assembly"
    _usage_stage.reset(token)


def test_stage_label_map_pins_every_public_method():
    """The full method→label map, via the decorator's introspection hook — a
    typo'd or duplicated ``@_stage`` label (or a new public method landing
    undecorated) would ship as silently mis-attributed spend."""
    expected = {
        "score_items": "scoring",
        "assemble": "assembly",
        "search_web": "scout",
        "extract_tips": "tips",
        "extract_roundup_items": "roundups",
        "discover_author_contacts": "author_notes",
        "revise": "revise",
        "distill_editorial_notes": "editorial_memo",
        "explain_swing": "manifold",
        "write_checkin": "checkin",
        "audio_script": "audio_script",
        "read_funding_page": "funding_read",
        "find_funding_leads": "funding_scout",
        "read_post_media": "media_read",
    }
    got = {
        m: getattr(getattr(ClaudeProvider, m), "_usage_stage", None)
        for m in expected
    }
    assert got == expected


async def test_delegate_research_relabels_and_resets(monkeypatch):
    p = _provider()
    seen: list[str] = []

    async def fake_create(**kwargs):
        seen.append(_usage_stage.get())
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="findings")])

    monkeypatch.setattr(p, "_create_checked", fake_create)
    _usage_stage.set("assembly")
    await p._delegate_research("what happened?")
    # The researcher's own call is labelled research; the parent label returns.
    assert seen == ["research"]
    assert _usage_stage.get() == "assembly"


async def test_create_checked_records_every_attempt(monkeypatch):
    """The wire chokepoint: a refused primary AND its failover turn both get
    ledger rows, under the model that actually ran, with the caller's stage."""
    p = _provider()
    fallback = config.ASSEMBLY_FALLBACK_MODEL
    assert fallback != "claude-fable-5"  # or there'd be no failover to record
    models_called: list[str] = []

    async def fake_create(**kw):
        models_called.append(kw["model"])
        stop = "refusal" if kw["model"] == "claude-fable-5" else "end_turn"
        resp = _fake_resp(inp=500, out=10)
        resp.stop_reason = stop
        resp.container = None
        return resp

    monkeypatch.setattr(p.client.messages, "create", fake_create)
    _usage_stage.set("assembly")
    resp = await p._create_checked(
        model="claude-fable-5", messages=[{"role": "user", "content": "x"}]
    )
    assert resp.stop_reason == "end_turn"
    records = p.drain_usage()
    assert [r["model"] for r in records] == ["claude-fable-5", fallback] == models_called
    assert all(r["stage"] == "assembly" and r["batch"] is False for r in records)


async def test_run_batch_records_with_mapped_model(monkeypatch):
    """The batch chokepoint: per-entry usage recorded batch=True, with the
    model mapped back from the submitted request — including refused entries
    (their tokens were still billed)."""
    p = _provider()

    def entry(cid, stop="end_turn"):
        return SimpleNamespace(
            custom_id=cid,
            result=SimpleNamespace(
                type="succeeded",
                message=SimpleNamespace(
                    stop_reason=stop,
                    content=[SimpleNamespace(type="text", text="[]")],
                    usage=_fake_resp().usage,
                ),
            ),
        )

    entries = [entry("score-0"), entry("score-1", stop="refusal")]

    class _FakeBatches:
        async def create(self, requests):
            return SimpleNamespace(id="b1")

        async def retrieve(self, batch_id):
            return SimpleNamespace(processing_status="ended")

        async def results(self, message_batch_id):
            async def gen():
                for e in entries:
                    yield e
            return gen()

    monkeypatch.setattr(p.client.messages, "batches", _FakeBatches(), raising=False)
    _usage_stage.set("scoring")
    texts = await p._run_batch([
        p._batch_request("score-0", "claude-sonnet-5", "sys", "user"),
        p._batch_request("score-1", "claude-sonnet-5", "sys", "user"),
    ])
    from ai_news.llm import provider as provider_mod

    # refusal → the _BATCH_REFUSED marker (the caller retries it synchronously)
    assert texts["score-0"] == "[]"
    assert texts["score-1"] is provider_mod._BATCH_REFUSED
    records = p.drain_usage()
    assert len(records) == 2
    assert all(
        r["batch"] is True and r["model"] == "claude-sonnet-5" and r["stage"] == "scoring"
        for r in records
    )


def test_dated_legacy_opus4_full_id_prices_at_legacy_tier():
    # claude-opus-4-20250514 must NOT fall into the $5 opus-4.5+ tier.
    assert pricing.rates_for("claude-opus-4-20250514").input == 15.0
    assert pricing.rates_for("claude-opus-4-5-20251101").input == 5.0


# --- flush to DB ------------------------------------------------------------


class _LedgerProvider:
    """Duck-typed provider with a pre-loaded ledger."""

    def __init__(self, records):
        self._records = list(records)

    def drain_usage(self):
        out, self._records = self._records, []
        return out


def _record(**over):
    base = dict(
        run_date=date(2026, 7, 29), stage="scoring", model="claude-sonnet-5",
        batch=True, input_tokens=1000, output_tokens=100, cache_read_tokens=0,
        cache_write_tokens=0, web_search_requests=0, cost_usd=0.0035,
    )
    base.update(over)
    return base


async def test_flush_llm_usage_persists_rows(session):
    n = await flush_llm_usage(session, _LedgerProvider([_record(), _record(stage="scout")]))
    assert n == 2
    await session.commit()
    from sqlalchemy import select

    rows = (await session.execute(select(LlmUsage))).scalars().all()
    assert {r.stage for r in rows} == {"scoring", "scout"}


async def test_flush_llm_usage_stub_provider_is_noop(session):
    assert await flush_llm_usage(session, StubProvider()) == 0


async def test_flush_llm_usage_bad_row_never_raises(session):
    n = await flush_llm_usage(session, _LedgerProvider([{"nonsense": True}]))
    assert n == 0
    # The session survives (SAVEPOINT rollback) — a follow-up write works.
    assert await flush_llm_usage(session, _LedgerProvider([_record()])) == 1


# --- flush wiring in the pipeline -------------------------------------------


class _LedgerStub(StubProvider):
    """StubProvider plus a pre-loaded cost ledger, standing in for a live
    provider that already spent tokens."""

    def __init__(self, records):
        super().__init__()
        self._records = list(records)

    def drain_usage(self):
        out, self._records = self._records, []
        return out


async def test_run_flushes_usage_even_when_a_stage_raises(session, monkeypatch):
    """The end-of-run flush lives in a ``finally``: a stage blowing up mid-run
    (the 0/N-broadcast / failed-assembly mornings) must still land the spend."""
    from sqlalchemy import select

    from ai_news.pipeline import run as run_mod

    async def no_ingest(_session):
        return []

    async def boom(*a, **k):
        raise RuntimeError("assembly exploded")

    monkeypatch.setattr(run_mod, "ingest", no_ingest)
    monkeypatch.setattr(run_mod, "assemble_issue", boom)
    prov = _LedgerStub([_record()])
    with pytest.raises(RuntimeError, match="assembly exploded"):
        await run_mod.run_daily(session, provider=prov, dry_run=True)
    await session.commit()
    rows = (await session.execute(select(LlmUsage))).scalars().all()
    assert len(rows) == 1  # the run failed; its recorded spend did not


async def test_run_failure_flush_on_own_session_rolls_back_then_commits(
    session, monkeypatch
):
    """The PRODUCTION path: every real entry point calls run_daily() with no
    session, so ``commit_between=True`` — on failure the ``finally`` must roll
    back the failed stage's partial writes, then land the flush in a fresh
    transaction and commit it itself (the test above covers the caller-session
    path, where neither branch runs)."""
    from sqlalchemy import select

    from ai_news.models import Item, ItemStatus
    from ai_news.pipeline import run as run_mod

    async def no_ingest(_session):
        return []

    async def boom(sess, *a, **k):
        # Partial mid-transaction work a failed stage leaves behind: the
        # rollback branch must discard it — it must never ride the ledger's
        # commit into the DB.
        sess.add(Item(url="http://poisoned/1", title="half-written",
                      status=ItemStatus.NEW))
        await sess.flush()
        raise RuntimeError("assembly exploded")

    monkeypatch.setattr(run_mod, "ingest", no_ingest)
    monkeypatch.setattr(run_mod, "assemble_issue", boom)
    prov = _LedgerStub([_record()])
    with pytest.raises(RuntimeError, match="assembly exploded"):
        await run_mod._run_with_session(
            session, provider=prov, send=False, dry_run=True, preview=False,
            run_date=None, commit_between=True,
        )
    # No manual commit here: the finally's own commit must have persisted the
    # ledger row. Roll back first so the read can't see uncommitted leftovers.
    await session.rollback()
    rows = (await session.execute(select(LlmUsage))).scalars().all()
    assert len(rows) == 1
    items = (await session.execute(select(Item))).scalars().all()
    assert items == []  # the failed stage's partial write was rolled back


async def test_finalize_flushes_revise_spend(session):
    """finalize_issue records the revise pass's spend on a real send morning."""
    from sqlalchemy import select

    from ai_news.models import (
        Issue, IssueStatus, Item, ItemStatus, ReviewComment,
        Subscriber, SubscriberStatus,
    )
    from ai_news.pipeline.review import finalize_issue

    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.IN_REVIEW,
                  subject="AI News — test", item_count=2)
    session.add(issue)
    await session.flush()
    for i in range(2):
        session.add(Item(url=f"http://e/{i}", title=f"Item {i}", blurb="B",
                         relevance_score=90 - i, status=ItemStatus.INCLUDED,
                         issue_id=issue.id, position=i, categories={}))
    session.add(ReviewComment(issue_id=issue.id, body="remove item 2", processed=False))
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()

    class _FakeMailgun:
        async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
            return {"id": "fake"}

    prov = _LedgerStub([_record(stage="revise", batch=False)])
    sent = await finalize_issue(
        session, issue, provider=prov, client=_FakeMailgun(), force=True
    )
    assert sent == 1  # revise applied, digest sent
    rows = (await session.execute(select(LlmUsage))).scalars().all()
    assert [r.stage for r in rows] == ["revise"]


# --- /admin/api/costs aggregation -------------------------------------------


async def test_costs_endpoint_aggregates(session):
    today = config.editorial_today()
    session.add_all([
        LlmUsage(**_record(run_date=today, stage="scoring", cost_usd=1.0)),
        LlmUsage(**_record(run_date=today, stage="assembly", cost_usd=1.5,
                           web_search_requests=4, model="claude-fable-5", batch=False,
                           cache_write_tokens=215_000, cache_read_tokens=400_000)),
        # An Opus failover segment inside the same stage — the per-model split
        # must separate its dollars from the primary model's.
        LlmUsage(**_record(run_date=today, stage="assembly", cost_usd=0.5,
                           model="claude-opus-4-8", batch=False,
                           cache_write_tokens=5_000, cache_read_tokens=30_000)),
        LlmUsage(**_record(run_date=today - timedelta(days=10), stage="scoring", cost_usd=5.0)),
        # Outside the 30-day window entirely.
        LlmUsage(**_record(run_date=today - timedelta(days=40), stage="scoring", cost_usd=99.0)),
    ])
    await session.flush()

    body = await admin.costs(days=30, _=None, session=session)
    assert body["window_days"] == 30
    assert body["period"]["today"] == pytest.approx(3.0)
    assert body["period"]["last_7_days"] == pytest.approx(3.0)
    assert body["period"]["last_30_days"] == pytest.approx(8.0)
    assert body["totals"]["cost_usd"] == pytest.approx(8.0)
    assert body["totals"]["calls"] == 4
    by_stage = {s["stage"]: s for s in body["by_stage"]}
    assert by_stage["scoring"]["cost_usd"] == pytest.approx(6.0)
    assert by_stage["assembly"]["web_search_requests"] == 4
    assert by_stage["assembly"]["models"] == ["claude-fable-5", "claude-opus-4-8"]
    # Per-model dollar split, costliest first — inside the stage...
    assert by_stage["assembly"]["by_model"] == [
        {"model": "claude-fable-5", "cost_usd": 1.5, "calls": 1},
        {"model": "claude-opus-4-8", "cost_usd": 0.5, "calls": 1},
    ]
    # ...and across the window. Top-level by_model entries carry the FULL
    # counter set (unlike the per-stage split, which is cost/calls only).
    by_model = {m["model"]: m for m in body["by_model"]}
    assert by_model["claude-sonnet-5"]["cost_usd"] == pytest.approx(6.0)
    assert by_model["claude-sonnet-5"]["calls"] == 2
    assert by_model["claude-sonnet-5"]["input_tokens"] == 2000
    assert by_model["claude-opus-4-8"]["cost_usd"] == pytest.approx(0.5)
    assert body["by_model"][0]["model"] == "claude-sonnet-5"
    # Costliest stage first.
    assert body["by_stage"][0]["stage"] == "scoring"
    series = body["series"]
    assert len(series) == 30
    assert series[-1]["date"] == today.isoformat()
    assert series[-1]["cost_usd"] == pytest.approx(3.0)
    # Each day says which stages its dollars went to, costliest first: the
    # window's by_stage can't say which stage made one day dear (the weekly
    # spend review could not place 2026-12-11's $38.76 from the window alone).
    # Each row carries the day's cache writes and reads for the stage too: on
    # 2026-12-18 assembly cost $20.97 over four calls, $16.49 of it not
    # output, and dollars, calls and output could not say whether the prompt
    # was written again or only read more.
    assert series[-1]["by_stage"] == [
        {"stage": "assembly", "cost_usd": 2.0, "calls": 2, "output_tokens": 200,
         "cache_write_tokens": 220_000, "cache_read_tokens": 430_000},
        {"stage": "scoring", "cost_usd": 1.0, "calls": 1, "output_tokens": 100,
         "cache_write_tokens": 0, "cache_read_tokens": 0},
    ]
    assert series[-11]["by_stage"] == [
        {"stage": "scoring", "cost_usd": 5.0, "calls": 1, "output_tokens": 100,
         "cache_write_tokens": 0, "cache_read_tokens": 0},
    ]
    # The days' cache counts add up to the window's, like their dollars.
    for key in ("cache_write_tokens", "cache_read_tokens"):
        assert sum(
            row[key] for d in series for row in d["by_stage"]
        ) == body["totals"][key]
    # A day with no spend has an empty list, and the days add up to the window.
    assert series[-2] == {
        "date": (today - timedelta(days=1)).isoformat(), "cost_usd": 0.0, "by_stage": [],
    }
    assert sum(
        row["cost_usd"] for d in series for row in d["by_stage"]
    ) == pytest.approx(body["totals"]["cost_usd"])

    # A narrow window shrinks the breakdown but must NOT shrink the period
    # keys — last_30_days stays complete even at ?days=7.
    week = await admin.costs(days=7, _=None, session=session)
    assert week["totals"]["cost_usd"] == pytest.approx(3.0)  # windowed
    assert len(week["series"]) == 7
    assert week["period"]["last_30_days"] == pytest.approx(8.0)  # still complete


def test_costs_endpoint_http_empty(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    r = client.get("/admin/api/costs", headers={"X-Admin-Token": "secret"})
    assert r.status_code == 200
    body = r.json()
    assert body["totals"]["cost_usd"] == 0
    assert body["by_stage"] == []
    assert body["by_model"] == []
    assert len(body["series"]) == body["window_days"] == 30
    # And it's token-gated like every admin endpoint.
    assert client.get("/admin/api/costs").status_code == 401


async def test_each_stage_commit_carries_the_ledger(session, monkeypatch):
    """OPS-6: the ledger was flushed only at the end of a run, so a run
    killed mid-way (OOM, a unit timeout, a restart) lost every stage's
    recorded spend. Each stage commit now flushes it."""
    from sqlalchemy import select

    from ai_news.pipeline import run as run_mod

    prov = _LedgerStub([])
    seen_at_assembly: dict = {}

    async def no_ingest(_session):
        return []

    async def scoring_spends(sess, provider):
        provider._records.append(_record(stage="scoring"))
        return []

    class _Killed(BaseException):
        pass

    async def assembly_sees_it_flushed(sess, *a, **k):
        seen_at_assembly["ledger"] = list(prov._records)
        seen_at_assembly["rows"] = (await sess.execute(select(LlmUsage.stage))).scalars().all()
        raise _Killed()

    monkeypatch.setattr(run_mod, "ingest", no_ingest)
    monkeypatch.setattr(run_mod, "score_new_items", scoring_spends)
    monkeypatch.setattr(run_mod, "assemble_issue", assembly_sees_it_flushed)
    with pytest.raises(_Killed):
        await run_mod._run_with_session(
            session, provider=prov, send=False, dry_run=True, preview=False,
            run_date=None, commit_between=True,
        )
    assert seen_at_assembly["ledger"] == []
    assert seen_at_assembly["rows"] == ["scoring"]


async def test_a_finalize_that_raises_still_records_its_spend(engine, session):
    """OPS-6: an exception escaping the revise skipped finalize_issue's ledger
    flush, and the spend died with the process. The cron path (no session)
    rolls the failed pass back and commits the ledger on its own."""
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import select

    from ai_news.models import Issue, IssueStatus, Item, ItemStatus, ReviewComment
    from ai_news.pipeline.review import finalize_due_reviews

    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.IN_REVIEW,
                  subject="AI News — test", item_count=1,
                  review_sent_at=datetime.now(timezone.utc) - timedelta(hours=2))
    session.add(issue)
    await session.flush()
    session.add(Item(url="http://e/0", title="Item 0", blurb="B", relevance_score=90,
                     status=ItemStatus.INCLUDED, issue_id=issue.id, position=0,
                     categories={}))
    session.add(ReviewComment(issue_id=issue.id, body="remove item 1"))
    await session.commit()

    class _DiesMidRevise(_LedgerStub):
        async def revise(self, data, *, toolkit=None):
            self._records.append(_record(stage="revise", batch=False))
            raise RuntimeError("account rejected mid-revise")

    with pytest.raises(RuntimeError, match="mid-revise"):
        await finalize_due_reviews(provider=_DiesMidRevise([]), force=True)
    await session.rollback()
    rows = (await session.execute(select(LlmUsage))).scalars().all()
    assert [r.stage for r in rows] == ["revise"]
