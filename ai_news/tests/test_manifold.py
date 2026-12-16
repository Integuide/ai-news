"""Tests for the Manifold market-swing monitor (component 11).

All offline: a fake client stands in for the Manifold API and the stub LLM
provider does the (rule-based) swing explanation. Covers the client parsers,
the pure swing-detection maths, the daily tracker (discovery → poll → detect →
explain → emit), and the featured-market trends surface.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from ai_news import config
from ai_news.llm.provider import StubProvider
from ai_news.manifold import track_manifold
from ai_news.manifold.client import (
    CommentData,
    MarketData,
    _bucket_value,
    comment_plaintext,
    numeric_expected_value,
    numeric_range_span,
    parse_comment,
    parse_market,
)
from ai_news.manifold.detect import (
    SwingDelta,
    detect_milestones,
    detect_numeric_swing,
    detect_swings,
    format_estimate,
)
from ai_news.manifold.explain import investigate_swing
from ai_news.manifold.tracker import MANIFOLD_SOURCE_KEY
from ai_news.models import (
    Item,
    ItemStatus,
    ManifoldMarket,
    ManifoldOutcome,
    ManifoldSnapshot,
    ManifoldSwing,
    Source,
    Subscriber,
)
from sqlalchemy import select


# --- Fakes / builders -------------------------------------------------------


class FakeManifoldClient:
    """A stand-in for ManifoldClient with the same async surface."""

    def __init__(self, *, search=None, full=None, comments=None):
        self._search = search or []
        self._full = full or {}
        self._comments = comments or {}
        self.search_calls = 0
        self.search_kwargs: list[dict] = []
        self.market_calls = 0

    async def search_markets(self, **kwargs):
        self.search_calls += 1
        self.search_kwargs.append(kwargs)
        return list(self._search)

    async def get_market(self, market_id):
        self.market_calls += 1
        return self._full.get(market_id)

    async def get_comments(self, contract_id, *, limit=10):
        return list(self._comments.get(contract_id, []))


def market(market_id, question, *, prob=None, answers=None, vol=10000,
           bettors=200, mc=False, resolved=False, resolution=None, url=None,
           close_time=None, outcome=None, sto=False, expected_value=None):
    return MarketData(
        id=market_id,
        question=question,
        url=url or f"https://manifold.markets/u/{market_id}",
        outcome_type=outcome or ("MULTIPLE_CHOICE" if mc else "BINARY"),
        slug=market_id,
        probability=prob,
        answers=answers or [],
        group_slugs=["ai"],
        volume=vol,
        unique_bettor_count=bettors,
        is_resolved=resolved,
        resolution=resolution,
        close_time=close_time,
        should_answers_sum_to_one=sto,
        expected_value=expected_value,
    )


def ans(aid, text, prob):
    return {"id": aid, "text": text, "probability": prob}


@pytest.fixture(autouse=True)
def _manifold_on(monkeypatch):
    """Re-enable Manifold for these tests (conftest disables it suite-wide)."""
    monkeypatch.setattr(config, "MANIFOLD_ENABLED", True, raising=False)


# --- Client parsers ---------------------------------------------------------


def test_parse_market_binary():
    raw = {
        "id": "abc", "question": "Will X happen?", "url": "https://manifold.markets/u/x",
        "outcomeType": "BINARY", "probability": 0.42, "volume": 12345.6,
        "uniqueBettorCount": 88, "isResolved": False, "groupSlugs": ["ai", "tech"],
        "closeTime": 1830412740000,
    }
    m = parse_market(raw)
    assert m.id == "abc" and m.probability == 0.42
    assert m.outcome_type == "BINARY" and not m.is_multiple_choice
    assert m.volume == 12345.6 and m.unique_bettor_count == 88
    assert m.group_slugs == ["ai", "tech"]
    assert m.close_time.year == 2028  # ms epoch parsed


def test_parse_market_multiple_choice():
    raw = {
        "id": "mc1", "question": "Which lab?", "url": "u", "outcomeType": "MULTIPLE_CHOICE",
        "answers": [
            {"id": "a1", "text": "OpenAI", "probability": 0.4},
            {"id": "a2", "text": "Anthropic", "probability": 0.35},
            {"id": "bad"},  # no probability — still parsed, prob None
        ],
    }
    m = parse_market(raw)
    assert m.is_multiple_choice
    assert len(m.answers) == 3
    assert m.answers[0] == {"id": "a1", "text": "OpenAI", "probability": 0.4}
    assert m.answers[2]["probability"] is None


def test_parse_market_rejects_incomplete():
    assert parse_market({"question": "no id"}) is None
    assert parse_market({"id": "x"}) is None  # no question
    assert parse_market("not a dict") is None


def test_comment_plaintext_flattens_tiptap():
    content = {
        "type": "doc",
        "content": [
            {"type": "paragraph", "content": [
                {"type": "mention", "attrs": {"label": "traders"}},
                {"text": " they've migrated to ", "type": "text"},
                {"text": "the new leaderboard", "type": "text"},
            ]},
        ],
    }
    assert comment_plaintext(content) == "they've migrated to the new leaderboard"
    assert comment_plaintext("plain string") == "plain string"
    assert comment_plaintext(None) == ""


def test_parse_comment_skips_empty():
    assert parse_comment({"content": {"type": "doc", "content": []}}) is None
    c = parse_comment({"content": "hi there", "userName": "Bob", "likes": 3,
                       "createdTime": 1780275989200})
    assert c.text == "hi there" and c.author == "Bob" and c.likes == 3


# --- Numeric market parsing -------------------------------------------------


def test_bucket_value_parses_labels():
    assert _bucket_value("2024-2025") == 2024.5  # range → midpoint
    assert _bucket_value("2026") == 2026.0  # single number
    assert _bucket_value("2050+") == 2050.0
    assert _bucket_value("1,000-2,000") == 1500.0  # thousands separators
    assert _bucket_value("10k-20k") == 15000.0  # magnitude suffixes (k/M/B/T)
    assert _bucket_value("$1M") == 1_000_000.0  # so $1M sorts above $900k, not below
    assert _bucket_value("no number here") is None
    assert _bucket_value("") is None


def test_bucket_value_parses_calendar_labels():
    """Date-style labels must come out year-scale: the plain-number midpoint
    read "Before Jan 1, 2027" as midpoint(1, 2027) = 1014 — and a market full
    of such labels parses 100% of its mass into confidently-wrong values that
    sail past the ≥60%-parsed guard, emitting nonsense 'expected value moved
    from 1017 to 1219' digest items."""
    assert _bucket_value("Before Jan 1, 2027") == pytest.approx(2027.0)
    assert _bucket_value("Jan 1, 2027 - Jun 30, 2027") == pytest.approx(2027.0 + (0 + 5 / 12) / 2)
    assert _bucket_value("Mar 14, 2031") == pytest.approx(2031 + 2 / 12)
    assert _bucket_value("After Dec 31, 2031") == pytest.approx(2031 + 11 / 12)
    assert _bucket_value("Q1 2025") == pytest.approx(2025.0)
    assert _bucket_value("Q3 2025") == pytest.approx(2025.5)
    # Half-year buckets are a real shape on AI-timeline markets.
    assert _bucket_value("H1 2026") == pytest.approx(2026.0)
    assert _bucket_value("H2 2026") == pytest.approx(2026.5)
    # Counts that merely *contain* a year-like number stay on the number path.
    assert _bucket_value("2000-3000") == 2500.0
    # Month-PREFIX words must not drag a label onto the calendar path:
    # "Maybe" (may), "Market" (mar), "Novel" (nov), "Decade" (dec)…
    assert _bucket_value("Maybe 2030") == pytest.approx(2030.0)
    assert _bucket_value("Market reaches 2000-3000") == 2500.0
    assert _bucket_value("Novel exploits: 1000-2000") == 1500.0
    # …while real month names (full or abbreviated) do engage it.
    assert _bucket_value("May 2030") == pytest.approx(2030 + 4 / 12)
    assert _bucket_value("December 2030") == pytest.approx(2030 + 11 / 12)
    # "may" the English verb sits a clause away from the year — the proximity
    # cap keeps it off the calendar path (real date labels abut the year).
    assert _bucket_value("AGI may arrive by 2030") == pytest.approx(2030.0)
    assert _bucket_value("May happen before 2030") == pytest.approx(2030.0)
    # Manifold's native DATE buckets put the quarter AFTER the year ("2025 Q3").
    # The plain-number path read that as midpoint(2025, 3) = 1014 — and because
    # those garbage values come out non-monotonic, the order guard rejected the
    # whole market: live "When will Anthropic IPO?" logged "no usable odds"
    # daily and was never tracked.
    assert _bucket_value("2025 Q3") == pytest.approx(2025.5)
    assert _bucket_value("2026 Q1") == pytest.approx(2026.0)
    assert _bucket_value("2026 H2") == pytest.approx(2026.5)
    assert _bucket_value("2030 May") == pytest.approx(2030 + 4 / 12)
    # Range labels pair each year with ITS OWN quarter, whichever side it sits
    # on — the second year must not steal the first year's trailing token.
    assert _bucket_value("2026 Q4 - 2027 Q1") == pytest.approx((2026.75 + 2027.0) / 2)


def test_numeric_expected_value_year_first_quarter_buckets():
    """Regression: the live 'When will Anthropic IPO?' DATE market (buckets
    '2025 Q3' … '2029 or later or not at all') parsed to garbage and was
    skipped as 'no usable odds' every single day."""
    buckets = [
        {"id": "b1", "text": "2025 Q3", "probability": 0.0009},
        {"id": "b2", "text": "2025 Q4", "probability": 0.0011},
        {"id": "b3", "text": "2026 Q1", "probability": 0.0032},
        {"id": "b4", "text": "2026 Q2", "probability": 0.0067},
        {"id": "b5", "text": "2026 Q3", "probability": 0.0771},
        {"id": "b6", "text": "2026 Q4", "probability": 0.6026},
        {"id": "b7", "text": "2027 Q1", "probability": 0.22},
        {"id": "b8", "text": "2027 Q2", "probability": 0.0373},
        {"id": "b9", "text": "2027 Q3", "probability": 0.0105},
        {"id": "b10", "text": "2027 Q4", "probability": 0.0057},
        {"id": "b11", "text": "2028", "probability": 0.0097},
        {"id": "b12", "text": "2029 or later or not at all", "probability": 0.0253},
    ]
    ev = numeric_expected_value(buckets)
    assert ev is not None and 2026.5 < ev < 2027.5  # mass centred on 2026 Q4
    span = numeric_range_span(buckets)
    assert span is not None and span == pytest.approx(2029 - 2025.5)


def test_numeric_expected_value_date_market_is_year_scale():
    buckets = [
        {"id": "b1", "text": "Before Jan 1, 2027", "probability": 0.3},
        {"id": "b2", "text": "Jan 1, 2027 - Jun 30, 2027", "probability": 0.4},
        {"id": "b3", "text": "Jul 1, 2027 - Dec 31, 2027", "probability": 0.2},
        {"id": "b4", "text": "After Dec 31, 2031", "probability": 0.1},
    ]
    ev = numeric_expected_value(buckets)
    assert ev is not None and 2026.5 < ev < 2028.5  # year-scale, not ~1014
    span = numeric_range_span(buckets)
    assert span is not None and span > 3  # 2027.0 … 2031.9, not a garbage 15.0


def test_numeric_expected_value_rejects_out_of_order_parses():
    """Manifold buckets are ordered ascending; a shuffled parse means we
    mis-read the labels — skip the market rather than track garbage."""
    buckets = [
        {"id": "b1", "text": "2030", "probability": 0.5},
        {"id": "b2", "text": "2025", "probability": 0.5},
    ]
    assert numeric_expected_value(buckets) is None


def test_numeric_expected_value_and_span():
    buckets = [
        {"id": "b1", "text": "2024-2026", "probability": 0.25},  # mid 2025
        {"id": "b2", "text": "2026-2028", "probability": 0.50},  # mid 2027
        {"id": "b3", "text": "2028-2030", "probability": 0.25},  # mid 2029
    ]
    # Σ p·mid = .25*2025 + .5*2027 + .25*2029 = 2027.0
    assert numeric_expected_value(buckets) == pytest.approx(2027.0)
    assert numeric_range_span(buckets) == pytest.approx(4.0)  # 2029 − 2025


def test_numeric_expected_value_none_when_unparseable():
    # Most of the probability mass is on label-less buckets → can't trust an EV.
    buckets = [
        {"id": "b1", "text": "soon", "probability": 0.7},
        {"id": "b2", "text": "2030", "probability": 0.3},
    ]
    assert numeric_expected_value(buckets) is None


def test_parse_market_numeric():
    raw = {
        "id": "n1", "question": "AGI when?", "url": "u", "outcomeType": "NUMBER",
        "shouldAnswersSumToOne": True,
        "answers": [
            {"id": "b1", "text": "2026-2028", "probability": 0.6},
            {"id": "b2", "text": "2028-2030", "probability": 0.4},
        ],
    }
    m = parse_market(raw)
    assert m.is_numeric and m.outcome_type == "NUMBER"
    assert m.should_answers_sum_to_one is True
    assert m.expected_value == pytest.approx(0.6 * 2027 + 0.4 * 2029)  # 2027.8


# --- Swing detection (pure) -------------------------------------------------


def test_detect_binary_swing_above_threshold():
    swings = detect_swings({None: 0.30}, {None: 0.47}, threshold=0.10)
    assert len(swings) == 1
    s = swings[0]
    assert s.answer_id is None
    assert s.prob_before == 0.30 and s.prob_after == 0.47
    assert s.direction == "rose" and s.points == 17
    assert round(s.magnitude, 2) == 0.17


def test_detect_threshold_is_inclusive():
    # exactly at threshold counts; just under does not
    assert detect_swings({None: 0.30}, {None: 0.40}, threshold=0.10)
    assert not detect_swings({None: 0.30}, {None: 0.399}, threshold=0.10)


def test_detect_multiple_choice_per_answer():
    prev = {"a1": 0.40, "a2": 0.35, "a3": 0.25}
    curr = {"a1": 0.58, "a2": 0.32, "a3": 0.10}  # a1 +18, a2 -3 (skip), a3 -15
    swings = detect_swings(
        prev, curr, threshold=0.10,
        answer_text_by_id={"a1": "OpenAI", "a2": "Anthropic", "a3": "Google"},
    )
    assert [s.answer_text for s in swings] == ["OpenAI", "Google"]  # ordered by magnitude
    assert swings[0].direction == "rose" and swings[1].direction == "fell"


def test_detect_skips_answers_without_prior_reading():
    # a new answer (only in curr) can't have a measurable move
    swings = detect_swings({"a1": 0.4}, {"a1": 0.4, "a2": 0.9}, threshold=0.10)
    assert swings == []


def test_swing_delta_properties():
    s = SwingDelta(answer_id=None, answer_text=None, prob_before=0.6, prob_after=0.4)
    assert s.delta == pytest.approx(-0.2)
    assert s.magnitude == pytest.approx(0.2)
    assert s.direction == "fell" and s.points == 20


def test_numeric_swing_normalised_by_range_not_value():
    # A 4-year move on a 25-year range is 16% of the range — flagged at threshold
    # 0.10 — even though it's only ~0.2% of the absolute value (2034).
    s = detect_numeric_swing(2034.0, 2030.0, span=25.0, threshold=0.10)
    assert s is not None and s.kind == "numeric"
    assert s.value_before == 2034.0 and s.value_after == 2030.0
    assert s.direction == "fell" and s.magnitude == pytest.approx(0.16)
    assert s.points == 16
    # A 2-year move is only 8% of the range — below the bar.
    assert detect_numeric_swing(2034.0, 2032.0, span=25.0, threshold=0.10) is None
    # No usable range → no swing (can't normalise).
    assert detect_numeric_swing(2034.0, 2000.0, span=None, threshold=0.10) is None


def test_detect_new_entrant_flagged_only_when_threshold_set():
    prev = {"a1": 0.50}
    curr = {"a1": 0.50, "a2": 0.40}  # a2 is brand new at 40%
    # default (no entrant threshold) → unchanged: a new answer is skipped
    assert detect_swings(prev, curr, threshold=0.10) == []
    # with a threshold, a high-entering newcomer is itself flagged
    swings = detect_swings(
        prev, curr, threshold=0.10, new_entrant_threshold=0.25,
        answer_text_by_id={"a2": "DeepSeek"},
    )
    assert len(swings) == 1
    assert swings[0].is_new_entrant and swings[0].answer_text == "DeepSeek"
    assert swings[0].prob_after == 0.40
    # a newcomer entering *below* the bar is not (avoids noise from minor options)
    assert detect_swings(
        {"a1": 0.5}, {"a1": 0.5, "a2": 0.05}, threshold=0.10, new_entrant_threshold=0.25
    ) == []


def test_detect_suppresses_renormalisation_in_sum_to_one_market():
    # Day-1 three answers sum to 1; day-2 a 4th enters at 40% and the rest are
    # mechanically rescaled by ~0.6. Those drops are pure arithmetic — suppress them.
    prev = {"a1": 0.40, "a2": 0.35, "a3": 0.25}
    curr = {"a1": 0.27, "a2": 0.20, "a3": 0.13, "a4": 0.40}
    swings = detect_swings(
        prev, curr, threshold=0.10, sum_to_one=True, new_entrant_threshold=0.25,
        answer_text_by_id={"a1": "OpenAI", "a2": "Anthropic", "a3": "Google", "a4": "DeepSeek"},
    )
    # Only the new entrant is surfaced; no spurious 'fell' swings from renormalisation.
    assert len(swings) == 1
    assert swings[0].is_new_entrant and swings[0].answer_text == "DeepSeek"
    # Without sum-to-one handling, all three apparent drops would fire.
    naive = detect_swings(prev, curr, threshold=0.10)
    assert {s.answer_id for s in naive} == {"a1", "a2", "a3"}


def test_renorm_suppression_is_targeted_not_blanket():
    # A new answer enters at 40% (survivor mass 1.0 → 0.6, so dilution baseline 30%
    # each), but a *genuine* shift also moved support from a2 to a1. Both real moves
    # clear the renormalised baseline and surface — suppression isn't a blanket mute.
    prev = {"a1": 0.50, "a2": 0.50}
    curr = {"a1": 0.42, "a2": 0.18, "a3": 0.40}  # vs 30% baseline: +12 / −12
    swings = {s.answer_id: s for s in detect_swings(
        prev, curr, threshold=0.10, sum_to_one=True, new_entrant_threshold=0.25)}
    assert set(swings) == {"a1", "a2", "a3"}  # both genuine moves + the entrant
    # Reported against the renormalised baseline, so direction/size match the move
    # that fired (a1 ROSE vs its 30% diluted share, not "fell" from its raw 50%).
    assert swings["a1"].direction == "rose" and swings["a1"].points == 12
    assert swings["a1"].prob_before == pytest.approx(0.30)
    assert swings["a2"].direction == "fell" and swings["a2"].points == 12
    # The naive (renorm-blind) detector misses a1 entirely (its raw move is only 8pts).
    naive = {s.answer_id for s in detect_swings(prev, curr, threshold=0.10)}
    assert naive == {"a2"}


def test_renorm_suppressed_when_answer_removed():
    # a3 resolves away; the survivors mechanically scale UP (0.30/0.70 ≈ 0.43).
    # That's pure arithmetic, not a "rose" swing — suppress it (survivor-mass ratio
    # handles removals, which a one-sided "1 − new_mass" correction would miss).
    prev = {"a1": 0.30, "a2": 0.30, "a3": 0.40}
    curr = {"a1": 0.43, "a2": 0.43}
    assert detect_swings(prev, curr, threshold=0.10, sum_to_one=True) == []
    # The naive detector would flag both as spurious +13pt rises.
    assert {s.answer_id for s in detect_swings(prev, curr, threshold=0.10)} == {"a1", "a2"}


def test_renorm_robust_when_probabilities_exceed_one():
    # `shouldAnswersSumToOne` is only metadata; polled probabilities aren't guaranteed
    # to sum to ≤1. A newcomer at 100% with unchanged survivors must NOT fire phantom
    # zero-point swings (the survivor-mass ratio, not 1 − new_mass which would go ≤0).
    prev = {"a1": 0.50, "a2": 0.50}
    curr = {"a1": 0.50, "a2": 0.50, "a3": 1.0}
    swings = detect_swings(prev, curr, threshold=0.10, sum_to_one=True,
                           new_entrant_threshold=0.25)
    assert {s.answer_id for s in swings} == {"a3"}  # only the entrant
    assert all(s.points > 0 for s in swings)  # no bogus 0-point swings


def test_format_estimate():
    assert format_estimate(2031.0) == "2031"  # near-integer → int
    assert format_estimate(2034.5) == "2034.5"
    assert format_estimate(None) == "?"


def test_detect_milestones_first_crossing():
    # binary crosses ≥0.90 from below → high milestone
    high = detect_milestones({None: 0.85}, {None: 0.92}, high=0.90, low=0.10)
    assert len(high) == 1 and high[0].milestone == "high" and high[0].prob_after == 0.92
    # crosses ≤0.10 from above → low milestone
    low = detect_milestones({None: 0.20}, {None: 0.07}, high=0.90, low=0.10)
    assert len(low) == 1 and low[0].milestone == "low"
    # already in the band (no transition) → nothing
    assert detect_milestones({None: 0.95}, {None: 0.97}, high=0.90, low=0.10) == []
    # no prior reading for the key → can't call it a crossing
    assert detect_milestones({}, {None: 0.95}, high=0.90, low=0.10) == []
    # the high side disabled → no high crossing reported
    assert detect_milestones({None: 0.85}, {None: 0.92}, high=None, low=0.10) == []


def test_detect_milestones_multiple_choice_answer():
    crossings = detect_milestones(
        {"a1": 0.80, "a2": 0.20}, {"a1": 0.91, "a2": 0.09},
        high=0.90, low=0.10, answer_text_by_id={"a1": "OpenAI", "a2": "Anthropic"},
    )
    assert {c.answer_text: c.milestone for c in crossings} == {"OpenAI": "high", "Anthropic": "low"}


def test_detect_milestones_suppresses_renormalisation_crossing():
    # a2 (0.12) resolves away; a1 renormalises 0.88 → 1.0 — a purely mechanical
    # crossing of 90%, not a real shift in belief. Under sum_to_one, suppress it...
    prev, curr = {"a1": 0.88, "a2": 0.12}, {"a1": 1.0}
    assert detect_milestones(prev, curr, high=0.90, low=0.10, sum_to_one=True) == []
    # ...but the renorm-blind read would wrongly flag a "first crossing".
    raw = detect_milestones(prev, curr, high=0.90, low=0.10)
    assert len(raw) == 1 and raw[0].milestone == "high"


# --- Explanation ------------------------------------------------------------


async def test_investigate_swing_uses_comments_via_stub():
    client = FakeManifoldClient(comments={"m1": [
        CommentData(text="OpenAI just dropped a new model, that's why."),
        CommentData(text="second comment"),
    ]})
    swing = SwingDelta(answer_id=None, answer_text=None, prob_before=0.3, prob_after=0.47)
    out = await investigate_swing(
        question="Will AGI arrive?", url="u", manifold_id="m1",
        swing=swing, client=client, provider=StubProvider(),
    )
    assert "OpenAI just dropped" in out.reason
    assert out.sources == []  # stub has no web access


async def test_investigate_swing_no_comments():
    client = FakeManifoldClient(comments={})
    swing = SwingDelta(answer_id=None, answer_text=None, prob_before=0.3, prob_after=0.47)
    out = await investigate_swing(
        question="q", url="u", manifold_id="m1", swing=swing,
        client=client, provider=StubProvider(),
    )
    assert out.reason == "" and out.sources == []


# --- Tracker: discovery + poll + detect + emit ------------------------------


async def test_disabled_returns_skipped(session, monkeypatch):
    monkeypatch.setattr(config, "MANIFOLD_ENABLED", False, raising=False)
    summary = await track_manifold(session, client=FakeManifoldClient(), provider=StubProvider())
    assert summary.enabled is False
    assert summary.skipped_reason


async def test_discovery_filters_and_seeds(session):
    big = market("big", "Big AI market?", prob=0.5, vol=10000, bettors=300)
    thin_vol = market("tv", "Thin volume?", prob=0.5, vol=100, bettors=300)
    thin_bet = market("tb", "Few bettors?", prob=0.5, vol=10000, bettors=2)
    resolved = market("rs", "Already resolved?", prob=0.99, vol=10000, bettors=300, resolved=True)
    client = FakeManifoldClient(
        search=[big, thin_vol, thin_bet, resolved],
        full={"big": big},
    )
    summary = await track_manifold(
        session, client=client, provider=StubProvider(),
        run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc),
    )
    markets = (await session.execute(select(ManifoldMarket))).scalars().all()
    assert {m.manifold_id for m in markets} == {"big"}  # only the active, liquid one
    assert summary.discovered == 1 and summary.tracked == 1
    assert markets[0].featured is True  # top market is featured
    # an ingest-disabled manifold source row exists for item attribution
    src = (await session.execute(
        select(Source).where(Source.key == MANIFOLD_SOURCE_KEY)
    )).scalars().first()
    assert src is not None and src.enabled is False


async def test_discovery_runs_topic_and_term_passes(session, monkeypatch):
    """Discovery does the topic browse (slugs × 2 sorts) AND the model-family term
    search (terms × slugs), deduped into a single tracked set."""
    monkeypatch.setattr(config, "MANIFOLD_TOPIC_SLUGS", ["ai", "ai-safety"], raising=False)
    monkeypatch.setattr(config, "MANIFOLD_SEARCH_TERMS", ["Claude", "Gemini"], raising=False)
    m = market("big", "Big AI market?", prob=0.5, vol=10000, bettors=300)
    client = FakeManifoldClient(search=[m], full={"big": m})
    summary = await track_manifold(
        session, client=client, provider=StubProvider(),
        run_date=date(2026, 6, 1), now=datetime(2026, 6, 1, 12, tzinfo=timezone.utc),
    )
    # 2 slugs × 2 sorts (topic browse) + 2 terms × 2 slugs (term search) = 8 calls
    assert client.search_calls == 2 * 2 + 2 * 2
    # the term pass actually forwards the model-family term (not just more calls)
    assert any(kw.get("term") == "Claude" for kw in client.search_kwargs)
    assert any(kw.get("term") == "Gemini" for kw in client.search_kwargs)
    # the same market returned by every call is tracked exactly once (deduped)
    assert summary.discovered == 1


async def _run_day(session, client, *, run_date, hour=12):
    return await track_manifold(
        session, client=client, provider=StubProvider(),
        run_date=run_date, now=datetime(run_date.year, run_date.month, run_date.day, hour, tzinfo=timezone.utc),
    )


async def test_baseline_then_swing_creates_item(session):
    d1 = market("agi", "Will AGI arrive by 2030?", prob=0.30, vol=50000, bettors=900)
    client1 = FakeManifoldClient(search=[d1], full={"agi": d1})
    r1 = await _run_day(session, client1, run_date=date(2026, 6, 1))
    assert r1.snapshots == 1 and r1.swings_detected == 0 and r1.items_created == 0

    d2 = market("agi", "Will AGI arrive by 2030?", prob=0.47, vol=50000, bettors=900)
    client2 = FakeManifoldClient(search=[d2], full={"agi": d2})
    r2 = await _run_day(session, client2, run_date=date(2026, 6, 2))
    assert r2.swings_detected == 1 and r2.items_created == 1

    swing = (await session.execute(select(ManifoldSwing))).scalars().first()
    assert swing.answer_id is None and round(swing.delta, 2) == 0.17
    assert swing.item_id is not None  # linked to the digest item

    item = (await session.execute(
        select(Item).where(Item.id == swing.item_id)
    )).scalars().first()
    assert item.status == ItemStatus.SCORED
    assert item.relevance_score >= config.RELEVANCE_THRESHOLD
    assert "swing-2026-06-02" in item.url
    assert "47%" in item.title
    assert item.categories["topic"] == "AI prediction market"
    assert "manifold" in item.categories["tags"]
    # Market activity rides along as importance evidence — the assembly
    # prompt's "high-profile market" bar reads it as the signals line.
    assert item.engagement == {"manifold_bettors": 900, "manifold_volume": 50000}


async def test_swing_dedup_across_utc_midnight_same_editorial_day(session, monkeypatch):
    """run_date defaults to the *editorial* (Sydney) day: a 23:00 UTC run and an
    01:00 UTC re-run the next UTC day are the same Sydney morning, so they derive
    the SAME run_date and the per-day dedup holds — the swing (whose item URL
    embeds the run_date) is emitted once, not once per UTC date."""
    from zoneinfo import ZoneInfo

    monkeypatch.setattr(config, "EDITORIAL_TZ", ZoneInfo("Australia/Sydney"))

    # Baseline snapshot the prior editorial day (June 12 Sydney).
    d1 = market("agi", "Will AGI arrive by 2030?", prob=0.30, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}),
                   run_date=date(2026, 6, 12))

    d2 = market("agi", "Will AGI arrive by 2030?", prob=0.47, vol=50000, bettors=900)
    r2 = await track_manifold(
        session, client=FakeManifoldClient(search=[d2], full={"agi": d2}),
        provider=StubProvider(),
        now=datetime(2026, 6, 12, 23, 0, tzinfo=timezone.utc),  # 09:00 Jun 13 AEST
    )
    assert r2.swings_detected == 1 and r2.items_created == 1

    r3 = await track_manifold(
        session, client=FakeManifoldClient(search=[d2], full={"agi": d2}),
        provider=StubProvider(),
        now=datetime(2026, 6, 13, 1, 0, tzinfo=timezone.utc),  # 11:00 Jun 13 AEST — same morning
    )
    assert r3.swings_detected == 0 and r3.items_created == 0  # dedup held

    swings = (await session.execute(select(ManifoldSwing))).scalars().all()
    assert len(swings) == 1 and swings[0].run_date == date(2026, 6, 13)
    items = (await session.execute(
        select(Item).where(Item.url.like("%#swing-%"))
    )).scalars().all()
    assert len(items) == 1 and "#swing-2026-06-13" in items[0].url


async def test_multiple_choice_swing_per_answer(session):
    a = [ans("a1", "OpenAI", 0.40), ans("a2", "Anthropic", 0.35), ans("a3", "Google", 0.25)]
    d1 = market("lab", "Best lab end 2026?", mc=True, answers=a, vol=30000, bettors=400)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"lab": d1}), run_date=date(2026, 6, 1))

    a2 = [ans("a1", "OpenAI", 0.58), ans("a2", "Anthropic", 0.32), ans("a3", "Google", 0.10)]
    d2 = market("lab", "Best lab end 2026?", mc=True, answers=a2, vol=30000, bettors=400)
    r2 = await _run_day(session, FakeManifoldClient(search=[d2], full={"lab": d2}), run_date=date(2026, 6, 2))

    # a1 (+18) and a3 (-15) swing; a2 (-3) does not
    assert r2.swings_detected == 2
    swings = (await session.execute(select(ManifoldSwing))).scalars().all()
    assert {s.answer_text for s in swings} == {"OpenAI", "Google"}
    items = (await session.execute(
        select(Item).where(Item.status == ItemStatus.SCORED)
    )).scalars().all()
    assert len(items) == 2
    # distinct per-answer URLs (no unique-constraint collision)
    assert len({it.url for it in items}) == 2


async def test_rerun_same_day_is_idempotent(session):
    d1 = market("agi", "AGI by 2030?", prob=0.30, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}), run_date=date(2026, 6, 1))
    d2 = market("agi", "AGI by 2030?", prob=0.47, vol=50000, bettors=900)
    client2 = FakeManifoldClient(search=[d2], full={"agi": d2})
    await _run_day(session, client2, run_date=date(2026, 6, 2), hour=12)
    # second run on the same day, odds unchanged
    r = await _run_day(session, client2, run_date=date(2026, 6, 2), hour=18)
    assert r.swings_detected == 0 and r.items_created == 0
    swings = (await session.execute(select(ManifoldSwing))).scalars().all()
    items = (await session.execute(
        select(Item).where(Item.status == ItemStatus.SCORED)
    )).scalars().all()
    assert len(swings) == 1 and len(items) == 1
    # only one snapshot per (market, day)
    snaps = (await session.execute(
        select(ManifoldSnapshot).where(ManifoldSnapshot.run_date == date(2026, 6, 2))
    )).scalars().all()
    assert len(snaps) == 1


async def test_empty_poll_does_not_overwrite_prior_snapshot(session):
    """A poll with no usable odds is skipped (it must not blind next-day detection)."""
    a = [ans("a1", "OpenAI", 0.40), ans("a2", "Anthropic", 0.60)]
    d1 = market("lab", "Best lab?", mc=True, answers=a, vol=30000, bettors=400)
    r1 = await _run_day(session, FakeManifoldClient(search=[d1], full={"lab": d1}), run_date=date(2026, 6, 1))
    assert r1.snapshots == 1

    # Day 2: the API returns the market but every answer probability is null.
    blank = [ans("a1", "OpenAI", None), ans("a2", "Anthropic", None)]
    d2 = market("lab", "Best lab?", mc=True, answers=blank, vol=30000, bettors=400)
    r2 = await _run_day(session, FakeManifoldClient(search=[d2], full={"lab": d2}), run_date=date(2026, 6, 2))
    assert r2.snapshots == 0 and r2.swings_detected == 0
    # The good day-1 snapshot is preserved (no empty snapshot written for day 2).
    snaps = (await session.execute(select(ManifoldSnapshot))).scalars().all()
    assert len(snaps) == 1 and snaps[0].run_date == date(2026, 6, 1)


async def test_resolved_market_is_untracked_no_swing(session):
    d1 = market("agi", "AGI soon?", prob=0.30, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}), run_date=date(2026, 6, 1))
    # next day it resolves YES
    resolved = market("agi", "AGI soon?", prob=1.0, vol=50000, bettors=900,
                      resolved=True, resolution="YES")
    r = await _run_day(session, FakeManifoldClient(search=[], full={"agi": resolved}), run_date=date(2026, 6, 2))
    assert r.swings_detected == 0
    mk = (await session.execute(select(ManifoldMarket))).scalars().first()
    assert mk.tracked is False and mk.is_resolved is True


async def test_resolved_market_drops_featured(session):
    """A market that resolves between weekly discovery runs is removed from the
    public featured card by the poll path itself — otherwise it lingers as a
    frozen 'Live' card until the next _recompute_featured."""
    d1 = market("agi", "AGI soon?", prob=0.30, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}), run_date=date(2026, 6, 1))
    mk = (await session.execute(select(ManifoldMarket))).scalars().first()
    assert mk.featured is True  # discovery featured the sole market

    resolved = market("agi", "AGI soon?", prob=1.0, vol=50000, bettors=900,
                      resolved=True, resolution="YES")
    await _run_day(session, FakeManifoldClient(search=[], full={"agi": resolved}), run_date=date(2026, 6, 2))
    session.expire_all()
    mk = (await session.execute(select(ManifoldMarket))).scalars().first()
    assert mk.is_resolved is True and mk.featured is False


async def test_discovery_is_throttled(session, monkeypatch):
    monkeypatch.setattr(config, "MANIFOLD_DISCOVERY_INTERVAL_DAYS", 7, raising=False)
    d = market("agi", "AGI?", prob=0.30, vol=50000, bettors=900)
    c1 = FakeManifoldClient(search=[d], full={"agi": d})
    await _run_day(session, c1, run_date=date(2026, 6, 1))
    assert c1.search_calls > 0
    # a day later: poll only, no re-discovery
    d2 = market("agi", "AGI?", prob=0.31, vol=50000, bettors=900)
    c2 = FakeManifoldClient(search=[d2], full={"agi": d2})
    await _run_day(session, c2, run_date=date(2026, 6, 2))
    assert c2.search_calls == 0  # throttled


async def test_discovery_keeps_a_market_that_left_the_ranking(session, monkeypatch):
    """ITEM-5 (2026-11-07 audit): MANIFOLD_MAX_TRACKED bounds what ONE
    discovery (re)tracks, not the tracked set. A market newer, bigger ones
    pushed out of the top N stays tracked and polled — it can still swing —
    until it resolves."""
    monkeypatch.setattr(config, "MANIFOLD_MAX_TRACKED", 1, raising=False)
    monkeypatch.setattr(config, "MANIFOLD_DISCOVERY_INTERVAL_DAYS", 7, raising=False)
    old = market("old", "Old AI market?", prob=0.30, vol=20000, bettors=300)
    await _run_day(session, FakeManifoldClient(search=[old], full={"old": old}),
                   run_date=date(2026, 6, 1))
    big = market("big", "Bigger AI market?", prob=0.50, vol=90000, bettors=900)
    week2 = FakeManifoldClient(search=[old, big], full={"old": old, "big": big})
    summary = await _run_day(session, week2, run_date=date(2026, 6, 8))
    tracked = (await session.execute(
        select(ManifoldMarket).where(ManifoldMarket.tracked.is_(True))
    )).scalars().all()
    assert {m.manifold_id for m in tracked} == {"old", "big"}
    assert summary.tracked == 2 and week2.market_calls == 2


async def test_explain_cap_bounds_investigation_not_items(session, monkeypatch):
    monkeypatch.setattr(config, "MANIFOLD_MAX_EXPLAIN_PER_RUN", 1, raising=False)
    # two binary markets, both swing
    a1 = market("m1", "Market one?", prob=0.30, vol=50000, bettors=900)
    a2 = market("m2", "Market two?", prob=0.30, vol=40000, bettors=900)
    c1 = FakeManifoldClient(search=[a1, a2], full={"m1": a1, "m2": a2})
    await _run_day(session, c1, run_date=date(2026, 6, 1))
    b1 = market("m1", "Market one?", prob=0.55, vol=50000, bettors=900)  # +25
    b2 = market("m2", "Market two?", prob=0.45, vol=40000, bettors=900)  # +15
    c2 = FakeManifoldClient(
        search=[b1, b2], full={"m1": b1, "m2": b2},
        comments={"m1": [CommentData(text="a new model dropped")]},
    )
    r = await _run_day(session, c2, run_date=date(2026, 6, 2))
    # the cap bounds *investigation* (web search), not item emission: every swing
    # still becomes a candidate item; only the biggest is investigated.
    assert r.swings_detected == 2
    assert r.swings_explained == 1
    assert r.items_created == 2
    swings = (await session.execute(select(ManifoldSwing))).scalars().all()
    assert len(swings) == 2
    # only the larger (+25) move, m1, got a researched reason; m2's is empty
    by_pts = {round(abs(s.delta) * 100): s for s in swings}
    assert by_pts[25].reason and not by_pts[15].reason


# --- Numeric markets: tracked by expected value -----------------------------


# buckets spanning 2025–2035 (midpoints) → a 10-year value range.
_NUM_BUCKETS = [ans("b1", "2025", 0.5), ans("b2", "2035", 0.5)]


async def test_numeric_market_tracked_and_swings_on_expected_value(session):
    # A NUMBER market (timeline) is discovered + tracked despite having no single
    # probability; its swing is a move in the expected value over its buckets.
    d1 = market("agitime", "AGI when?", outcome="NUMBER", sto=True, answers=_NUM_BUCKETS,
                expected_value=2030.0, vol=50000, bettors=900)
    r1 = await _run_day(session, FakeManifoldClient(search=[d1], full={"agitime": d1}),
                        run_date=date(2026, 6, 1))
    assert r1.discovered == 1 and r1.snapshots == 1 and r1.swings_detected == 0
    snap = (await session.execute(select(ManifoldSnapshot))).scalars().first()
    assert snap.expected_value == 2030.0 and snap.probability is None
    # Numeric markets are tracked for swings but never featured (no prob line to show).
    mk = (await session.execute(select(ManifoldMarket))).scalars().first()
    assert mk.tracked is True and mk.featured is False

    # Day 2: the timeline pulls 4 years earlier (2030 → 2026) — 40% of the 10-year
    # range, well over the 10%-of-range bar.
    d2 = market("agitime", "AGI when?", outcome="NUMBER", sto=True, answers=_NUM_BUCKETS,
                expected_value=2026.0, vol=50000, bettors=900)
    r2 = await _run_day(session, FakeManifoldClient(search=[d2], full={"agitime": d2}),
                        run_date=date(2026, 6, 2))
    assert r2.swings_detected == 1 and r2.items_created == 1
    swing = (await session.execute(select(ManifoldSwing))).scalars().first()
    assert swing.kind == "numeric"  # so readers don't treat the EV delta as points
    assert swing.prob_before == 2030.0 and swing.prob_after == 2026.0  # EVs stored here
    item = (await session.execute(
        select(Item).where(Item.id == swing.item_id))).scalars().first()
    assert "forecast reaches" in item.title and "2026" in item.title
    assert "on Manifold Markets" in item.title
    assert "numeric forecast" in item.categories["tags"]
    # The admin panel renders the move by VALUE, not as bogus "400 pts".
    from server.admin import _swing_label
    label = _swing_label(swing)
    assert "expected value" in label and "2030" in label and "pts" not in label


async def test_numeric_small_move_no_swing(session):
    d1 = market("t", "AGI when?", outcome="NUMBER", sto=True, answers=_NUM_BUCKETS,
                expected_value=2030.0, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"t": d1}), run_date=date(2026, 6, 1))
    # A 0.5-year move is 5% of the 10-year range — below the 10% bar.
    d2 = market("t", "AGI when?", outcome="NUMBER", sto=True, answers=_NUM_BUCKETS,
                expected_value=2030.5, vol=50000, bettors=900)
    r2 = await _run_day(session, FakeManifoldClient(search=[d2], full={"t": d2}), run_date=date(2026, 6, 2))
    assert r2.swings_detected == 0 and r2.items_created == 0


async def test_numeric_no_expected_value_skips_like_empty_poll(session):
    d1 = market("t", "AGI when?", outcome="NUMBER", sto=True, answers=_NUM_BUCKETS,
                expected_value=2030.0, vol=50000, bettors=900)
    r1 = await _run_day(session, FakeManifoldClient(search=[d1], full={"t": d1}), run_date=date(2026, 6, 1))
    assert r1.snapshots == 1
    # Day 2: no computable expected value (unparseable buckets) → skip, keep baseline.
    d2 = market("t", "AGI when?", outcome="NUMBER", sto=True,
                answers=[ans("b1", "soon", 0.5), ans("b2", "later", 0.5)],
                expected_value=None, vol=50000, bettors=900)
    r2 = await _run_day(session, FakeManifoldClient(search=[d2], full={"t": d2}), run_date=date(2026, 6, 2))
    assert r2.snapshots == 0 and r2.swings_detected == 0
    snaps = (await session.execute(select(ManifoldSnapshot))).scalars().all()
    assert len(snaps) == 1 and snaps[0].run_date == date(2026, 6, 1)


# --- Confidence milestones: first crossing of ≥90% / ≤10% -------------------


async def test_gradual_crossing_emits_milestone_item(session):
    # 85% baseline, then 91% — only a 6-pt move (below the swing bar) but the first
    # crossing above 90%, which the level detector catches and the swing one misses.
    d1 = market("agi", "AGI by 2030?", prob=0.85, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}), run_date=date(2026, 6, 1))
    d2 = market("agi", "AGI by 2030?", prob=0.91, vol=50000, bettors=900)
    r2 = await _run_day(session, FakeManifoldClient(full={"agi": d2}), run_date=date(2026, 6, 2))
    assert r2.swings_detected == 1 and r2.items_created == 1
    swing = (await session.execute(select(ManifoldSwing))).scalars().first()
    assert swing.kind == "milestone"
    item = (await session.execute(
        select(Item).where(Item.id == swing.item_id))).scalars().first()
    # The headline stays simple ("reaches 91% on Manifold Markets"); the
    # first-crossing framing lives in the summary the assembly pass reads.
    assert "reaches 91% on Manifold Markets" in item.title
    assert "first time" in item.summary and "above 90%" in item.summary
    # The claim is scoped to OUR snapshot history, and the summary must say so:
    # a recently-discovered market may have held the level long before we
    # watched (the 2026-08-19 review's false "market first" card). Terse on
    # purpose — the raw feed clips summaries at ~240 chars, and the hedge must
    # not push the investigated catalyst off the end.
    assert "since we began tracking it" in item.summary
    assert "the market may have crossed before that" in item.summary
    assert "milestone high" in item.categories["tags"]
    assert item.relevance_score >= 65  # the milestone floor bonus applies
    from server.admin import _swing_label
    assert "first time above 90%" in _swing_label(swing)


async def test_milestone_fires_once_not_on_re_entry(session):
    d1 = market("agi", "AGI by 2030?", prob=0.85, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}), run_date=date(2026, 6, 1))
    d2 = market("agi", "AGI by 2030?", prob=0.91, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(full={"agi": d2}), run_date=date(2026, 6, 2))
    # Dips out of the band, then re-enters — must NOT re-fire (first time only).
    d3 = market("agi", "AGI by 2030?", prob=0.86, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(full={"agi": d3}), run_date=date(2026, 6, 3))
    d4 = market("agi", "AGI by 2030?", prob=0.93, vol=50000, bettors=900)
    r4 = await _run_day(session, FakeManifoldClient(full={"agi": d4}), run_date=date(2026, 6, 4))
    assert r4.swings_detected == 0  # re-crossing the same band isn't news again
    milestones = (await session.execute(
        select(ManifoldSwing).where(ManifoldSwing.kind == "milestone"))).scalars().all()
    assert len(milestones) == 1


async def test_sudden_crossing_merges_swing_and_milestone(session):
    # A 75% → 92% jump is both a swing (+17) and a first crossing above 90%: it should
    # yield ONE item, framed as the milestone, not a duplicate.
    d1 = market("agi", "AGI by 2030?", prob=0.75, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}), run_date=date(2026, 6, 1))
    d2 = market("agi", "AGI by 2030?", prob=0.92, vol=50000, bettors=900)
    r2 = await _run_day(session, FakeManifoldClient(full={"agi": d2}), run_date=date(2026, 6, 2))
    assert r2.swings_detected == 1 and r2.items_created == 1
    swing = (await session.execute(select(ManifoldSwing))).scalars().first()
    assert swing.kind == "milestone"  # the swing is enriched to the milestone framing
    item = (await session.execute(
        select(Item).where(Item.id == swing.item_id))).scalars().first()
    assert "reaches 92% on Manifold Markets" in item.title
    assert "first time" in item.summary and "above 90%" in item.summary


async def test_gradual_low_crossing_emits_milestone(session):
    d1 = market("doom", "AI catastrophe in 2026?", prob=0.14, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"doom": d1}), run_date=date(2026, 6, 1))
    d2 = market("doom", "AI catastrophe in 2026?", prob=0.08, vol=50000, bettors=900)  # 6pt, no swing
    r2 = await _run_day(session, FakeManifoldClient(full={"doom": d2}), run_date=date(2026, 6, 2))
    assert r2.swings_detected == 1 and r2.items_created == 1
    item = (await session.execute(
        select(Item).where(Item.status == ItemStatus.SCORED))).scalars().first()
    assert "reaches 8% on Manifold Markets" in item.title
    assert "first time" in item.summary and "below 10%" in item.summary


# --- New multiple-choice entrant + renormalisation suppression --------------


async def test_new_entrant_emitted_and_renorm_suppressed(session):
    # Day 1: three labs summing to 1.0 in a sum-to-one market.
    a1 = [ans("a1", "OpenAI", 0.40), ans("a2", "Anthropic", 0.35), ans("a3", "Google", 0.25)]
    d1 = market("lab", "Best lab end 2026?", mc=True, sto=True, answers=a1, vol=40000, bettors=600)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"lab": d1}), run_date=date(2026, 6, 1))

    # Day 2: a 4th lab enters at 40%; the original three are renormalised downward.
    a2 = [ans("a1", "OpenAI", 0.27), ans("a2", "Anthropic", 0.20),
          ans("a3", "Google", 0.13), ans("a4", "DeepSeek", 0.40)]
    d2 = market("lab", "Best lab end 2026?", mc=True, sto=True, answers=a2, vol=40000, bettors=600)
    r2 = await _run_day(session, FakeManifoldClient(search=[d2], full={"lab": d2}), run_date=date(2026, 6, 2))

    # Exactly one swing — the new contender — and no spurious 'fell' items.
    assert r2.swings_detected == 1 and r2.items_created == 1
    swing = (await session.execute(select(ManifoldSwing))).scalars().first()
    assert swing.answer_text == "DeepSeek"
    # Stored as its own kind: prob_before is 0.0 by construction, so a
    # "probability" row would render the arrival as a bogus "rose 40 pts".
    assert swing.kind == "entrant"
    from server.admin import _swing_label
    assert _swing_label(swing) == "new contender at 40%"
    item = (await session.execute(
        select(Item).where(Item.id == swing.item_id))).scalars().first()
    assert "“DeepSeek” enters at 40%" in item.title
    assert "new contender" in item.summary
    assert "new entrant" in item.categories["tags"]


async def test_sum_to_one_false_does_not_suppress(session):
    # Independent (not sum-to-one) MC market: a new answer doesn't dilute the rest,
    # so a genuine drop is a real swing and is reported normally.
    a1 = [ans("a1", "OpenAI", 0.60), ans("a2", "Anthropic", 0.55)]
    d1 = market("lab", "Will each ship a frontier model?", mc=True, sto=False, answers=a1,
                vol=40000, bettors=600)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"lab": d1}), run_date=date(2026, 6, 1))
    a2 = [ans("a1", "OpenAI", 0.45), ans("a2", "Anthropic", 0.55)]  # a1 −15, real
    d2 = market("lab", "Will each ship a frontier model?", mc=True, sto=False, answers=a2,
                vol=40000, bettors=600)
    r2 = await _run_day(session, FakeManifoldClient(search=[d2], full={"lab": d2}), run_date=date(2026, 6, 2))
    assert r2.swings_detected == 1
    swing = (await session.execute(select(ManifoldSwing))).scalars().first()
    assert swing.answer_text == "OpenAI" and round(swing.delta, 2) == -0.15


# --- Comparison window: honest multi-day labelling + baseline ageing --------


async def test_stale_baseline_surfaces_window_in_summary(session):
    d1 = market("agi", "AGI by 2030?", prob=0.30, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}), run_date=date(2026, 6, 1))
    # Day 2: no usable odds → snapshot skipped, day-1 stays the baseline.
    blank = market("agi", "AGI by 2030?", prob=None, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(full={"agi": blank}), run_date=date(2026, 6, 2))
    # Day 3: a 12-pt move, but measured across a 2-day gap.
    d3 = market("agi", "AGI by 2030?", prob=0.42, vol=50000, bettors=900)
    r3 = await _run_day(session, FakeManifoldClient(full={"agi": d3}), run_date=date(2026, 6, 3))
    assert r3.swings_detected == 1
    swing = (await session.execute(select(ManifoldSwing))).scalars().first()
    assert swing.window_days == 2
    item = (await session.execute(
        select(Item).where(Item.id == swing.item_id))).scalars().first()
    assert "over 2 days" in item.summary  # the window is disclosed, not hidden


async def test_baseline_older_than_max_age_rebaselines(session, monkeypatch):
    monkeypatch.setattr(config, "MANIFOLD_MAX_BASELINE_AGE_DAYS", 7, raising=False)
    d1 = market("agi", "AGI by 2030?", prob=0.30, vol=50000, bettors=900)
    await _run_day(session, FakeManifoldClient(search=[d1], full={"agi": d1}), run_date=date(2026, 6, 1))
    # 10 days later (a long gap), the odds are very different — but the only prior
    # snapshot is older than the max baseline age, so we re-baseline, not "swing".
    d2 = market("agi", "AGI by 2030?", prob=0.60, vol=50000, bettors=900)
    r2 = await _run_day(session, FakeManifoldClient(full={"agi": d2}), run_date=date(2026, 6, 11))
    assert r2.snapshots == 1 and r2.swings_detected == 0  # re-baselined, no phantom swing
    # The next day, with a fresh baseline, detection resumes normally.
    d3 = market("agi", "AGI by 2030?", prob=0.75, vol=50000, bettors=900)
    r3 = await _run_day(session, FakeManifoldClient(full={"agi": d3}), run_date=date(2026, 6, 12))
    assert r3.swings_detected == 1


# --- Integration: run_daily emits a swing into the digest -------------------


async def test_run_daily_includes_manifold_swing(session, monkeypatch):
    """A swing detected during run_daily becomes a candidate and is assembled."""
    async def _noop_seed(s):
        return 0

    monkeypatch.setattr("ai_news.pipeline.run.ensure_sources_seeded", _noop_seed)

    # run_daily stamps the *editorial* (Sydney) calendar date, so the seeded
    # baseline must be yesterday on that calendar, not UTC's.
    today = config.editorial_today()
    # Pre-seed a tracked market with yesterday's reading as the swing baseline.
    mk = ManifoldMarket(
        manifold_id="agi", slug="agi", url="https://manifold.markets/u/agi",
        question="Will AGI arrive by 2030?", outcome_type=ManifoldOutcome.BINARY,
        answers=[], group_slugs=["ai"], volume=50000, unique_bettor_count=900,
        tracked=True, featured=True,
    )
    session.add(mk)
    await session.flush()
    yesterday = today - timedelta(days=1)
    session.add(ManifoldSnapshot(
        market_id=mk.id, run_date=yesterday,
        captured_at=datetime(yesterday.year, yesterday.month, yesterday.day, 12, tzinfo=timezone.utc),
        probability=0.30, answer_probs={},
    ))
    await session.flush()

    # Today the odds have jumped to 0.52 (+22 points).
    swung = market("agi", "Will AGI arrive by 2030?", prob=0.52, vol=50000, bettors=900)
    fake = FakeManifoldClient(search=[swung], full={"agi": swung})
    monkeypatch.setattr("ai_news.manifold.tracker.ManifoldClient", lambda *a, **k: fake)

    from ai_news.pipeline.run import run_daily

    summary = await run_daily(session)
    assert summary.manifold is not None
    assert summary.manifold["items_created"] == 1
    # The swing item made it into the assembled issue.
    assert summary.issue_item_count >= 1
    swing_items = (await session.execute(
        select(Item).where(Item.status == ItemStatus.INCLUDED, Item.url.like("%#swing-%"))
    )).scalars().all()
    assert len(swing_items) == 1
    assert swing_items[0].issue_id is not None


async def test_run_daily_survives_manifold_failure_and_keeps_prior_work(session, monkeypatch):
    """A crash inside the Manifold step is contained: the run still ships an issue,
    and only the step's own writes roll back (savepoint) — not earlier work."""
    async def _noop_seed(s):
        return 0

    monkeypatch.setattr("ai_news.pipeline.run.ensure_sources_seeded", _noop_seed)

    # Work committed to the transaction before the Manifold step must survive it.
    session.add(Subscriber(email="keep@example.com", email_normalized="keep@example.com"))
    await session.flush()

    async def _boom(sess, **kwargs):
        sess.add(Source(key="manifold-bad", name="bad", type="manifold"))
        await sess.flush()  # a partial write the savepoint must undo
        raise RuntimeError("manifold blew up")

    monkeypatch.setattr("ai_news.manifold.track_manifold", _boom)

    from ai_news.pipeline.run import run_daily

    summary = await run_daily(session)
    # The run completed and produced an issue despite the Manifold failure.
    assert summary.manifold is None
    assert summary.issue_id is not None
    # The failing step's write was rolled back to the savepoint...
    bad = (await session.execute(
        select(Source).where(Source.key == "manifold-bad")
    )).scalars().first()
    assert bad is None
    # ...but the work done before the step survived.
    kept = (await session.execute(
        select(Subscriber).where(Subscriber.email == "keep@example.com")
    )).scalars().first()
    assert kept is not None


# --- the live client's fetch policy (retry + anomaly note) -------------------


async def test_client_retries_transient_and_notes_terminal_failures(monkeypatch):
    """The Manifold client rides ``sources.base.get_with_retry``: a transient
    5xx gets one retry (a burst across ~100 polled markets used to zero the
    day's swing detection outright), and a terminal failure files an anomaly
    note so an outage shows in OPERATIONAL NOTES, not only in journald."""
    import httpx

    from ai_news.anomalies import drain_anomalies
    from ai_news.manifold.client import ManifoldClient

    monkeypatch.setattr("ai_news.manifold.client._RETRY_WAIT", 0)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v0/market/flaky" and len(calls) == 1:
            return httpx.Response(503, text="overloaded")
        if request.url.path == "/v0/market/flaky":
            return httpx.Response(200, json={
                "id": "flaky", "question": "Will it?", "url": "https://m/x",
                "outcomeType": "BINARY", "probability": 0.42,
            })
        if request.url.path == "/v0/market/down":
            return httpx.Response(503, text="overloaded")  # every time
        if request.url.path == "/v0/market/limited":
            return httpx.Response(429, text="rate limited")  # every time
        return httpx.Response(404, json={"message": "not found"})

    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", factory)
    client = ManifoldClient(base_url="https://api.test/v0")

    market = await client.get_market("flaky")
    assert market is not None and market.probability == 0.42
    assert calls == ["/v0/market/flaky", "/v0/market/flaky"]  # 503 → retried once
    assert drain_anomalies() == []  # a recovered blip is not an anomaly

    assert await client.get_market("gone") is None  # still degrades, never raises
    assert calls[-1] == "/v0/market/gone" and calls.count("/v0/market/gone") == 1
    # A single market's definitive 4xx (a creator deleted it → 404 every
    # morning) is logged, not noted — it is not an outage.
    assert drain_anomalies() == []

    assert await client.get_market("down") is None
    assert calls.count("/v0/market/down") == 2  # retried once, then gave up
    notes = drain_anomalies()
    assert [n["message"] for n in notes] == ["GET api.test failed: HTTP 503"]

    # 429 is the one 4xx that IS an outage: retry_transient re-raises it once
    # the retry is spent, and Manifold rate-limiting a ~100-market poll is the
    # likeliest way a day's swings zero out — it must reach the ledger too.
    assert await client.get_market("limited") is None
    assert calls.count("/v0/market/limited") == 2  # retried once, then gave up
    assert [n["message"] for n in drain_anomalies()] == ["GET api.test failed: HTTP 429"]
