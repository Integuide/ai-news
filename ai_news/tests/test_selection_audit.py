"""Tests for the monthly selection audit (ai_news.selection_audit + its
/admin/api/selection-audit route): every item lands in exactly one outcome,
roundup stories are attributed to the stage that dropped them, review
rescues carry the score the pipeline gave them, and the near-miss sample is
seeded, banded and labelled."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ai_news import config
from ai_news.models import Issue, IssueStatus, Item, ItemStatus, LlmUsage, Source
from ai_news.pipeline.score import AGED_OUT_REASON
from ai_news.selection_audit import NEAR_MISS_BAND, build_selection_audit

NOW = datetime(2026, 10, 24, 22, 0, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=5)  # in the window, past the candidate window


async def _source(session, key, *, roundup=False, enabled=True) -> Source:
    src = Source(key=key, name=key.title(), type="rss", enabled=enabled,
                 config={"roundup": True} if roundup else {})
    session.add(src)
    await session.flush()
    return src


def _item(session, url, *, status=ItemStatus.SCORED, score=50, fetched=OLD, **kw) -> Item:
    it = Item(url=f"https://e.com/{url}", title=url, status=status,
              relevance_score=score, fetched_at=fetched,
              categories=kw.pop("categories", {}), **kw)
    session.add(it)
    return it


async def _audit(session, **kw) -> dict:
    await session.flush()
    return await build_selection_audit(session, now=NOW, **kw)


async def test_every_item_gets_exactly_one_outcome(session):
    today = config.editorial_today(NOW)
    sent = Issue(run_date=today - timedelta(days=4), status=IssueStatus.SENT,
                 quick_takes=[{"url": "https://e.com/card"}],
                 releases=[{"name": "M", "url": "https://lab.ai/m",
                            "thread_url": "https://e.com/release"}])
    unsent = Issue(run_date=today, status=IssueStatus.IN_REVIEW)
    session.add_all([sent, unsent])
    await session.flush()
    _item(session, "story", status=ItemStatus.INCLUDED, score=80, issue_id=sent.id)
    _item(session, "card", status=ItemStatus.INCLUDED, score=30, quick_take=True)
    _item(session, "release", status=ItemStatus.INCLUDED, score=60)
    _item(session, "retired", status=ItemStatus.DROPPED, score=60)
    _item(session, "passed", status=ItemStatus.SCORED, score=55)
    _item(session, "below", status=ItemStatus.DROPPED, score=35)
    _item(session, "unused-take", status=ItemStatus.SCORED, score=20, quick_take=True)
    _item(session, "aged", status=ItemStatus.DROPPED, score=0,
          relevance_reason=AGED_OUT_REASON)
    _item(session, "fresh", status=ItemStatus.SCORED, score=70,
          fetched=NOW - timedelta(hours=3))
    _item(session, "new", status=ItemStatus.NEW, score=None,
          fetched=NOW - timedelta(hours=3))
    _item(session, "in-review", status=ItemStatus.INCLUDED, score=75, issue_id=unsent.id)

    funnel = (await _audit(session))["funnel"]["current"]
    assert funnel["outcomes"] == {
        "story": 1, "card": 1, "icymi": 0, "release": 1, "retired": 1,
        "passed_over": 1, "below_threshold": 2, "unscored": 1, "pending": 3,
    }
    assert funnel["ingested"] == 11
    # The aged-out zero is not a verdict, and NEW has no score yet.
    assert funnel["scored"] == 9
    assert funnel["above_threshold"] == 6


async def test_a_card_row_left_scored_still_counts_as_ran(session):
    """Until 2026-09-17 the row behind a sent card stayed SCORED; the
    snapshot match (by tweet id, so a twitter.com / ?s=20 variant still hits)
    keeps it from reading as a miss in a window that reaches back there."""
    session.add(Issue(run_date=config.editorial_today(NOW) - timedelta(days=4),
                      status=IssueStatus.SENT,
                      quick_takes=[{"url": "https://x.com/someone/status/123"}]))
    it = _item(session, "x", status=ItemStatus.SCORED, score=30, quick_take=True)
    it.url = "https://twitter.com/someone/status/123?s=20"

    outcomes = (await _audit(session))["funnel"]["current"]["outcomes"]
    assert outcomes["card"] == 1 and outcomes["below_threshold"] == 0


async def test_a_story_a_correction_withdrew_still_ran_as_a_story(session):
    """A correction that removes a story detaches its row (INCLUDED, no
    issue) and records the removal on the edition. The audit read the
    footprint for snapshot kinds only, so the withdrawn story fell through to
    the "INCLUDED with no issue is a card" default (2026-11-11)."""
    session.add(Issue(
        run_date=config.editorial_today(NOW) - timedelta(days=4), status=IssueStatus.SENT,
        corrections=[{"date": "2026-10-21", "note": "Removed.", "changes": [
            {"kind": "story", "op": "removed", "url": "https://e.com/withdrawn",
             "title": "withdrawn", "before": {"title": "withdrawn", "blurb": "b"}}]}]))
    _item(session, "withdrawn", status=ItemStatus.INCLUDED, score=80)
    # Ingested again under another spelling of the page: the same answer.
    _item(session, "withdrawn/?utm_source=x", status=ItemStatus.DROPPED, score=70)

    outcomes = (await _audit(session))["funnel"]["current"]["outcomes"]
    assert outcomes["story"] == 2 and outcomes["card"] == 0 and outcomes["retired"] == 0


async def test_previous_window_is_reported_alongside(session):
    _item(session, "now", score=55)
    _item(session, "then-a", score=45, fetched=NOW - timedelta(days=40))
    _item(session, "then-b", score=12, status=ItemStatus.DROPPED,
          fetched=NOW - timedelta(days=40))
    _item(session, "ancient", score=99, fetched=NOW - timedelta(days=90))

    data = await _audit(session)
    assert data["funnel"]["current"]["ingested"] == 1
    assert data["funnel"]["previous"]["ingested"] == 2
    assert data["score_histogram"]["current"]["50-59"] == 1
    assert data["score_histogram"]["previous"]["40-49"] == 1
    assert data["score_histogram"]["previous"]["10-19"] == 1
    assert sum(data["score_histogram"]["previous"].values()) == 2


async def test_roundup_recall_attributes_each_story(session):
    roundup = await _source(session, "transformer", roundup=True)
    ours = await _source(session, "lab_blog")
    sent = Issue(run_date=config.editorial_today(NOW) - timedelta(days=4),
                 status=IssueStatus.SENT)
    session.add(sent)
    await session.flush()
    # The newsletter issue itself (a feed row: external_id set) is not a story.
    _item(session, "newsletter-issue", source_id=roundup.id, external_id="guid-1")
    # Only the roundup had it, and the scorer binned it.
    _item(session, "roundup-only-miss", source_id=roundup.id, status=ItemStatus.DROPPED,
          score=30, relevance_reason="Funding round, no policy angle.")
    # We had it first and ran it; the newsletter corroborated.
    _item(session, "ours-ran", source_id=ours.id, status=ItemStatus.INCLUDED, score=85,
          issue_id=sent.id, engagement={"corroborated_by": ["transformer", "hn"]})
    # Corroborated by a non-roundup source only: not a roundup story.
    _item(session, "hn-only", source_id=ours.id, engagement={"corroborated_by": ["hn"]})

    recall = (await _audit(session))["roundup_recall"]
    assert recall["stories"] == 2
    assert recall["newsletters"] == ["Transformer"]
    assert recall["by_heard_first_from"]["roundup only"]["below_threshold"] == 1
    assert recall["by_heard_first_from"]["us"]["story"] == 1
    assert recall["by_newsletter"]["Transformer"] == {"stories": 2, "ran": 1, "retired": 0}
    first, second = recall["stories_list"]
    # Misses lead, with the scorer's reason; hits carry no reason lookup.
    assert first["url"].endswith("roundup-only-miss")
    assert first["heard_first_from"] == "roundup only" and first["our_source"] is None
    assert first["reason"] == "Funding round, no policy angle."
    assert second["url"].endswith("ours-ran") and second["our_source"] == "Lab_Blog"
    assert "reason" not in second and "id" not in second


async def test_reviewer_changes_carry_the_pipelines_score(session):
    review_at = NOW - timedelta(days=3)
    issue = Issue(run_date=config.editorial_today(NOW) - timedelta(days=3),
                  status=IssueStatus.SENT, review_sent_at=review_at,
                  draft_snapshot={"items": [{"url": "https://e.com/kept"},
                                            {"url": "https://e.com/cut"}]})
    session.add(issue)
    await session.flush()
    _item(session, "kept", status=ItemStatus.INCLUDED, score=80, issue_id=issue.id,
          position=0)
    _item(session, "rescued", status=ItemStatus.INCLUDED, score=30, issue_id=issue.id,
          position=1, fetched=review_at - timedelta(hours=10))
    _item(session, "from-reply", status=ItemStatus.INCLUDED, score=65, issue_id=issue.id,
          position=2, fetched=review_at + timedelta(hours=1))
    _item(session, "cut", status=ItemStatus.SCORED, score=72)

    changes = (await _audit(session))["reviewer_changes"]
    assert changes["editions_with_draft"] == 1
    assert [(a["title"], a["score"], a["already_ingested"]) for a in changes["added"]] == [
        ("rescued", 30, True), ("from-reply", 65, False),
    ]
    assert [(c["title"], c["score"]) for c in changes["cut"]] == [("cut", 72)]


async def test_near_miss_sample_is_seeded_banded_and_labelled(session):
    threshold = config.RELEVANCE_THRESHOLD
    for i in range(30):
        _item(session, f"band-{i}", status=ItemStatus.DROPPED,
              score=threshold - 1 - (i % NEAR_MISS_BAND))
    _item(session, "too-low", status=ItemStatus.DROPPED, score=threshold - NEAR_MISS_BAND - 1)
    _item(session, "take", status=ItemStatus.SCORED, score=threshold - 2, quick_take=True)
    for i in range(3):
        _item(session, f"passed-{i}", score=threshold + 10 + i,
              relevance_reason=f"reason {i}")

    first = (await _audit(session, sample_size=5))["near_misses"]
    again = (await _audit(session, sample_size=5))["near_misses"]
    assert first == again
    assert first["below_threshold_total"] == 30 and first["passed_over_total"] == 3
    below = first["below_threshold"]
    assert [b["label"] for b in below] == ["B1", "B2", "B3", "B4", "B5"]
    assert all(b["title"].startswith("band-") for b in below)
    assert [b["score"] for b in below] == sorted((b["score"] for b in below), reverse=True)
    # Fewer than the sample size: all of them, best first, with reasons.
    assert [(p["label"], p["reason"]) for p in first["passed_over"]] == [
        ("P1", "reason 2"), ("P2", "reason 1"), ("P3", "reason 0"),
    ]


async def test_sources_tips_and_category_mix(session):
    busy = await _source(session, "busy")
    await _source(session, "quiet")
    await _source(session, "off", enabled=False)
    sent = Issue(run_date=config.editorial_today(NOW) - timedelta(days=4),
                 status=IssueStatus.SENT)
    session.add(sent)
    await session.flush()
    _item(session, "gov-ran", source_id=busy.id, status=ItemStatus.INCLUDED, score=80,
          issue_id=sent.id, categories={"topic": "governance"})
    _item(session, "gov-pool", source_id=busy.id, score=60,
          categories={"topic": "governance"})
    _item(session, "cap-pool", source_id=busy.id, score=60,
          categories={"topic": "capabilities"})
    # An above-threshold quick take is a news candidate too: in the pool.
    _item(session, "cap-take", source_id=busy.id, score=60, quick_take=True,
          fetched=NOW - timedelta(hours=3), categories={"topic": "capabilities"})
    _item(session, "tip-had", source_id=busy.id, score=90, maintainer_pick=True,
          relevance_reason="A minor benchmark update.")
    _item(session, "tip-new", score=90, maintainer_pick=True,
          relevance_reason="Submitted directly by the maintainer.")

    data = await _audit(session)
    by_key = {s["key"]: s for s in data["by_source"]["sources"]}
    assert by_key["busy"]["ingested"] == 5 and by_key["busy"]["ran"] == 1
    assert by_key["(none)"]["ingested"] == 1
    assert [s["key"] for s in data["by_source"]["silent"]] == ["quiet"]

    tips = {t["title"]: t for t in data["tips"]}
    assert tips["tip-had"]["already_ingested"] is True
    assert tips["tip-had"]["scorer_reason"] == "A minor benchmark update."
    assert tips["tip-new"]["already_ingested"] is False
    assert "scorer_reason" not in tips["tip-new"]
    # A tip the editor passed on is reported under tips, not sampled again.
    assert {p["title"] for p in data["near_misses"]["passed_over"]} == {"gov-pool", "cap-pool"}

    mix = data["category_mix"]
    assert mix["stories"]["fields"]["topic"] == [
        {"value": "governance", "current": 1, "previous": 0},
    ]
    pool = {v["value"]: v["current"] for v in mix["pool"]["fields"]["topic"]}
    assert pool == {"governance": 2, "capabilities": 2}


async def test_models_compare_selection_stages_only(session):
    today = config.editorial_today(NOW)
    session.add_all([
        LlmUsage(run_date=today, stage="scoring", model="openai/gpt-6-luna", cost_usd=0.5),
        LlmUsage(run_date=today, stage="scoring", model="claude-sonnet-5-5", cost_usd=1.0),
        LlmUsage(run_date=today - timedelta(days=40), stage="scoring",
                 model="claude-sonnet-5-5", cost_usd=2.0),
        LlmUsage(run_date=today, stage="vibes", model="claude-opus-5-5", cost_usd=3.0),
    ])
    models = (await _audit(session))["models"]
    assert list(models) == ["scoring"]
    sonnet = next(m for m in models["scoring"] if m["model"] == "claude-sonnet-5-5")
    assert sonnet["current"] == {"calls": 1, "cost_usd": 1.0}
    assert sonnet["previous"] == {"calls": 1, "cost_usd": 2.0}


def test_selection_audit_http_is_admin_gated(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    assert client.get("/admin/api/selection-audit").status_code == 401
    r = client.get("/admin/api/selection-audit?days=3",
                   headers={"X-Admin-Token": "secret"})
    assert r.status_code == 200
    body = r.json()
    assert body["window"]["days"] == 7  # clamped to the minimum
    assert body["funnel"]["current"]["ingested"] == 0
    assert body["near_misses"]["below_threshold"] == []
