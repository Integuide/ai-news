"""The operational-anomaly ledger: record → drain → reviewer/editor surfacing.

The 2026-08-05 incident this exists for: an X-credit outage silently degraded
the reply-link pre-fetch, and the revise editor — with no sight of the
failure — guessed a wrong explanation in its note. The ledger makes every
failure path reviewer-visible the same morning: the preview email's
OPERATIONAL NOTES block, the revise prompt's trusted context, and the retro
export.
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest

from ai_news import anomalies
from ai_news.anomalies import drain_anomalies, note_anomaly
from ai_news.llm.prompts import format_revise_user_prompt
from ai_news.llm.provider import StubProvider
from ai_news.models import Issue, Item, ItemStatus
from ai_news.pipeline.review import (
    _materialize_reply_status_links,
    _resolve_reply_targets,
    render_preview,
)

DEADLINE = datetime(2026, 8, 5, 22, 0, tzinfo=timezone.utc)


# --- the ledger itself --------------------------------------------------------


def test_ledger_dedupes_repeats_and_drains_clean():
    note_anomaly("x-api", "X API request failed: HTTP 429")
    note_anomaly("x-api", "X API request failed: HTTP 429")
    note_anomaly("fetch", "GET example.com failed: HTTP 404")
    out = drain_anomalies()
    assert [(e["stage"], e["count"]) for e in out] == [("x-api", 2), ("fetch", 1)]
    assert all(e["at"].endswith("UTC") for e in out)
    assert drain_anomalies() == []  # drained clean


def test_ledger_caps_distinct_entries_but_reports_the_overflow():
    for i in range(anomalies._MAX_ENTRIES + 5):
        note_anomaly("fetch", f"GET host{i} failed: HTTP 500")
    out = drain_anomalies()
    assert len(out) == anomalies._MAX_ENTRIES + 1
    assert "5 further distinct" in out[-1]["message"]


# --- the preview email's reviewer-only block ---------------------------------


def _issue(**kw):
    return Issue(run_date=datetime(2026, 8, 5).date(), subject="Digest: x", **kw)


def test_preview_renders_operational_notes_block():
    issue = _issue(ops_notes=[
        {"stage": "x-api", "message": "X API request failed: HTTP 402", "count": 3,
         "at": "20:31 UTC"},
    ])
    _, text = render_preview(
        issue, [], deadline=DEADLINE, subscriber_count=1, token="tok",
    )
    assert "OPERATIONAL NOTES" in text
    assert "x-api: X API request failed: HTTP 402 (x3)" in text
    assert "[20:31 UTC]" in text


def test_preview_omits_the_block_on_a_clean_run():
    _, text = render_preview(
        _issue(), [], deadline=DEADLINE, subscriber_count=1, token="tok",
    )
    assert "OPERATIONAL NOTES" not in text


# --- the revise prompt's trusted context -------------------------------------


def test_revise_prompt_carries_ops_notes_unfenced():
    prompt = format_revise_user_prompt(
        "Digest: x", [], [], [], "please add the tweet",
        ops_notes=[{"stage": "x-api",
                    "message": "only 1 of 3 X status link(s) in the review "
                               "reply could be fetched", "count": 1}],
    )
    assert "OPERATIONAL NOTES" in prompt
    assert "only 1 of 3 X status link(s)" in prompt
    # Trusted telemetry — never wrapped in the external-content fence.
    assert "<external_content>only 1 of 3" not in prompt


def test_revise_prompt_omits_block_without_notes():
    prompt = format_revise_user_prompt("Digest: x", [], [], [], "reply")
    assert "OPERATIONAL NOTES" not in prompt


# --- the reply-link materializer records its misses --------------------------


async def test_materializer_notes_a_partial_fetch_failure(session, monkeypatch):
    from ai_news.sources.x import StatusContext

    ok_url = "https://x.com/a/status/1"
    bad_url = "https://x.com/b/status/2"
    ctx = StatusContext(handle="a", name=None, created_at=None,
                        text="the post's own words", thread_texts=[], metrics={})

    async def fake_fetch(urls, *, max_tweets=10, include_threads=True):
        return {ok_url: ctx}

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake_fetch)
    out = await _materialize_reply_status_links(
        session,
        await _resolve_reply_targets(f"quote these: {ok_url} and {bad_url}"),
        StubProvider(),
    )
    assert [it.url for it in out] == [ok_url]
    notes = drain_anomalies()
    assert len(notes) == 1
    assert notes[0]["stage"] == "x-api"
    assert "only 1 of 2 X status link(s)" in notes[0]["message"]
    assert "no X API token configured" in notes[0]["message"]  # conftest nulls it


async def test_materializer_stays_quiet_when_every_link_fetches(session, monkeypatch):
    from ai_news.sources.x import StatusContext

    url = "https://x.com/a/status/1"
    ctx = StatusContext(handle="a", name=None, created_at=None,
                        text="words", thread_texts=[], metrics={})

    async def fake_fetch(urls, **kw):
        return {url: ctx}

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake_fetch)
    await _materialize_reply_status_links(
        session, await _resolve_reply_targets(f"see {url}"), StubProvider()
    )
    assert drain_anomalies() == []


# --- the fetch helpers record terminal failures ------------------------------


async def test_get_with_retry_notes_terminal_failures(monkeypatch):
    from ai_news.sources.base import get_with_retry

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            raise httpx.ConnectError("down")

    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", _Client)
    with pytest.raises(httpx.ConnectError):
        await get_with_retry("https://feeds.example.com/rss", timeout=1,
                             user_agent="t", retry_wait=0)
    notes = drain_anomalies()
    assert len(notes) == 1
    assert notes[0]["stage"] == "fetch"
    # Host only — never the path/query (the ledger renders unfenced).
    assert notes[0]["message"] == "GET feeds.example.com failed: ConnectError"


async def test_materializer_ignores_non_status_links_in_the_count(session, monkeypatch):
    """The reply (and any under-stripped quoted preview) is full of ordinary
    URLs; fetch_statuses silently skips them, so counting them as misses would
    report a healthy morning as an X outage — the exact wrong-explanation
    failure the ledger exists to eliminate."""
    from ai_news.sources.x import StatusContext

    status_url = "https://x.com/a/status/1"
    ctx = StatusContext(handle="a", name=None, created_at=None,
                        text="words", thread_texts=[], metrics={})

    async def fake_fetch(urls, **kw):
        return {status_url: ctx}

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake_fetch)
    await _materialize_reply_status_links(
        session,
        await _resolve_reply_targets(
            f"add {status_url} and also https://www.anthropic.com/news/foo "
            "plus https://example.com/story"
        ),
        StubProvider(),
    )
    assert drain_anomalies() == []


async def test_x_retry_suppresses_expected_failures(monkeypatch):
    """The self-thread search's 403 is a plan tier working as designed (the
    caller degrades to root-posts-only) — ``note_failures=False`` keeps it out
    of the ledger while the raise still reaches the caller."""
    from ai_news.sources.x import _get_with_retry

    req = httpx.Request("GET", "https://api.x.com/2/tweets/search/recent")

    class _Client:
        async def get(self, url, params=None):
            raise httpx.HTTPStatusError(
                "403", request=req, response=httpx.Response(403, request=req))

    with pytest.raises(httpx.HTTPStatusError):
        await _get_with_retry(_Client(), "https://api.x.com/2/tweets/search/recent",
                              note_failures=False)
    assert drain_anomalies() == []


def test_x_failure_note_explains_the_status_code():
    from ai_news.sources.x import _note_x_failure

    req = httpx.Request("GET", "https://api.x.com/2/tweets")
    _note_x_failure(httpx.HTTPStatusError(
        "429", request=req, response=httpx.Response(429, request=req)))
    notes = drain_anomalies()
    assert notes[0]["stage"] == "x-api"
    assert "HTTP 429" in notes[0]["message"]
    assert "cap / credits exhausted" in notes[0]["message"]


# --- merging drains into Issue.ops_notes across retries ----------------------


def test_merge_notes_dedupes_across_retries():
    """note_anomaly dedupes within one drain; a retried finalize re-hits the
    same failure in a later drain — merging by (stage, message) sums counts
    instead of stacking duplicate lines, keeping the first sighting's stamp."""
    from ai_news.anomalies import merge_notes

    stored = [{"stage": "x-api", "message": "HTTP 402", "count": 2, "at": "A"}]
    merged = merge_notes(stored, [
        {"stage": "x-api", "message": "HTTP 402", "count": 1, "at": "B"},
        {"stage": "fetch", "message": "example.com", "count": 1, "at": "B"},
    ])
    assert merged == [
        {"stage": "x-api", "message": "HTTP 402", "count": 3, "at": "A"},
        {"stage": "fetch", "message": "example.com", "count": 1, "at": "B"},
    ]
    assert stored[0]["count"] == 2  # fresh list — the JSON column needs reassignment
    assert merge_notes(None, []) == []


def test_merge_notes_passes_exotic_stored_entries_through():
    from ai_news.anomalies import merge_notes

    merged = merge_notes(["not-a-dict"], [{"stage": "s", "message": "m", "count": 1}])
    assert merged == ["not-a-dict", {"stage": "s", "message": "m", "count": 1}]


# --- ops_notes never reach a subscriber or public surface --------------------


def test_ops_notes_never_reach_subscriber_or_public_surfaces():
    """The headline privacy claim, locked: the anomaly ledger renders ONLY on
    reviewer/admin surfaces. A future edit that threads ops_notes into the
    subscriber email or a public page must fail here."""
    from ai_news.digest import render_issue_html, render_issue_text
    from server import schemas
    from server.templates import render_issue_body

    marker = "OPS-NOTE-MARKER-8f3a"
    issue = _issue(ops_notes=[
        {"stage": "x-api", "message": marker, "count": 1, "at": "20:31 UTC"},
    ])
    for rendered in (
        render_issue_text(issue, []),
        render_issue_html(issue, []),
        render_issue_body(issue, []),
    ):
        assert marker not in rendered
    # And the public API schemas carry no such field at all.
    for model in (schemas.LatestIssue, schemas.ArchiveResponse):
        assert "ops_notes" not in model.model_fields


def test_preview_omits_header_over_exotic_only_notes():
    """A stored ops_notes holding no dict entries must not render a bare
    OPERATIONAL NOTES header with no body (it would read as a bug)."""
    _, text = render_preview(
        _issue(ops_notes=["not-a-dict"]), [], deadline=DEADLINE,
        subscriber_count=1, token="tok",
    )
    assert "OPERATIONAL NOTES" not in text
