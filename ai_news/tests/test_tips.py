"""Tests for the maintainer-tips channel: the inbound webhook
(server/tips_routes.py), the extraction step (pipeline/tips.py), and the
maintainer_pick plumbing through assembly.

All offline: the StubProvider's deterministic extract_tips (regex links +
slug titles) stands in for the live web_fetch-using call.
"""

import hashlib
import hmac
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from ai_news import config
from ai_news.llm.provider import (
    AssembleCandidate,
    StubProvider,
    _deterministic_tip_extracts,
    _tip_title_from_url,
)
from ai_news.models import Item, ItemStatus, TipSubmission
from ai_news.pipeline.tips import process_tips

# --- webhook ------------------------------------------------------------------


def _sqlite_count(db_file, table: str) -> int:
    con = sqlite3.connect(db_file)
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def _signed(ts: str, tok: str = "abc", key: bytes = b"secret") -> dict:
    sig = hmac.new(key, f"{ts}{tok}".encode(), hashlib.sha256).hexdigest()
    return {"timestamp": ts, "token": tok, "signature": sig}


def _spf_headers(result: str = "Pass") -> str:
    return json.dumps([["X-Mailgun-Spf", result], ["Subject", "Fwd: cool"]])


def _tip_payload(
    sender="Hunter <hunter@example.com>", spf="Pass", envelope=None
) -> dict:
    """``sender`` fills the From header; ``envelope`` the SMTP envelope
    (Mailgun's ``sender`` field) — defaults to the same address, the honest
    case. Pass them separately to model a forged From."""
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Fwd: big model news",
        "from": sender,
        "sender": envelope if envelope is not None else sender,
        "body-plain": "check this out https://example.com/story",
        "message-headers": _spf_headers(spf),
    })
    return payload


def test_tips_webhook_stores_submission(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.com"])
    r = client.post("/webhooks/tips", data=_tip_payload())
    assert r.status_code == 200 and r.json()["ok"] is True
    db_file = tmp_path / "test.db"
    assert _sqlite_count(db_file, "tip_submissions") == 1
    assert _sqlite_count(db_file, "contact_messages") == 0


def test_tips_webhook_sender_match_is_normalized(client, tmp_path, monkeypatch):
    """Case (and gmail-style alias) differences must not lock the maintainer out."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.com"])
    r = client.post("/webhooks/tips", data=_tip_payload(sender="HUNTER@Example.COM"))
    assert r.status_code == 200
    assert _sqlite_count(tmp_path / "test.db", "tip_submissions") == 1


def test_tips_webhook_rejects_bad_signature(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    r = client.post("/webhooks/tips", data={
        "timestamp": "1700000000", "token": "tok", "signature": "deadbeef",
        "from": "hunter@example.com", "body-plain": "https://example.com",
    })
    assert r.status_code == 403


def test_tips_webhook_unallowlisted_sender_is_contact_only(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.com"])
    r = client.post("/webhooks/tips", data=_tip_payload(sender="Mallory <m@evil.com>"))
    assert r.status_code == 200  # acknowledged (no Mailgun retry), but not a tip
    db_file = tmp_path / "test.db"
    assert _sqlite_count(db_file, "tip_submissions") == 0
    assert _sqlite_count(db_file, "contact_messages") == 1


def test_tips_webhook_spf_fail_is_contact_only(client, tmp_path, monkeypatch):
    """An envelope that matches the allowlist but fails SPF is treated as spoofed."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.com"])
    r = client.post("/webhooks/tips", data=_tip_payload(spf="Fail"))
    assert r.status_code == 200
    db_file = tmp_path / "test.db"
    assert _sqlite_count(db_file, "tip_submissions") == 0
    assert _sqlite_count(db_file, "contact_messages") == 1


def test_tips_webhook_forged_from_with_foreign_envelope_is_contact_only(
    client, tmp_path, monkeypatch
):
    """The SPF-alignment gap: an attacker mails from their OWN domain (whose SPF
    passes for THEIR envelope) with a forged maintainer From header. The
    envelope allowlist must catch it — SPF only ever authenticated the
    attacker's domain, not the displayed address."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.com"])
    r = client.post("/webhooks/tips", data=_tip_payload(
        sender="Hunter <hunter@example.com>",  # forged displayed From
        envelope="bounce@attacker.example",     # their real, SPF-passing domain
        spf="Pass",
    ))
    assert r.status_code == 200
    db_file = tmp_path / "test.db"
    assert _sqlite_count(db_file, "tip_submissions") == 0
    assert _sqlite_count(db_file, "contact_messages") == 1


def test_tips_webhook_missing_envelope_is_contact_only(client, tmp_path, monkeypatch):
    """No envelope sender (null MAIL FROM) → fail closed: real maintainer mail
    always carries one, and without it SPF anchored nothing."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.com"])
    payload = _tip_payload(envelope="")
    r = client.post("/webhooks/tips", data=payload)
    assert r.status_code == 200
    db_file = tmp_path / "test.db"
    assert _sqlite_count(db_file, "tip_submissions") == 0
    assert _sqlite_count(db_file, "contact_messages") == 1


def test_tips_webhook_rejects_stale_timestamp(client, monkeypatch):
    """A correctly-signed but old request is rejected (replay protection)."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_MAX_AGE_SECONDS", 900)
    stale = _signed(str(int(time.time()) - 5000))
    stale.update({"from": "hunter@example.com", "sender": "hunter@example.com",
                  "body-plain": "https://example.com"})
    r = client.post("/webhooks/tips", data=stale)
    assert r.status_code == 403


def test_clamp_body_cuts_at_whitespace():
    """A hard slice could bisect a URL at the cap, and the extractor would then
    surface a broken prefix as a candidate link."""
    from server.tips_routes import _MAX_BODY, _clamp_body

    body = "x " * 9970 + "see https://example.com/a-very-long-story-path-name"
    clamped = _clamp_body(body)
    assert len(clamped) <= _MAX_BODY
    # The URL either survived whole or was dropped whole — never torn.
    assert ("https://example.com/a-very-long-story-path-name" in clamped
            or "https://" not in clamped)
    assert _clamp_body("short") == "short"


def test_tips_webhook_fail_closed_without_signing_key(client, tmp_path, monkeypatch):
    """No signing key → anyone could POST; mail is kept as a contact note only."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "")
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.com"])
    r = client.post("/webhooks/tips", data={
        "from": "hunter@example.com",
        "subject": "Fwd: x",
        "body-plain": "https://example.com/story",
    })
    assert r.status_code == 200
    db_file = tmp_path / "test.db"
    assert _sqlite_count(db_file, "tip_submissions") == 0
    assert _sqlite_count(db_file, "contact_messages") == 1


# --- deterministic extraction ---------------------------------------------------


def test_deterministic_extract_pulls_links_and_titles():
    subs = [{
        "id": "s1", "sender": "h@x.com", "subject": "Fwd: two things",
        "body": (
            "look at https://x.com/karpathy/status/12345 and\n"
            "https://lab.example.com/blog/gpt-6-announced."
        ),
    }]
    out = _deterministic_tip_extracts(subs)
    assert [e.url for e in out] == [
        "https://x.com/karpathy/status/12345",
        "https://lab.example.com/blog/gpt-6-announced",  # trailing "." stripped
    ]
    assert out[0].title == "Post by @karpathy on X"
    assert "gpt 6 announced" in out[1].title
    assert all(e.submission_id == "s1" for e in out)


def test_deterministic_extract_dedupes_repeated_url():
    subs = [{"id": "s1", "body": "https://a.com/x https://a.com/x", "subject": ""}]
    assert len(_deterministic_tip_extracts(subs)) == 1


def test_tip_title_from_url_numeric_slug_falls_back_to_host():
    assert _tip_title_from_url("https://news.example.com/2026/07/03/98765") == (
        "Link from news.example.com"
    )


def test_tip_title_from_url_x_share_link_is_generic():
    # "x.com/i/web/status/…" puts a route word, not a handle, first.
    assert _tip_title_from_url("https://x.com/i/web/status/12345") == "Post on X"


# --- process_tips ----------------------------------------------------------------


async def _add_tip(session, body: str, sender="hunter@example.com") -> TipSubmission:
    tip = TipSubmission(sender=sender, subject="Fwd: tip", body=body)
    session.add(tip)
    await session.flush()
    return tip


async def test_process_tips_creates_pick_item(session):
    tip = await _add_tip(session, "https://lab.example.com/blog/frontier-eval-results")
    summary = await process_tips(session, StubProvider())
    assert summary == {"submissions": 1, "items": 1}

    item = (
        await session.execute(
            select(Item).where(Item.url == "https://lab.example.com/blog/frontier-eval-results")
        )
    ).scalars().one()
    assert item.maintainer_pick is True
    assert item.status == ItemStatus.SCORED
    assert item.relevance_score >= config.TIPS_ITEM_SCORE
    assert item.relevance_reason  # populated (scorer or the default line)
    assert tip.consumed_at is not None
    assert tip.result["items"][0]["item_id"] == str(item.id)


async def test_process_tips_flags_tweet_tip_as_quick_take(session):
    """A tipped X status defaults to the Quick Takes pool (2026-08-18 review:
    'when I send a tip to a tweet, you should consider if it's a Quick Take').
    The flag is a routing hint — the pick stays a news candidate too — and a
    non-tweet tip is untouched."""
    await _add_tip(
        session,
        "https://x.com/someone/status/12345?s=20 and "
        "https://lab.example.com/blog/frontier-eval-results",
    )
    await process_tips(session, StubProvider())
    tweet = (await session.execute(
        select(Item).where(Item.url.like("https://x.com/%")))).scalars().one()
    article = (await session.execute(
        select(Item).where(Item.url.like("https://lab.example.com/%")))).scalars().one()
    assert tweet.quick_take is True
    assert tweet.maintainer_pick is True
    assert article.quick_take is not True
    assert article.maintainer_pick is True


async def test_process_tips_boosts_existing_low_scored_item(session):
    old = datetime.now(timezone.utc) - timedelta(days=10)
    existing = Item(
        url="https://a.com/story", title="Some story", status=ItemStatus.SCORED,
        relevance_score=20, fetched_at=old,
    )
    session.add(existing)
    await session.flush()

    await _add_tip(session, "please include https://a.com/story")
    summary = await process_tips(session, StubProvider())
    assert summary["items"] == 1

    items = (
        await session.execute(select(Item).where(Item.url == "https://a.com/story"))
    ).scalars().all()
    assert len(items) == 1  # boosted, not duplicated
    assert items[0].maintainer_pick is True
    assert items[0].relevance_score == config.TIPS_ITEM_SCORE
    # Re-surfaced into the assembly candidate window (which filters on fetched_at).
    assert items[0].fetched_at > old


async def test_process_tips_resurrects_dropped_item(session):
    session.add(Item(url="https://a.com/dropped", title="Binned", status=ItemStatus.DROPPED,
                     relevance_score=10))
    await session.flush()
    await _add_tip(session, "https://a.com/dropped")
    await process_tips(session, StubProvider())
    item = (
        await session.execute(select(Item).where(Item.url == "https://a.com/dropped"))
    ).scalars().one()
    assert item.status == ItemStatus.SCORED
    assert item.maintainer_pick is True


async def test_process_tips_leaves_item_already_in_issue(session):
    from ai_news.models import Issue, IssueStatus

    issue = Issue(run_date=config.editorial_today(), status=IssueStatus.SENT)
    session.add(issue)
    await session.flush()
    session.add(Item(url="https://a.com/ran", title="Already ran",
                     status=ItemStatus.INCLUDED, issue_id=issue.id))
    await session.flush()

    tip = await _add_tip(session, "https://a.com/ran")
    summary = await process_tips(session, StubProvider())
    assert summary["items"] == 0
    item = (
        await session.execute(select(Item).where(Item.url == "https://a.com/ran"))
    ).scalars().one()
    assert item.maintainer_pick is False  # untouched
    assert tip.consumed_at is not None  # still consumed (won't retry forever)


async def test_process_tips_leaves_item_already_carded(session):
    """A tipped post a sent edition already ran as a Quick-Take card (INCLUDED,
    no issue_id — the send-time marking) is moot like a story that ran: not
    flagged, not re-dated into the pool (2026-09-17)."""
    from datetime import datetime, timedelta, timezone

    old = datetime.now(timezone.utc) - timedelta(days=5)
    session.add(Item(url="https://x.com/someone/status/99", title="Carded post",
                     status=ItemStatus.INCLUDED, fetched_at=old, quick_take=True))
    await session.flush()

    tip = await _add_tip(session, "https://x.com/someone/status/99")
    summary = await process_tips(session, StubProvider())
    assert summary["items"] == 0
    item = (await session.execute(
        select(Item).where(Item.url == "https://x.com/someone/status/99"))).scalars().one()
    assert item.status == ItemStatus.INCLUDED
    assert item.maintainer_pick is False
    assert item.fetched_at.replace(tzinfo=timezone.utc) == old
    assert tip.consumed_at is not None
    # ...but the maintainer is told where they read (OPERATIONAL NOTES) —
    # before, the re-forward re-surfaced the post as a pick; now the reply
    # channel is the way to run it as a story.
    from ai_news.anomalies import drain_anomalies
    notes = [n for n in drain_anomalies() if n["stage"] == "tips"]
    assert len(notes) == 1 and "reply to the preview" in notes[0]["message"]


async def test_process_tips_no_link_consumes_quietly(session):
    tip = await _add_tip(session, "hey, saw something cool today, no link sorry")
    summary = await process_tips(session, StubProvider())
    assert summary == {"submissions": 1, "items": 0}
    assert tip.consumed_at is not None


async def test_process_tips_idempotent(session):
    await _add_tip(session, "https://a.com/one")
    await process_tips(session, StubProvider())
    summary2 = await process_tips(session, StubProvider())
    assert summary2 == {"submissions": 0, "items": 0}


async def test_process_tips_caps_links_per_submission(session, monkeypatch):
    monkeypatch.setattr(config, "TIPS_MAX_LINKS", 2)
    await _add_tip(session, " ".join(f"https://a.com/{i}" for i in range(5)))
    summary = await process_tips(session, StubProvider())
    assert summary["items"] == 2


# --- assembly plumbing -----------------------------------------------------------


async def test_stub_assembly_puts_pick_first():
    pick = AssembleCandidate(item_id="p", title="Maintainer's story", url="https://p",
                             relevance_score=90, maintainer_pick=True)
    others = [
        AssembleCandidate(item_id=f"o{i}", title=f"Big story {i}", url=f"https://o{i}",
                          relevance_score=95 + i)
        for i in range(3)
    ]
    result = await StubProvider().assemble(others + [pick], recent=[], target=3)
    assert result.items[0].item_id == "p"


def test_assembly_prompt_carries_maintainer_pick_flag():
    from ai_news.llm import prompts

    base = {"item_id": "1", "title": "T", "url": "https://u", "relevance_score": 90}
    with_pick = prompts.format_assembly_user_prompt(
        [{**base, "maintainer_pick": True}], recent=[], target=3
    )
    without = prompts.format_assembly_user_prompt([base], recent=[], target=3)
    assert "MAINTAINER PICK" in with_pick
    assert "MAINTAINER PICK" not in without
    assert "# Maintainer picks" in prompts.ASSEMBLY_SYSTEM_PROMPT


def test_quick_take_candidate_line_carries_maintainer_pick_flag():
    """A tipped tweet lands in the card pool quick-take-flagged; the pool line
    must show the MAINTAINER PICK flag so the editor applies the tip default
    to the card, not just the news slot."""
    from ai_news.llm import prompts

    qt = {"item_id": "2", "title": "Tweet", "url": "https://x.com/a/status/1",
          "author": "@a", "maintainer_pick": True}
    out = prompts.format_assembly_user_prompt(
        [], recent=[], target=3, quick_take_candidates=[qt]
    )
    assert "QUICK-TAKE CANDIDATES" in out
    assert "MAINTAINER PICK" in out
    plain = prompts.format_assembly_user_prompt(
        [], recent=[], target=3, quick_take_candidates=[{**qt, "maintainer_pick": False}]
    )
    assert "MAINTAINER PICK" not in plain


async def test_assemble_issue_includes_tip(session):
    """End-to-end through the pipeline stages: a tip becomes an included item."""
    from ai_news.pipeline.assemble import assemble_issue

    await _add_tip(session, "https://lab.example.com/blog/frontier-eval-results")
    await process_tips(session, StubProvider())
    issue = await assemble_issue(session, StubProvider())
    urls = (
        await session.execute(select(Item.url).where(Item.issue_id == issue.id))
    ).scalars().all()
    assert "https://lab.example.com/blog/frontier-eval-results" in urls


async def test_run_daily_runs_tips_step(session, monkeypatch):
    async def _noop_seed(_s):
        return 0

    monkeypatch.setattr("ai_news.pipeline.run.ensure_sources_seeded", _noop_seed)
    await _add_tip(session, "https://lab.example.com/big-news")
    from ai_news.pipeline.run import run_daily

    summary = await run_daily(session)
    assert summary.tips == {"submissions": 1, "items": 1}
    assert summary.issue_item_count >= 1


async def test_rejected_tip_flagged_in_preview_appendix(session):
    from ai_news.pipeline.review import _render_rejected_section

    item = Item(url="https://a.com/tip", title="The tipped story",
                status=ItemStatus.SCORED, relevance_score=90, maintainer_pick=True)
    session.add(item)
    await session.flush()
    text = _render_rejected_section([item])
    assert "YOUR TIP" in text


async def test_dropped_tweet_tip_tagged_in_quick_take_appendix(session):
    """A tweet tip routes to the Quick-Take pool (quick_take=True) — and, since
    the flag is a routing hint, not a wall (2026-09-02: the revise pool mirrors
    assembly's rule), the score-90 pick sits in the REJECTED STORIES pool too.
    The YOUR TIP tag must follow it into the QUICK TAKE CANDIDATES appendix, or
    the maintainer's own tip becomes an anonymous line when the editor doesn't
    card it. Goes through the real pool queries, not hand-built lists."""
    from ai_news.models import Issue
    from ai_news.pipeline.review import (
        _candidate_items,
        _quick_take_candidate_items,
        _render_quick_take_candidates_section,
    )

    await _add_tip(session, "https://x.com/someone/status/12345?s=20")
    await process_tips(session, StubProvider())
    issue = Issue(run_date=datetime.now(timezone.utc).date(), subject="Digest: x")
    session.add(issue)
    await session.flush()

    # In BOTH pools: the routing hint doesn't wall it out of the news pool
    # (score 90 clears the threshold), and it lands in the QT pool.
    assert any(it.url.startswith("https://x.com/")
               for it in await _candidate_items(session))
    quick = await _quick_take_candidate_items(session)
    assert any(it.url.startswith("https://x.com/") for it in quick)
    text = _render_quick_take_candidates_section(issue, quick)
    assert "YOUR TIP" in text


def test_revise_quick_take_candidate_line_carries_maintainer_pick_flag():
    """The revise pass's pool mirrors assembly's: on a reply like 'include my
    tip as a Quick Take' the editor must see which pool entry IS the tip."""
    from ai_news.llm import prompts

    qt = {"item_id": "2", "title": "Tweet", "url": "https://x.com/a/status/1",
          "maintainer_pick": True}
    out = prompts.format_revise_user_prompt(
        "Digest: x", [], [], recent=[], feedback="card my tip",
        quick_take_candidates=[qt],
    )
    assert "QUICK-TAKE CANDIDATES" in out
    assert "MAINTAINER PICK" in out
    plain = prompts.format_revise_user_prompt(
        "Digest: x", [], [], recent=[], feedback="card my tip",
        quick_take_candidates=[{**qt, "maintainer_pick": False}],
    )
    assert "MAINTAINER PICK" not in plain


# --- shortlink resolution ---------------------------------------------------------


def _inject_base_transport(monkeypatch, handler):
    """Route sources.base's httpx.AsyncClient through a MockTransport."""
    import httpx

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real(*args, **kwargs)

    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", factory)


def test_is_shortlink():
    from ai_news.sources.base import is_shortlink

    assert is_shortlink("https://t.co/vMCjodjicC")
    assert is_shortlink("https://www.bit.ly/abc")
    assert not is_shortlink("https://x.com/a/status/9")
    assert not is_shortlink("https://openai.com/index/gpt-live/")
    assert not is_shortlink("not a url")


async def test_resolve_short_urls_follows_redirects(monkeypatch):
    """t.co 301s resolve to the destination; chains through a second shortener
    are followed; the destination host itself is never fetched; a failed
    resolution is simply absent; non-shortener URLs are ignored."""
    import httpx

    from ai_news.sources.base import resolve_short_urls

    def handler(request):
        url = str(request.url)
        if url == "https://t.co/abc":
            return httpx.Response(
                301, headers={"location": "https://openai.com/index/introducing-gpt-live/"}
            )
        if url == "https://t.co/chain":
            return httpx.Response(302, headers={"location": "https://bit.ly/xyz"})
        if url == "https://bit.ly/xyz":
            return httpx.Response(301, headers={"location": "https://example.com/story"})
        if url == "https://t.co/dead":
            return httpx.Response(404)
        if url == "https://t.co/loop":
            return httpx.Response(301, headers={"location": "https://t.co/loop"})
        raise AssertionError(f"unexpected fetch: {url}")  # destinations stay unfetched

    _inject_base_transport(monkeypatch, handler)
    out = await resolve_short_urls([
        "https://t.co/abc",
        "https://t.co/chain",
        "https://t.co/dead",
        "https://t.co/loop",  # self-referential: exhausts hops still on a shortener
        "https://openai.com/index/other",  # not a shortener — never touched
    ])
    assert out == {
        "https://t.co/abc": "https://openai.com/index/introducing-gpt-live/",
        "https://t.co/chain": "https://example.com/story",
    }


async def test_resolve_short_urls_no_shortlinks_no_network(monkeypatch):
    from ai_news.sources.base import resolve_short_urls

    def handler(request):  # pragma: no cover - must not run
        raise AssertionError("no request expected")

    _inject_base_transport(monkeypatch, handler)
    assert await resolve_short_urls(["https://x.com/a/status/9"]) == {}


def test_deterministic_extract_applies_resolution():
    resolved = {"https://t.co/abc": "https://openai.com/index/introducing-gpt-live/"}
    subs = [{"id": "1", "subject": "", "body": "look https://t.co/abc"}]
    out = _deterministic_tip_extracts(subs, resolved)
    assert out[0].url == "https://openai.com/index/introducing-gpt-live/"
    # Slug title from the destination, not "Link from t.co".
    assert "introducing gpt live" in out[0].title


def test_deterministic_extract_dedupes_shortlink_against_destination():
    resolved = {"https://t.co/abc": "https://openai.com/index/introducing-gpt-live/"}
    subs = [{
        "id": "1", "subject": "",
        "body": "https://t.co/abc aka https://openai.com/index/introducing-gpt-live/",
    }]
    assert len(_deterministic_tip_extracts(subs, resolved)) == 1


# --- candidate-window freshness (the one shared standard) -------------------------


async def test_tip_lapses_with_the_standard_candidate_window(session):
    """No special tip expiry: a pick simply ages out of CANDIDATE_WINDOW_DAYS
    like every other item (re-forwarding re-dates it via process_tips)."""
    from ai_news.pipeline.assemble import assemble_issue

    now = datetime.now(timezone.utc)
    stale = Item(url="https://a.com/old-tip", title="Old tip",
                 status=ItemStatus.SCORED, relevance_score=90,
                 maintainer_pick=True,
                 fetched_at=now - timedelta(days=config.CANDIDATE_WINDOW_DAYS, hours=1))
    fresh = Item(url="https://a.com/fresh-tip", title="Fresh tip",
                 status=ItemStatus.SCORED, relevance_score=90,
                 maintainer_pick=True, fetched_at=now)
    session.add_all([stale, fresh])
    await session.flush()

    issue = await assemble_issue(session, StubProvider())
    urls = (
        await session.execute(select(Item.url).where(Item.issue_id == issue.id))
    ).scalars().all()
    assert "https://a.com/fresh-tip" in urls
    assert "https://a.com/old-tip" not in urls
    # Lapsed, not expired: still SCORED + flagged, just out of the window.
    assert stale.status == ItemStatus.SCORED
    assert stale.maintainer_pick is True


async def test_process_tips_flags_lw_quicktake_as_quick_take(session):
    """A tipped LessWrong Quick Take (comment permalink) defaults to the Quick
    Takes section like a tipped tweet (2026-08-23 — only X URLs got the flag,
    so a tipped take ran as a story); an ordinary LW *post* tip is untouched."""
    await _add_tip(
        session,
        "https://www.lesswrong.com/posts/HbkNAy/wei-dai-s-shortform?commentId=Fcnjg "
        "and https://www.lesswrong.com/posts/abc123/some-full-post",
    )
    await process_tips(session, StubProvider())
    take = (await session.execute(
        select(Item).where(Item.url.like("%commentId%")))).scalars().one()
    post = (await session.execute(
        select(Item).where(Item.url.like("%some-full-post%")))).scalars().one()
    assert take.quick_take is True
    assert take.maintainer_pick is True
    assert post.quick_take is not True
    assert post.maintainer_pick is True


# --- 2026-09-02: a link-bearing tip that yields nothing is reviewer-visible --


async def test_process_tips_notes_anomaly_when_links_yield_nothing(session):
    """Consume-on-empty stays (a deterministic fallback would admit footer /
    unsubscribe links as score-90 picks), but a mail that carried links and
    produced no candidate must reach the preview's OPERATIONAL NOTES — the
    maintainer's fix is a re-forward, and they can't know to do that from a
    journald-only WARNING. Composed text only: a count, never the URL."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import TipExtract

    class _Empty(StubProvider):
        async def extract_tips(self, submissions):
            return []

    tip = await _add_tip(
        session,
        "two links: https://a.example.com/story and https://b.example.com/post.",
    )
    summary = await process_tips(session, _Empty())
    assert summary == {"submissions": 1, "items": 0}
    assert tip.consumed_at is not None  # still consumed, never retried daily
    notes = drain_anomalies()
    assert [(n["stage"], n["message"]) for n in notes] == [(
        "tips",
        "A forwarded tip with 2 link(s) produced no candidate item — "
        "re-forward it to retry",
    )]
    assert "example.com" not in notes[0]["message"]

    # Extraction that only yields unusable URLs is the same outcome.
    class _Junk(StubProvider):
        async def extract_tips(self, submissions):
            return [TipExtract(submission_id=str(submissions[0]["id"]), url="notaurl",
                               title="x", summary="", source_name="")]

    await _add_tip(session, "see https://c.example.com/x")
    assert (await process_tips(session, _Junk()))["items"] == 0
    assert [n["message"] for n in drain_anomalies()] == [
        "A forwarded tip with 1 link(s) produced no candidate item — "
        "re-forward it to retry"
    ]

    # The count is capped at TIPS_MAX_LINKS: the extractor never considers
    # more, and a forwarded newsletter's 34 footer/tracking links would put a
    # number in OPERATIONAL NOTES that matches nothing the reviewer can act on.
    from ai_news import config

    many = " ".join(f"https://n{i}.example.com/p" for i in range(config.TIPS_MAX_LINKS + 2))
    await _add_tip(session, f"newsletter: {many}")
    assert (await process_tips(session, _Empty()))["items"] == 0
    assert [n["message"] for n in drain_anomalies()] == [
        f"A forwarded tip with {config.TIPS_MAX_LINKS}+ link(s) produced no "
        "candidate item — re-forward it to retry"
    ]


async def test_process_tips_stays_quiet_for_linkless_and_moot_tips(session):
    """An ordinary linkless mail is not an anomaly, and neither is a link the
    pipeline already placed in an issue (the tip is moot, not failed)."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.models import Issue, IssueStatus

    await _add_tip(session, "hey, saw something cool today, no link sorry")
    assert (await process_tips(session, StubProvider()))["items"] == 0
    assert drain_anomalies() == []

    issue = Issue(run_date=config.editorial_today(), status=IssueStatus.SENT)
    session.add(issue)
    await session.flush()
    session.add(Item(url="https://a.com/ran-again", title="Already ran",
                     status=ItemStatus.INCLUDED, issue_id=issue.id))
    await session.flush()
    await _add_tip(session, "https://a.com/ran-again")
    assert (await process_tips(session, StubProvider()))["items"] == 0
    assert drain_anomalies() == []


def test_strip_tracking_params():
    """Trackers off, everything else byte-identical (the URL dedup compares
    stored strings, so a normaliser that re-encoded would fork the history)."""
    from ai_news.sources.base import strip_tracking_params as strip

    reuters = ("https://www.reuters.com/legal/litigation/us-china-ai-2026-09-04/"
               "?taid=6a9b3168&utm_campaign=trueAnthem:+Trending+Content"
               "&utm_medium=trueAnthem&utm_source=twitter")
    assert strip(reuters) == "https://www.reuters.com/legal/litigation/us-china-ai-2026-09-04/"
    # Functional params survive in their exact bytes and order; case-insensitive keys.
    assert strip("https://a.com/p?id=3&UTM_Source=rss&v=a+b") == "https://a.com/p?id=3&v=a+b"
    assert strip("https://a.com/p?fbclid=1&keep=1#sec") == "https://a.com/p?keep=1#sec"
    # The fragment survives an emptied query (Manifold's #swing- URLs key on it).
    assert strip("https://m.example/q?utm_source=x#swing-2026-09-06") == \
        "https://m.example/q#swing-2026-09-06"
    # x.com share tokens are junk on x.com only — "s"/"t" are real params elsewhere.
    assert strip("https://x.com/u/status/1?s=20&t=abc") == "https://x.com/u/status/1"
    assert strip("https://b.com/search?s=20&t=abc") == "https://b.com/search?s=20&t=abc"
    # Untouched input is the SAME string, not an equal one.
    clean = "https://a.com/p?v=abc"
    assert strip(clean) is clean
    assert strip("https://a.com/p") == "https://a.com/p"
    assert strip("") == "" and strip(None) is None
    # A backslash artifact (a model's escaped JSON, a scraped href) is never a
    # real URL character: 2026-10-06 stored mistral.ai/news/mistral-large-4/\\.
    assert strip("https://mistral.ai/news/mistral-large-4/\\") == "https://mistral.ai/news/mistral-large-4/"
    assert strip("https:\\/\\/a.com\\/p?utm_source=x") == "https://a.com/p"
