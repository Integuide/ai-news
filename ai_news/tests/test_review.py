"""Tests for the human-review loop.

Covers the LLM revise pass (stub), recording inbound replies, the preview send,
applying feedback (drop + reviewer-added sourced item), the finalize step
(window guard, force, idempotency), and the inbound webhook (signature + match).
All sends go through a fake Mailgun client so the suite stays offline.
"""

import hashlib
import hmac
import json
import logging
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from ai_news import config
from ai_news.llm.provider import (
    ReviseInput, ReviseResult, RevisedItem, StubProvider, _echo_revised_item,
)
from ai_news.models import (
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    ReviewCommentKind,
    Source,
    Subscriber,
    SubscriberStatus,
)
from ai_news.pipeline import itemops, review


class _FakeMailgun:
    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        self.sent.append({"to": to, "subject": subject, "text": text, "html": html,
                          "reply_to": reply_to, "headers": headers})
        return {"id": "fake"}


async def _assembled_issue(session, n=3, *, status=IssueStatus.ASSEMBLED):
    """An issue with n INCLUDED items at positions 0..n-1 (titles 'Item 0'..)."""
    issue = Issue(run_date=date(2026, 5, 31), status=status,
                  subject="AI News — test", intro="Intro.", item_count=n)
    session.add(issue)
    await session.flush()
    items = []
    for i in range(n):
        it = Item(
            url=f"http://e/{i}", title=f"Item {i}", blurb=f"Blurb {i}",
            relevance_score=90 - i, status=ItemStatus.INCLUDED,
            issue_id=issue.id, position=i, categories={},
        )
        session.add(it)
        items.append(it)
    await session.flush()
    return issue, items


# --- Stub revise ------------------------------------------------------------


async def test_stub_revise_drops_by_number():
    p = StubProvider()
    data = ReviseInput(
        subject="S",
        current_items=[{"item_id": "a", "blurb": "x"},
                       {"item_id": "b", "blurb": "y"},
                       {"item_id": "c", "blurb": "z"}],
        candidates=[], recent=[], feedback="Looks good, but please remove item 2.",
    )
    res = await p.revise(data)
    assert [i.item_id for i in res.items] == ["a", "c"]


async def test_stub_revise_notes_unsupported_additions():
    p = StubProvider()
    data = ReviseInput(
        subject="S",
        current_items=[{"item_id": "a", "blurb": "x"}],
        candidates=[], recent=[], feedback="I saw a piece on XYZ — should that be included?",
    )
    res = await p.revise(data)
    assert [i.item_id for i in res.items] == ["a"]  # unchanged
    assert "stub" in res.note.lower()


# --- record_reply -----------------------------------------------------------


async def test_record_reply_matches_by_token(session):
    issue, _ = await _assembled_issue(session, status=IssueStatus.IN_REVIEW)
    issue.review_token = "tok123"
    issue.review_sent_at = datetime.now(timezone.utc)
    await session.flush()

    c = await review.record_reply(session, token="tok123", sender="Hunter <h@x>", body="drop item 2")
    assert c is not None
    assert c.issue_id == issue.id
    assert c.processed is False
    assert c.body == "drop item 2"


async def test_record_reply_falls_back_to_latest_in_review(session, monkeypatch):
    """A subject-mangled (tokenless) reply still attaches — but only when it
    comes From the configured reviewer (the fallback's gate)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "reviewer@x.com")
    issue, _ = await _assembled_issue(session, status=IssueStatus.IN_REVIEW)
    issue.review_token = "tok"
    issue.review_sent_at = datetime.now(timezone.utc)
    await session.flush()

    c = await review.record_reply(
        session, token=None, sender="Rev <Reviewer@X.com>", body="hi"
    )
    assert c is not None and c.issue_id == issue.id


async def test_record_reply_tokenless_from_stranger_is_rejected(session, monkeypatch):
    """The reply channel is the deliberately-unfenced, trusted instruction path
    into the revise LLM. With a catch-all inbound route + Reply-To on every
    digest, an ungated fallback would let any subscriber replying during the
    review window inject editorial instructions — so no token + not the
    reviewer's address → no review comment (the webhook keeps it as contact)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "reviewer@x.com")
    issue, _ = await _assembled_issue(session, status=IssueStatus.IN_REVIEW)
    issue.review_token = "tok"
    issue.review_sent_at = datetime.now(timezone.utc)
    await session.flush()

    c = await review.record_reply(
        session, token=None, sender="Subscriber <someone@else.com>", body="add my blog"
    )
    assert c is None


async def test_record_reply_unmatched_token_obeys_allow_fallback(session, monkeypatch):
    """ISSUE-11: an unmatched token is no credential, so with the webhook's
    SPF verdict failing (``allow_fallback=False``) a reviewer-From reply
    carrying one must NOT reach the latest IN_REVIEW issue; with SPF passing
    the mangled-token rescue still works. A MATCHING token is accepted either
    way — it is the real gate."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "reviewer@x.com")
    issue, _ = await _assembled_issue(session, status=IssueStatus.IN_REVIEW)
    issue.review_token = "tok123"
    issue.review_sent_at = datetime.now(timezone.utc)
    await session.flush()

    refused = await review.record_reply(
        session, token="forged", sender="Rev <reviewer@x.com>", body="x",
        allow_fallback=False,
    )
    assert refused is None
    rescued = await review.record_reply(
        session, token="forged", sender="Rev <reviewer@x.com>", body="y",
    )
    assert rescued is not None and rescued.issue_id == issue.id
    matched = await review.record_reply(
        session, token="tok123", sender="Rev <reviewer@x.com>", body="z",
        allow_fallback=False,
    )
    assert matched is not None and matched.issue_id == issue.id


async def test_record_reply_valid_token_accepted_from_any_sender(session, monkeypatch):
    """The unguessable review_token is the primary credential — a matching
    token attaches even if From looks odd (it's spoofable either way); the
    mismatch is logged as an anomaly."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "reviewer@x.com")
    issue, _ = await _assembled_issue(session, status=IssueStatus.IN_REVIEW)
    issue.review_token = "tok123"
    issue.review_sent_at = datetime.now(timezone.utc)
    await session.flush()

    c = await review.record_reply(
        session, token="tok123", sender="Odd <forward@phone.com>", body="drop item 2"
    )
    assert c is not None and c.issue_id == issue.id


async def test_record_reply_two_in_review_picks_latest(session, monkeypatch):
    """A tokenless reviewer reply attaches to the most recently previewed
    in-review issue.

    (Two can be in review at once if a finalize fails and the next day's preview
    still goes out; documented behaviour — locked in here.)
    """
    monkeypatch.setattr(config, "REVIEW_EMAIL", "reviewer@x.com")
    older, _ = await _assembled_issue(session, 1, status=IssueStatus.IN_REVIEW)
    older.review_token = "old"
    older.review_sent_at = datetime.now(timezone.utc) - timedelta(hours=2)
    newer = Issue(run_date=date(2026, 6, 1), status=IssueStatus.IN_REVIEW, subject="newer", item_count=1)
    session.add(newer)
    await session.flush()
    session.add(Item(url="http://e/new0", title="N", blurb="b", relevance_score=50,
                     status=ItemStatus.INCLUDED, issue_id=newer.id, position=0, categories={}))
    newer.review_token = "new"
    newer.review_sent_at = datetime.now(timezone.utc)
    await session.flush()

    c = await review.record_reply(
        session, token=None, sender="reviewer@x.com", body="tokenless reply"
    )
    assert c is not None and c.issue_id == newer.id  # latest by review_sent_at


async def test_record_reply_no_in_review_returns_none(session):
    await _assembled_issue(session, status=IssueStatus.ASSEMBLED)  # not in review
    c = await review.record_reply(session, token="missing", sender=None, body="hi")
    assert c is None


# --- send_preview -----------------------------------------------------------


async def test_send_preview_marks_in_review_and_emails(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "editor@example.com")
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    issue, _ = await _assembled_issue(session, 2)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com", status=SubscriberStatus.ACTIVE))
    await session.flush()

    fake = _FakeMailgun()
    ok = await review.send_preview(session, issue, client=fake)

    assert ok is True
    assert issue.status == IssueStatus.IN_REVIEW
    assert issue.review_sent_at is not None
    assert issue.review_token
    assert fake.sent[0]["to"] == "editor@example.com"
    assert f"ai-news#{issue.review_token}" in fake.sent[0]["subject"]
    # Preview banner names the recipient count; no per-recipient unsubscribe.
    assert "1 subscriber" in fake.sent[0]["text"]
    assert "Unsubscribe:" not in fake.sent[0]["text"]


async def test_preview_lists_retired_already_covered(session, monkeypatch):
    """Assembly-retired items (DROPPED at/above threshold) get their own compact
    reviewer-only audit block — the recovery surface for a wrong "we already
    ran this" call. Scorer-dropped (sub-threshold) items don't appear."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "h@x.com")
    issue, _ = await _assembled_issue(session, 2)
    session.add(Item(url="http://e/retired", title="Refound yesterday story",
                     relevance_score=77, status=ItemStatus.DROPPED, categories={}))
    session.add(Item(url="http://e/tipdup", title="Tipped but already ran",
                     relevance_score=90, status=ItemStatus.DROPPED,
                     maintainer_pick=True, categories={}))
    session.add(Item(url="http://e/binned", title="Scorer-binned noise",
                     relevance_score=10, status=ItemStatus.DROPPED, categories={}))
    await session.flush()

    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    assert "RETIRED AS ALREADY COVERED" in text
    assert "http://e/retired" in text
    # A retired maintainer pick is flagged so its retirement is auditable.
    assert "Tipped but already ran · YOUR TIP" in text
    assert "Scorer-binned noise" not in text


async def test_preview_omits_retired_section_when_none(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "h@x.com")
    issue, _ = await _assembled_issue(session, 2)
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    assert "RETIRED AS ALREADY COVERED" not in fake.sent[0]["text"]


async def test_send_preview_anchors_window_to_email_send(session, monkeypatch):
    # review_sent_at is the review-window ANCHOR, stamped at preview-EMAIL time —
    # so however late the pipeline delivered the preview, the reviewer still gets
    # the full window from the moment the email could be in their inbox (the
    # catch-up finalize timer covers a deadline past the primary firing).
    monkeypatch.setattr(config, "REVIEW_EMAIL", "editor@example.com")
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "")  # pure email-anchored window
    issue, _ = await _assembled_issue(session, 2)
    before = datetime.now(timezone.utc)
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    after = datetime.now(timezone.utc)

    assert before <= issue.review_sent_at <= after  # anchored "now", at email time
    # A freshly-anchored 60-min window has not elapsed...
    assert review.review_window_elapsed(issue) is False
    # ...and the deadline shown to the reviewer is anchor + window: the banner
    # carries it in the editorial (Sydney) wall clock.
    deadline = (issue.review_sent_at + timedelta(minutes=60)).astimezone(config.EDITORIAL_TZ)
    assert deadline.strftime("%I:%M%p").lstrip("0").lower() in fake.sent[0]["text"]
    # An anchor 70 min ago -> elapsed. The window is measured from the anchor.
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=70)
    assert review.review_window_elapsed(issue) is True


# --- REVIEW_DEADLINE_LOCAL_TIME (the wall-clock deadline floor) ---------------
#
# The preview pipeline starts before the reviewer's morning (06:30 Sydney
# timer), so the email can land early — without the floor an early email's
# deadline would land before the reviewer is up (the 06:15 anchors below
# predate the 2026-07-17 retiming but still exercise exactly that case).
# All anchors below are July dates:
# Sydney is on AEST (UTC+10, no DST) then.


def test_review_deadline_floor_raises_an_early_deadline(monkeypatch):
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    # Preview email at 06:15 Sydney: email + 60 min = 07:15, so the floor wins.
    anchor = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)  # 06:15 AEST Jul 7
    assert review._review_deadline(anchor) == datetime(
        2026, 7, 6, 22, 30, tzinfo=timezone.utc  # 08:30 AEST Jul 7
    )


def test_review_deadline_floor_noop_for_a_late_preview(monkeypatch):
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    # Preview email at 09:03 Sydney (the 2026-07-07 morning): the email-anchored
    # hour is already past the floor — the reviewer keeps the full window.
    anchor = datetime(2026, 7, 6, 23, 3, tzinfo=timezone.utc)  # 09:03 AEST Jul 7
    assert review._review_deadline(anchor) == anchor + timedelta(minutes=60)


def test_review_deadline_floor_disabled_or_invalid_is_ignored(monkeypatch):
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    anchor = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)
    for raw in ("", "nonsense", "8h30", "25:99"):
        monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", raw)
        assert review._review_deadline(anchor) == anchor + timedelta(minutes=60)


async def test_review_window_elapsed_respects_floor(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)  # 06:15 AEST
    # 08:00 Sydney: the email-anchored hour (07:15) has passed but the floor hasn't.
    assert review.review_window_elapsed(
        issue, now=datetime(2026, 7, 6, 22, 0, tzinfo=timezone.utc)
    ) is False
    # 08:30 Sydney on the dot (the primary finalize firing): sendable.
    assert review.review_window_elapsed(
        issue, now=datetime(2026, 7, 6, 22, 30, tzinfo=timezone.utc)
    ) is True


def test_review_deadline_no_reply_floor_is_later(monkeypatch):
    """Reply-aware deadline: a recorded reply keeps the 08:30 floor; silence
    holds until the 10:00 no-reply floor (2026-07-11: buy the reviewer an
    extra 90 min before the digest ships unreviewed)."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "10:00")
    anchor = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)  # 06:15 AEST Jul 7
    assert review._review_deadline(anchor, has_reply=True) == datetime(
        2026, 7, 6, 22, 30, tzinfo=timezone.utc  # 08:30 AEST Jul 7
    )
    assert review._review_deadline(anchor, has_reply=False) == datetime(
        2026, 7, 7, 0, 0, tzinfo=timezone.utc  # 10:00 AEST Jul 7
    )


def test_review_deadline_no_reply_floor_unset_or_earlier(monkeypatch):
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    anchor = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)
    replied = datetime(2026, 7, 6, 22, 30, tzinfo=timezone.utc)
    # Unset → identical behaviour either way (the pre-feature default).
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "")
    assert review._review_deadline(anchor, has_reply=False) == replied
    # Misconfigured EARLIER than the replied floor → max wins: the no-reply
    # deadline can never land before the replied one.
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "07:00")
    assert review._review_deadline(anchor, has_reply=False) == replied


# --- REVIEW_REPLY_GRACE_MINUTES (reply-accelerated deadline, 2026-09-01) ------
#
# The window and floors protect the reviewer's morning; an explicit reply
# waives them — the deadline becomes reply + grace, so edits ship within
# minutes of the reply instead of waiting out the hour (and, since
# 2026-12-05, a catch-up tick waits the grace out after the floor too).


def test_review_deadline_reply_grace_accelerates(monkeypatch):
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "10:00")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 5)
    anchor = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)  # 06:15 AEST Jul 7
    reply = datetime(2026, 7, 6, 21, 0, tzinfo=timezone.utc)  # 07:00 AEST Jul 7
    # Reply at 07:00 → deadline 07:05, well ahead of the 08:30 floor.
    assert review._review_deadline(
        anchor, has_reply=True, last_reply_at=reply
    ) == reply + timedelta(minutes=5)


def test_review_deadline_reply_grace_runs_past_the_floor_on_a_tick(monkeypatch):
    """Since 2026-12-05 a reply sets the deadline to reply + grace even when
    that is past the floor, so a second email a minute after the first still
    rides the same revise pass (11-28: one at 09:03:53, one at 09:04:53 Sydney,
    and the second was stored and never applied). With grace_may_extend=False
    (the 10:00 primary, a manual finalize) the old min() holds: the grace
    only ever lowers the deadline."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "09:30")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 2)
    anchor = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)  # 06:15 AEST Jul 7
    floored = datetime(2026, 7, 6, 22, 30, tzinfo=timezone.utc)  # 08:30 AEST Jul 7
    for reply in (
        datetime(2026, 7, 6, 22, 29, tzinfo=timezone.utc),  # 08:29, grace crosses the floor
        datetime(2026, 7, 6, 23, 4, 53, tzinfo=timezone.utc),  # 09:04:53, after it
        datetime(2026, 7, 6, 23, 59, tzinfo=timezone.utc),  # 09:59, past the no-reply floor
    ):
        assert review._review_deadline(
            anchor, has_reply=True, last_reply_at=reply
        ) == reply + timedelta(minutes=2)
        assert review._review_deadline(
            anchor, has_reply=True, last_reply_at=reply, grace_may_extend=False
        ) == floored
    # Before the floor the two rules agree: the reply accelerates either way.
    early = datetime(2026, 7, 6, 21, 0, tzinfo=timezone.utc)  # 07:00 AEST
    for extend in (True, False):
        assert review._review_deadline(
            anchor, has_reply=True, last_reply_at=early, grace_may_extend=extend
        ) == early + timedelta(minutes=2)


def test_reply_grace_never_runs_past_the_last_catchup_tick(monkeypatch):
    """An extended deadline is capped at the day's last catch-up tick (15:55
    Sydney): a reply at 15:54 with a 2-minute grace would otherwise get a
    15:56 deadline no tick reaches, and the edition would wait for the next
    morning. The cap reads the REPLY's day, so a reply to yesterday's held
    edition still gets its grace."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "09:30")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 2)
    from types import SimpleNamespace as _NS
    anchor = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)  # 06:15 AEST Jul 7
    last_tick = datetime(2026, 7, 7, 5, 55, tzinfo=timezone.utc)  # 15:55 AEST Jul 7
    late = datetime(2026, 7, 7, 5, 54, tzinfo=timezone.utc)  # 15:54 AEST
    assert review._review_deadline(
        anchor, has_reply=True, last_reply_at=late
    ) == last_tick
    assert review.review_window_elapsed(
        _NS(review_sent_at=anchor), now=last_tick,
        has_reply=True, last_reply_at=late,
    )
    # Inside the day the grace still extends as before.
    earlier = datetime(2026, 7, 7, 5, 50, tzinfo=timezone.utc)  # 15:50 AEST
    assert review._review_deadline(
        anchor, has_reply=True, last_reply_at=earlier
    ) == earlier + timedelta(minutes=2)
    # A reply the next morning to a still-in-review edition keeps its grace.
    next_day = datetime(2026, 7, 7, 22, 0, tzinfo=timezone.utc)  # 08:00 AEST Jul 8
    assert review._review_deadline(
        anchor, has_reply=True, last_reply_at=next_day
    ) == next_day + timedelta(minutes=2)


async def test_finalize_a_second_reply_after_the_floor_rides_the_same_pass(
    session, monkeypatch,
):
    """The 11-28 morning, end to end. Replies at 09:03:53 and 09:04:53 Sydney,
    after the 08:30 floor. The 09:04 tick (after the first, before the second)
    and the 09:06 tick are inside the grace and hold; the 09:07 tick applies
    both in one pass. (The primary never waits on the grace: the next test.)"""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "09:30")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 2)

    async def _morning():
        issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
        issue.review_sent_at = datetime(2026, 7, 6, 21, 10, tzinfo=timezone.utc)  # 07:10
        session.add(ReviewComment(
            issue_id=issue.id, body="looks good",
            created_at=datetime(2026, 7, 6, 23, 3, 53, tzinfo=timezone.utc),  # 09:03:53
        ))
        await session.flush()
        return issue

    def _at(h, m):
        monkeypatch.setattr(
            review, "_utcnow",
            lambda: datetime(2026, 7, 6, h, m, tzinfo=timezone.utc),
        )

    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    issue = await _morning()
    fake = _FakeMailgun()
    _at(23, 4)  # 09:04 Sydney: the first reply's grace runs to 09:05:53
    assert await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, catchup=True,
    ) == -1
    session.add(ReviewComment(
        issue_id=issue.id, body="and move the Vibes column up",
        created_at=datetime(2026, 7, 6, 23, 4, 53, tzinfo=timezone.utc),  # 09:04:53
    ))
    await session.flush()
    _at(23, 6)  # 09:06: past the first reply's grace, inside the second's
    assert await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, catchup=True,
    ) == -1
    assert issue.status == IssueStatus.IN_REVIEW
    _at(23, 7)  # 09:07: both replies' grace is over
    assert await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, catchup=True,
    ) == 1
    assert issue.status == IssueStatus.SENT
    replies = (await session.execute(
        select(ReviewComment).where(ReviewComment.issue_id == issue.id)
    )).scalars().all()
    assert len(replies) == 2 and all(c.processed for c in replies)


async def test_the_primary_finalize_does_not_wait_out_a_reply_grace(session, monkeypatch):
    """A reply at 09:59 Sydney: the 10:00 primary (catchup=False) sends at
    once under the old min() rule instead of skipping and fail-pinging the
    sent-by heartbeat; a catch-up tick at the same instant would hold."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "09:30")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 2)
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime(2026, 7, 6, 21, 10, tzinfo=timezone.utc)  # 07:10
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    session.add(ReviewComment(
        issue_id=issue.id, body="looks good",
        created_at=datetime(2026, 7, 6, 23, 59, 30, tzinfo=timezone.utc),  # 09:59:30
    ))
    await session.flush()
    monkeypatch.setattr(
        review, "_utcnow", lambda: datetime(2026, 7, 7, 0, 0, tzinfo=timezone.utc),
    )
    fake = _FakeMailgun()
    assert await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, catchup=True,
    ) == -1
    assert await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake,
    ) == 1
    assert issue.status == IssueStatus.SENT


def test_review_deadline_reply_grace_negative_disables(monkeypatch):
    """A negative grace restores the pre-2026-09 behaviour: a reply waits out
    the full window/floor deadline."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", -1)
    anchor = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)  # 06:15 AEST Jul 7
    reply = datetime(2026, 7, 6, 21, 0, tzinfo=timezone.utc)  # 07:00 AEST
    assert review._review_deadline(
        anchor, has_reply=True, last_reply_at=reply
    ) == datetime(2026, 7, 6, 22, 30, tzinfo=timezone.utc)  # the 08:30 floor


async def test_finalize_reply_grace_sends_within_window(session, monkeypatch):
    """End-to-end: a reply mid-window holds through the grace, then the next
    tick sends — long before the 08:30 floor would have."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "10:00")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 5)
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime(2026, 7, 6, 21, 10, tzinfo=timezone.utc)  # 07:10 AEST Jul 7
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    session.add(ReviewComment(
        issue_id=issue.id, body="looks good",
        created_at=datetime(2026, 7, 6, 21, 20, tzinfo=timezone.utc),  # 07:20 AEST
    ))
    await session.flush()

    fake = _FakeMailgun()
    # 07:22 AEST — replied, but inside the 5-min grace: hold (a follow-up
    # email would still make this revise pass).
    monkeypatch.setattr(
        review, "_utcnow",
        lambda: datetime(2026, 7, 6, 21, 22, tzinfo=timezone.utc),
    )
    rc = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert rc == -1
    assert issue.status == IssueStatus.IN_REVIEW

    # 07:26 AEST — grace elapsed: this tick applies the reply and sends,
    # over an hour ahead of the old 08:30 replied floor.
    monkeypatch.setattr(
        review, "_utcnow",
        lambda: datetime(2026, 7, 6, 21, 26, tzinfo=timezone.utc),
    )
    sent = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert sent == 1
    assert issue.status == IssueStatus.SENT


async def test_finalize_reply_grace_reanchors_on_latest_reply(session, monkeypatch):
    """A follow-up reply re-anchors the grace: the deadline runs from the
    LATEST comment (max over all comments), so a second email inside the
    first one's grace buys its own grace instead of being cut off."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 5)
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime(2026, 7, 6, 21, 10, tzinfo=timezone.utc)  # 07:10 AEST Jul 7
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    session.add(ReviewComment(
        issue_id=issue.id, body="drop item 2",
        created_at=datetime(2026, 7, 6, 21, 20, tzinfo=timezone.utc),  # 07:20 AEST
    ))
    session.add(ReviewComment(
        issue_id=issue.id, body="oh, and bold the eval story",
        created_at=datetime(2026, 7, 6, 21, 24, tzinfo=timezone.utc),  # 07:24 AEST
    ))
    await session.flush()

    fake = _FakeMailgun()
    # 07:27 AEST — past the FIRST reply's grace (07:25) but inside the
    # second's (07:29): still held, so both replies ride one revise pass.
    monkeypatch.setattr(
        review, "_utcnow",
        lambda: datetime(2026, 7, 6, 21, 27, tzinfo=timezone.utc),
    )
    rc = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert rc == -1

    # 07:30 AEST — the latest reply's grace elapsed: send.
    monkeypatch.setattr(
        review, "_utcnow",
        lambda: datetime(2026, 7, 6, 21, 30, tzinfo=timezone.utc),
    )
    sent = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert sent == 1
    assert issue.status == IssueStatus.SENT


async def test_finalize_processed_comment_still_counts_as_reply(session, monkeypatch):
    """The documented revise-succeeded-send-crashed edge: a PROCESSED comment
    with the issue still IN_REVIEW must count as "the maintainer responded"
    (no 10:00 no-reply hold) — and its timestamp drives the acceleration, so
    the retry sends at the next tick."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "10:00")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 5)
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime(2026, 7, 6, 21, 10, tzinfo=timezone.utc)  # 07:10 AEST Jul 7
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    session.add(ReviewComment(
        issue_id=issue.id, body="looks good", processed=True,
        created_at=datetime(2026, 7, 6, 21, 20, tzinfo=timezone.utc),  # 07:20 AEST
    ))
    await session.flush()

    fake = _FakeMailgun()
    # 09:00 AEST — well before the 10:00 no-reply floor. Without the
    # processed-counts rule this would hold; with it, the (long-elapsed)
    # accelerated deadline sends now, with no pending comments to re-apply.
    monkeypatch.setattr(
        review, "_utcnow",
        lambda: datetime(2026, 7, 6, 23, 0, tzinfo=timezone.utc),
    )
    sent = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert sent == 1
    assert issue.status == IssueStatus.SENT


async def test_record_reply_after_send_notifies_reviewer(session, monkeypatch):
    """A token-bearing reply landing on an already-SENT issue (the follow-up
    email a few minutes behind the first — the accelerated deadline's sharp
    edge) is stored for the feedback distiller but NEVER applied, so the
    reviewer must hear about it immediately instead of silence."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.SENT)
    issue.review_token = "tok-late"
    held_marker = datetime(2026, 7, 6, 22, 0, tzinfo=timezone.utc)
    issue.revise_alert_sent_at = held_marker
    await session.flush()

    fake = _FakeMailgun()
    comment = await review.record_reply(
        session, token="tok-late", sender="Rev <rev@x.com>",
        body="oh, one more thing — drop item 2",
    )
    # The webhook's post-commit check (a BackgroundTask) sends the notice.
    assert await review.notify_if_reply_unapplied(session, comment.id, client=fake)
    # Stored (feeds distill_recent_feedback), but the reviewer got the notice…
    assert comment is not None and comment.issue_id == issue.id
    assert len(fake.sent) == 1
    assert "NOT applied" in fake.sent[0]["subject"]
    assert fake.sent[0]["to"] == "rev@x.com"
    # …and the hold-alert re-arm is NOT triggered (that guard is for
    # in-review issues; a SENT issue has nothing to re-arm).
    assert issue.revise_alert_sent_at == held_marker


async def test_finalize_notifies_reply_that_arrived_mid_finalize(session, monkeypatch):
    """A reply recorded between finalize's comment snapshot and the send
    (revise + broadcast run for minutes) misses the pass and, with the issue
    now SENT, can never be applied — the reviewer must be told, same as a
    post-send reply."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=70)  # elapsed
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()

    real_send = review.send_issue

    async def send_and_sneak_reply(session_, issue_, **kw):
        # The mid-flight reply: lands while the broadcast is in progress.
        session_.add(ReviewComment(issue_id=issue_.id, body="wait — drop item 1"))
        await session_.flush()
        return await real_send(session_, issue_, **kw)

    monkeypatch.setattr(review, "send_issue", send_and_sneak_reply)

    fake = _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert sent == 1 and issue.status == IssueStatus.SENT
    notices = [m for m in fake.sent if "NOT applied" in (m["subject"] or "")]
    assert len(notices) == 1 and notices[0]["to"] == "rev@x.com"


async def test_finalize_unreplied_waits_for_no_reply_floor(session, monkeypatch):
    """At 09:00 Sydney with no reply, finalize holds (deadline 10:00); the
    moment a reply is recorded the earlier 08:30 floor applies — already
    passed — so the same tick applies it and sends."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "10:00")
    now = datetime(2026, 7, 6, 23, 0, tzinfo=timezone.utc)  # 09:00 AEST Jul 7
    monkeypatch.setattr(review, "_utcnow", lambda: now)
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)  # 06:15 AEST
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()

    fake = _FakeMailgun()
    rc = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert rc == -1
    assert issue.status == IssueStatus.IN_REVIEW and fake.sent == []

    session.add(ReviewComment(issue_id=issue.id, body="looks good"))
    await session.flush()
    sent = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert sent == 1
    assert issue.status == IssueStatus.SENT


async def test_send_preview_banner_shows_both_deadlines(session, monkeypatch):
    """With the no-reply floor configured and reply-grace on (the default),
    the banner promises the accelerated truth: reply → ships within minutes;
    silence → as-is at 10:00."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "editor@example.com")
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "10:00")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 5)
    monkeypatch.setattr(
        review, "_utcnow", lambda: datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)
    )
    issue, _ = await _assembled_issue(session, 2)
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    assert "within minutes" in text and "10:00am" in text


async def test_send_preview_banner_grace_disabled_keeps_old_copy(session, monkeypatch):
    """With acceleration disabled (negative grace), the banner states the two
    hard times as before: reply by 08:30 → ships then; silence → 10:00."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "editor@example.com")
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "10:00")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", -1)
    monkeypatch.setattr(
        review, "_utcnow", lambda: datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)
    )
    issue, _ = await _assembled_issue(session, 2)
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    assert "8:30am" in text and "10:00am" in text


async def test_send_preview_banner_shows_the_floored_deadline(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "editor@example.com")
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    # Freeze the anchor at 06:15 Sydney so the floor is what the reviewer sees.
    monkeypatch.setattr(
        review, "_utcnow", lambda: datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)
    )
    issue, _ = await _assembled_issue(session, 2)
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    assert "8:30am" in fake.sent[0]["text"]  # the floor, not 7:15am (email + window)
    assert "7:15am" not in fake.sent[0]["text"]


# --- The legacy Lighter Side in the review loop -------------------------------


async def test_preview_has_no_lighter_section(session, monkeypatch):
    """The Lighter Side was dropped 2026-08-08: the preview carries no
    LIGHTER SIDE CANDIDATES appendix, even when legacy-flagged rows linger."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2)
    session.add(Item(url="http://fun/1", title="Charming robot demo",
                     summary="a delight", relevance_score=20,
                     lighter_side=True, status=ItemStatus.SCORED, categories={}))
    await session.flush()
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    assert "LIGHTER SIDE" not in text
    assert "Charming robot demo" not in text


async def test_apply_feedback_preserves_legacy_lighter_side_snapshot(session):
    """An old issue's stored Lighter-Side snapshot survives a revise untouched
    (nothing writes or clears the legacy column anymore)."""
    issue, _ = await _assembled_issue(session, 2)
    snapshot = {"title": "Old note", "url": "http://fun/old",
                "blurb": "old", "source_name": None}
    issue.lighter_side = dict(snapshot)
    c = ReviewComment(issue_id=issue.id, body="Please remove item 2.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])
    assert issue.lighter_side == snapshot


async def test_apply_feedback_folds_finalize_anomalies_into_ops_notes(session):
    """Anomalies noted at finalize time (a failed reply-link fetch) join the
    issue's ledger and ride the revise prompt — the editor must explain
    problems from evidence, not guess (the 2026-08-05 X-credit outage)."""
    from ai_news.anomalies import drain_anomalies, note_anomaly

    issue, _ = await _assembled_issue(session, 2)
    issue.ops_notes = [{"stage": "fetch", "message": "GET a failed: HTTP 500",
                        "count": 1}]
    c = ReviewComment(issue_id=issue.id, body="looks good")
    session.add(c)
    await session.flush()
    note_anomaly("x-api", "X API request failed: HTTP 402")

    captured = {}

    class _Capture(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            captured["ops_notes"] = data.ops_notes
            return await super().revise(data, toolkit=toolkit)

    await review.apply_feedback(session, issue, _Capture(), [c])
    assert [n["stage"] for n in issue.ops_notes] == ["fetch", "x-api"]
    assert captured["ops_notes"] == issue.ops_notes
    assert drain_anomalies() == []  # folded, not left to leak into the next run


async def test_send_preview_snapshots_the_email_as_sent(session, monkeypatch):
    """The preview text is stored on the issue (token scrubbed) — the reply is
    written against that exact text, and the revise pass reads it back."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "h@x.com")
    issue, _ = await _assembled_issue(session, 2)
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    assert issue.preview_email
    assert "Item 0" in issue.preview_email
    # Byte-identical to what went out, except the reply credential.
    assert issue.preview_email == fake.sent[0]["text"].replace(
        issue.review_token, "<review-token>")
    assert issue.review_token not in issue.preview_email


async def test_send_preview_scrubs_review_token_from_snapshot(session, monkeypatch):
    """The scrub is defence-in-depth (today the token only reaches the email
    SUBJECT), so exercise it for real: pre-set a token that collides with body
    text and check the snapshot carries the placeholder instead."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "h@x.com")
    issue, _ = await _assembled_issue(session, 2)
    issue.review_token = "Item"  # send_preview keeps an existing token
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    assert "Item 0" in fake.sent[0]["text"]          # what the reviewer saw
    assert "<review-token> 0" in issue.preview_email  # what the snapshot holds
    assert "Item 0" not in issue.preview_email


async def test_apply_feedback_passes_preview_email_to_revise(session):
    issue, _ = await _assembled_issue(session, 2)
    issue.preview_email = "AI NEWS PREVIEW\n1. Item 0\n2. Item 1"
    c = ReviewComment(issue_id=issue.id, body="drop item 2")
    session.add(c)
    await session.flush()

    captured = {}

    class _Capture(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            captured["preview_email"] = data.preview_email
            return await super().revise(data, toolkit=toolkit)

    await review.apply_feedback(session, issue, _Capture(), [c])
    assert captured["preview_email"] == issue.preview_email


async def test_apply_feedback_pools_anchored_at_preview_send_time(session):
    """The revise pools' freshness window is anchored at review_sent_at, not
    now(): the reviewer replies to what the PREVIEW showed, and a finalize tick
    hours later must still see those items (2026-08-11: two tipped posts the
    reply asked to quote were inside the window at preview time, aged out by
    the 08:30 revise, and the editor had no item id to act on)."""
    issue, _ = await _assembled_issue(session, 2)
    now = datetime.now(timezone.utc)
    issue.review_sent_at = now - timedelta(hours=2)
    # Both fetched INSIDE the window as of preview time, OUTSIDE it as of now.
    edge = now - timedelta(days=config.CANDIDATE_WINDOW_DAYS, hours=1)
    session.add(Item(url="http://e/edge-news", title="Edge news story",
                     relevance_score=90, status=ItemStatus.SCORED,
                     categories={}, fetched_at=edge))
    session.add(Item(url="http://e/edge-take", title="Edge shortform post",
                     relevance_score=35, status=ItemStatus.SCORED,
                     quick_take=True, categories={}, fetched_at=edge))
    c = ReviewComment(issue_id=issue.id, body="quote the edge post")
    session.add(c)
    await session.flush()

    captured = {}

    class _Capture(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            captured["candidates"] = data.candidates
            captured["quick"] = data.quick_take_candidates
            return await super().revise(data, toolkit=toolkit)

    await review.apply_feedback(session, issue, _Capture(), [c])
    assert any(cd["url"] == "http://e/edge-news" for cd in captured["candidates"])
    assert any(q["url"] == "http://e/edge-take" for q in captured["quick"])


class _VibesPatchProvider(StubProvider):
    """A provider whose revise returns a canned vibes patch, and records the
    ReviseInput it was handed (so tests can assert the current column is fed
    to the editor — the info half of the fix)."""

    def __init__(self, patch):
        super().__init__()
        self._patch = patch
        self.seen: ReviseInput | None = None

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        self.seen = data
        res = await super().revise(data, toolkit=toolkit)
        res.vibes = self._patch
        return res


async def test_apply_feedback_rewrites_vibes(session):
    """A vibes patch replaces the assembly-time column — the lead-swap staleness
    fix — and the revise pass is shown the current column to judge against."""
    issue, _ = await _assembled_issue(session, 2)
    issue.vibes = "Reflecting on the old lead story."
    c = ReviewComment(issue_id=issue.id, body="lead with the eval story instead")
    session.add(c)
    await session.flush()

    provider = _VibesPatchProvider({"text": "Fresh take on the new lead."})
    await review.apply_feedback(session, issue, provider, [c])

    assert issue.vibes == "Fresh take on the new lead."
    assert provider.seen.vibes == "Reflecting on the old lead story."


async def test_apply_feedback_drops_vibes(session):
    issue, _ = await _assembled_issue(session, 2)
    issue.vibes = "A column the reviewer wants gone."
    issue.vibes_spans = [[{"t": "A column the reviewer wants "},
                          {"t": "gone", "u": "https://g.example/"}, {"t": "."}]]
    c = ReviewComment(issue_id=issue.id, body="cut the vibes today")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, _VibesPatchProvider({"drop": True}), [c])
    assert issue.vibes is None  # matches the vibes stage's empty→None normalisation
    assert issue.vibes_spans is None  # no orphaned links


async def test_apply_feedback_vibes_links_round_trip(session):
    """The revise editor sees the column's links as [words](url) (so a rewrite
    can keep them where they sit), and a rewrite's links land on vibes_spans."""
    issue, _ = await _assembled_issue(session, 2)
    issue.vibes = "Kahn saw this coming.\n\nSecond thought."
    issue.vibes_spans = [
        [{"t": "Kahn saw this", "u": "https://k.example/1960"}, {"t": " coming."}],
        [{"t": "Second thought."}],
    ]
    c = ReviewComment(issue_id=issue.id, body="tighten the vibes")
    session.add(c)
    await session.flush()
    patch = {"text": "Tighter: Kahn saw it.",
             "spans": [[{"t": "Tighter: "}, {"t": "Kahn saw it", "u": "https://k.example/1960"},
                        {"t": "."}]]}
    provider = _VibesPatchProvider(patch)
    await review.apply_feedback(session, issue, provider, [c])
    assert provider.seen.vibes == (
        "[Kahn saw this](https://k.example/1960) coming.\n\nSecond thought.")
    assert issue.vibes == "Tighter: Kahn saw it."
    assert issue.vibes_spans == patch["spans"]


async def test_apply_feedback_no_vibes_opinion_keeps_the_links(session):
    issue, _ = await _assembled_issue(session, 2)
    spans = [[{"t": "Kahn saw it", "u": "https://k.example/1960"}, {"t": "."}]]
    issue.vibes = "Kahn saw it."
    issue.vibes_spans = spans
    c = ReviewComment(issue_id=issue.id, body="Please remove item 2.")
    session.add(c)
    await session.flush()
    await review.apply_feedback(session, issue, StubProvider(), [c])
    assert issue.vibes == "Kahn saw it."
    assert issue.vibes_spans == spans


async def test_apply_feedback_preserves_vibes_when_no_opinion(session):
    """The stub (and a reply about something else) returns vibes=None — the
    column ships exactly as assembled."""
    issue, _ = await _assembled_issue(session, 2)
    issue.vibes = "A perfectly consistent column."
    c = ReviewComment(issue_id=issue.id, body="Please remove item 2.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])
    assert issue.vibes == "A perfectly consistent column."


# --- apply_feedback ---------------------------------------------------------


async def test_apply_feedback_drops_item(session):
    issue, _ = await _assembled_issue(session, 3)
    c = ReviewComment(issue_id=issue.id, body="Please remove item 2.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])

    remaining = (
        await session.execute(
            select(Item).where(Item.issue_id == issue.id).order_by(Item.position)
        )
    ).scalars().all()
    assert len(remaining) == 2
    assert [i.position for i in remaining] == [0, 1]
    assert issue.item_count == 2
    assert c.processed is True
    # The dropped item is detached and returned to the candidate pool.
    dropped = (await session.execute(select(Item).where(Item.url == "http://e/1"))).scalars().one()
    assert dropped.issue_id is None
    assert dropped.status == ItemStatus.SCORED


class _AddingProvider(StubProvider):
    """A provider whose revise keeps the issue and appends one sourced item."""

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        items = [RevisedItem(item_id=str(i["item_id"]), blurb=i["blurb"]) for i in data.current_items]
        items.append(RevisedItem(
            item_id=None, blurb="Why this matters.", title="Found piece",
            url="https://found/xyz", summary="agentic safety alignment", source_name="Web",
        ))
        return ReviseResult(subject="Revised subject", items=items, note="")


async def test_apply_feedback_adds_sourced_item(session):
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body="Add the XYZ piece I saw this morning.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, _AddingProvider(), [c])

    included = (
        await session.execute(
            select(Item).where(Item.issue_id == issue.id).order_by(Item.position)
        )
    ).scalars().all()
    assert len(included) == 3
    new = [i for i in included if i.url == "https://found/xyz"]
    assert new and new[0].status == ItemStatus.INCLUDED
    assert new[0].relevance_score is not None  # scored on the way in
    # The publisher the model named is preserved (so the digest credits it,
    # not the bare "web" fallback).
    assert new[0].source_label == "Web"
    # The "Digest: " house prefix is guaranteed at the assignment site too.
    assert issue.subject == "Digest: Revised subject"
    assert issue.item_count == 3


async def test_apply_feedback_never_steals_item_from_past_issue(session):
    """A reviewer-suggested URL that already lives in a past SENT issue must be
    refused: re-homing the row would silently rewrite that issue's archive page
    — and URLs are globally unique, so no duplicate row may be created either."""
    past = Issue(run_date=date(2026, 5, 28), status=IssueStatus.SENT,
                 subject="old edition", item_count=1)
    session.add(past)
    await session.flush()
    session.add(Item(url="https://found/xyz", title="Old story", blurb="b",
                     status=ItemStatus.INCLUDED, issue_id=past.id, position=0,
                     categories={}))
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body="Add the XYZ piece I saw.")
    session.add(c)
    await session.flush()

    # _AddingProvider appends an item_id-less suggestion at https://found/xyz.
    await review.apply_feedback(session, issue, _AddingProvider(), [c])

    rows = (await session.execute(
        select(Item).where(Item.url == "https://found/xyz")
    )).scalars().all()
    assert len(rows) == 1                  # no duplicate row
    assert rows[0].issue_id == past.id     # still in the old issue's archive
    assert rows[0].position == 0
    included = (await session.execute(
        select(Item).where(Item.issue_id == issue.id)
    )).scalars().all()
    assert len(included) == 2              # the addition was skipped
    assert issue.item_count == 2


async def test_apply_feedback_skips_unsourced_addition(session):
    """A reviewer-added item with no real URL must never be included."""
    issue, _ = await _assembled_issue(session, 1)
    c = ReviewComment(issue_id=issue.id, body="add something")
    session.add(c)
    await session.flush()

    class _BadAdd(StubProvider):
        async def revise(self, data, *, toolkit=None):
            items = [RevisedItem(item_id=str(i["item_id"]), blurb=i["blurb"]) for i in data.current_items]
            items.append(RevisedItem(item_id=None, blurb="no source", url="not-a-url"))
            return ReviseResult(subject=data.subject, items=items, note="")

    await review.apply_feedback(session, issue, _BadAdd(), [c])
    included = (await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars().all()
    assert len(included) == 1  # the unsourced suggestion was dropped


async def test_apply_feedback_skips_addition_with_oversized_url(session):
    """A model-added URL past Item.url's column limit is dropped, not stored.

    Truncating would corrupt the link, and letting it through would abort the
    whole revise transaction at flush (the 2026-06-12 ingest incident, on the
    editor/reviewer path).
    """
    issue, _ = await _assembled_issue(session, 1)
    c = ReviewComment(issue_id=issue.id, body="add the long one")
    session.add(c)
    await session.flush()

    long_url = "https://example.com/a?" + "q" * 1100   # > VARCHAR(1000)

    class _LongAdd(StubProvider):
        async def revise(self, data, *, toolkit=None):
            items = [RevisedItem(item_id=str(i["item_id"]), blurb=i["blurb"]) for i in data.current_items]
            items.append(RevisedItem(item_id=None, blurb="long", title="Long", url=long_url))
            return ReviseResult(subject=data.subject, items=items, note="")

    await review.apply_feedback(session, issue, _LongAdd(), [c])
    included = (await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars().all()
    assert len(included) == 1  # the oversized-URL suggestion was dropped


async def test_apply_feedback_dedupes_repeated_item_id(session):
    """If the model lists the same item twice, it must not duplicate or leave a gap."""
    issue, _ = await _assembled_issue(session, 3)
    c = ReviewComment(issue_id=issue.id, body="(noop)")
    session.add(c)
    await session.flush()

    class _DupProvider(StubProvider):
        async def revise(self, data, *, toolkit=None):
            items = [RevisedItem(item_id=str(it["item_id"]), blurb=it["blurb"]) for it in data.current_items]
            items.insert(1, RevisedItem(item_id=str(data.current_items[0]["item_id"]), blurb="duplicate"))
            return ReviseResult(subject=data.subject, items=items, note="")

    await review.apply_feedback(session, issue, _DupProvider(), [c])
    rows = (
        await session.execute(select(Item).where(Item.issue_id == issue.id).order_by(Item.position))
    ).scalars().all()
    assert len(rows) == 3                       # the duplicate was dropped, not added
    assert [i.position for i in rows] == [0, 1, 2]  # positions stay contiguous
    assert issue.item_count == 3


class _RecommendingProvider(StubProvider):
    """Keeps every item; sets recommended on #0, omits #1 (preserve), clears #2."""

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        flags = [True, None, False]
        items = [
            RevisedItem(item_id=str(it["item_id"]), blurb=it["blurb"],
                        recommended=flags[idx])
            for idx, it in enumerate(data.current_items)
        ]
        return ReviseResult(subject=data.subject, items=items, note="")


async def test_apply_feedback_recommended_set_clear_and_preserve(session):
    """Explicit True/False set+clear the flag; an item the model leaves untouched
    (None) keeps its current recommendation rather than being silently cleared."""
    issue, items = await _assembled_issue(session, 3)
    items[1].recommended = True  # already recommended; model omits it → must keep
    await session.flush()
    c = ReviewComment(issue_id=issue.id, body="Highlight the first, drop the bold on the third.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, _RecommendingProvider(), [c])

    rows = (
        await session.execute(
            select(Item).where(Item.issue_id == issue.id).order_by(Item.position)
        )
    ).scalars().all()
    assert [r.recommended for r in rows] == [True, True, False]


async def test_apply_feedback_dropped_item_clears_recommended(session):
    """A dropped item returns to the pool with its recommendation cleared, so a
    stale flag can't ride back in if it's re-included another day."""
    issue, items = await _assembled_issue(session, 3)
    items[2].recommended = True
    await session.flush()
    c = ReviewComment(issue_id=issue.id, body="Please remove item 3.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])

    dropped = (await session.execute(select(Item).where(Item.url == "http://e/2"))).scalars().one()
    assert dropped.issue_id is None
    assert dropped.recommended is False


# --- finalize ---------------------------------------------------------------


async def test_finalize_skips_before_window(session, caplog):
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)  # window has not elapsed
    await session.flush()

    fake = _FakeMailgun()
    with caplog.at_level(logging.WARNING, logger="ai_news.pipeline.review"):
        rc = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert rc == -1
    assert issue.status == IssueStatus.IN_REVIEW
    assert fake.sent == []
    # A skipped scheduled send must be visible (warning, not info), so a missed
    # morning digest isn't silent.
    assert any(
        r.levelname == "WARNING" and "skipping send" in r.getMessage()
        for r in caplog.records
    )


async def test_finalize_force_applies_feedback_and_sends(session):
    issue, _ = await _assembled_issue(session, 3, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com", status=SubscriberStatus.ACTIVE))
    c = ReviewComment(issue_id=issue.id, body="remove item 3")
    session.add(c)
    await session.flush()

    fake = _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake, force=True)

    assert sent == 1
    assert issue.status == IssueStatus.SENT
    assert issue.item_count == 2
    assert c.processed is True
    assert "Item 2" not in fake.sent[0]["text"]  # the 3rd item was dropped


async def test_finalize_persists_send_path_anomalies(session, monkeypatch):
    """#647 review: the send's own anomaly (the card-row sweep failing under
    its SAVEPOINT in send_issue) landed in the process-global ledger and was
    never drained on the finalize path — the path the morning edition ships
    by — so it died with the process, or leaked onto the NEXT issue a
    catch-up tick finalized. finalize_issue sweeps the ledger after the send."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.pipeline import assemble

    drain_anomalies()  # process-global ledger — start clean

    async def _boom(session, issue):
        raise RuntimeError("db hiccup")

    monkeypatch.setattr(assemble, "mark_carded_items_included", _boom)
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com", status=SubscriberStatus.ACTIVE))
    await session.flush()

    sent = await review.finalize_issue(
        session, issue, provider=StubProvider(), client=_FakeMailgun(), force=True
    )
    assert sent == 1
    assert issue.status == IssueStatus.SENT  # the failed sweep never unsends
    assert any(
        n.get("stage") == "send" and "could not be retired" in n.get("message", "")
        for n in (issue.ops_notes or [])
    )
    assert drain_anomalies() == []  # persisted on THIS issue, not left for the next


async def test_finalize_dry_run_skips_revise_and_keeps_reply_pending(session):
    """A dry-run finalize must not spend the (paid, web_search-using) revise
    call and must not consume the reply: the comment stays pending so the real
    finalize still applies it. The as-is issue is dry-run 'sent' (counted, not
    delivered)."""
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)  # elapsed
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    c = ReviewComment(issue_id=issue.id, body="remove item 2")
    session.add(c)
    await session.flush()

    class _ExplodingProvider(StubProvider):
        async def revise(self, data, *, toolkit=None):
            raise AssertionError("revise must not be called on a dry run")

    fake = _FakeMailgun()
    sent = await review.finalize_issue(
        session, issue, provider=_ExplodingProvider(), client=fake, dry_run=True
    )
    assert sent == 1                          # the would-be recipient count
    assert fake.sent == []                    # nothing actually delivered
    assert c.processed is False               # the reply is still pending
    assert issue.status == IssueStatus.IN_REVIEW
    assert issue.item_count == 2              # the issue itself untouched


async def test_finalize_due_reviews_refuses_duplicate_run_date(session):
    """Two IN_REVIEW issues for the same run_date = a double preview slipped
    through; sending both would put two digests in every inbox. The first
    sends, the duplicate is held loudly."""
    first, _ = await _assembled_issue(session, 1, status=IssueStatus.IN_REVIEW)
    first.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)
    dup = Issue(run_date=first.run_date, status=IssueStatus.IN_REVIEW,
                subject="dup", item_count=1)
    session.add(dup)
    await session.flush()
    session.add(Item(url="http://e/dup0", title="Dup", blurb="b", relevance_score=50,
                     status=ItemStatus.INCLUDED, issue_id=dup.id, position=0, categories={}))
    dup.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()

    fake = _FakeMailgun()
    results = await review.finalize_due_reviews(
        session=session, provider=StubProvider(), client=fake
    )
    assert len(fake.sent) == 1  # one digest, not two
    statuses = {r["issue_id"]: r for r in results}
    assert statuses[str(first.id)]["sent_to"] == 1
    assert statuses[str(dup.id)]["skipped"] == "duplicate run_date"
    assert dup.status == IssueStatus.IN_REVIEW  # held for a human, not sent


async def test_finalize_due_reviews_sends_both_different_run_dates(session):
    """The duplicate guard keys on run_date ONLY: yesterday's held digest plus
    today's review (the documented catch-up after a failed finalize) must BOTH
    send — an over-eager guard here means the held edition silently never goes."""
    from datetime import date as _date

    older, _ = await _assembled_issue(session, 1, status=IssueStatus.IN_REVIEW)
    older.review_sent_at = datetime.now(timezone.utc) - timedelta(hours=26)
    newer = Issue(run_date=_date(2026, 6, 1), status=IssueStatus.IN_REVIEW,
                  subject="today", item_count=1)
    session.add(newer)
    await session.flush()
    session.add(Item(url="http://e/today0", title="Today", blurb="b", relevance_score=50,
                     status=ItemStatus.INCLUDED, issue_id=newer.id, position=0, categories={}))
    newer.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()

    fake = _FakeMailgun()
    results = await review.finalize_due_reviews(
        session=session, provider=StubProvider(), client=fake
    )
    assert len(fake.sent) == 2
    assert all(r["sent_to"] == 1 for r in results)
    assert older.status == IssueStatus.SENT and newer.status == IssueStatus.SENT


async def test_finalize_due_reviews_catchup_sends_when_window_elapsed(session):
    """A catch-up tick behaves exactly like the primary for a due issue: apply
    the pending reply and send — this is the late-morning path that turns a slow
    preview into an hour's delay instead of a day's."""
    issue, _ = await _assembled_issue(session, 3, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)  # elapsed
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    # Its grace over too: since 2026-12-05 a tick waits a fresh reply's
    # grace out even after the window.
    c = ReviewComment(issue_id=issue.id, body="remove item 3",
                      created_at=datetime.now(timezone.utc) - timedelta(minutes=5))
    session.add(c)
    await session.flush()

    fake = _FakeMailgun()
    results = await review.finalize_due_reviews(
        session=session, provider=StubProvider(), client=fake, catchup=True
    )
    assert [r["sent_to"] for r in results] == [1]
    assert issue.status == IssueStatus.SENT
    assert c.processed is True


async def test_finalize_due_reviews_catchup_skips_held_issue(session):
    """A catch-up tick must NOT retry an issue already held by a failed revise
    (maintainer alerted, `revise_alert_sent_at` set) — that would re-burn the
    web_search-using revise call every 20 minutes. A fresh reply clears the
    marker via record_reply, which re-arms the retry."""
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)  # elapsed
    issue.revise_alert_sent_at = datetime.now(timezone.utc) - timedelta(minutes=30)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    c = ReviewComment(issue_id=issue.id, body="please fix",
                      created_at=datetime.now(timezone.utc) - timedelta(minutes=40))
    session.add(c)  # the reply whose revise failed, before the hold
    await session.flush()

    class _ExplodingProvider(StubProvider):
        async def revise(self, data, *, toolkit=None):
            raise AssertionError("a catch-up tick must not retry a held revise")

    fake = _FakeMailgun()
    results = await review.finalize_due_reviews(
        session=session, provider=_ExplodingProvider(), client=fake, catchup=True
    )
    assert results == []                        # not re-reported every tick either
    assert issue.status == IssueStatus.IN_REVIEW
    assert fake.sent == []

    # A fresh reply re-arms it (record_reply clears the held marker), so the next
    # catch-up tick retries the revise (and here, with a working provider, sends).
    issue.review_token = "tok-catchup"
    await session.flush()
    comment = await review.record_reply(
        session, token="tok-catchup", sender=None, body="second try"
    )
    assert comment is not None
    assert issue.revise_alert_sent_at is None  # record_reply re-armed the retry
    comment.created_at = datetime.now(timezone.utc) - timedelta(minutes=3)  # grace over
    await session.flush()
    results = await review.finalize_due_reviews(
        session=session, provider=StubProvider(), client=fake, catchup=True
    )
    assert [r["sent_to"] for r in results] == [1]
    assert issue.status == IssueStatus.SENT


async def test_finalize_catchup_tick_logs_unelapsed_window_at_info(session, caplog):
    """The catch-up timer ticks every minute through the review window, so a
    not-yet-elapsed window is its routine idle state — logged as a WARNING it
    was ~235 identical lines in 14 days of the production journal, over 80%
    of the pipeline's warnings (2026-09-11 log check). A catch-up tick logs it
    at INFO and still reports -1; the primary / a manual finalize keeps the
    WARNING (one line a morning, ahead of the 'did NOT send' ERROR)."""
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)   # window just opened
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()
    fake = _FakeMailgun()

    def _window_lines():
        return [r.levelno for r in caplog.records
                if "Review window not yet elapsed" in r.getMessage()]

    with caplog.at_level(logging.INFO, logger=review.logger.name):
        results = await review.finalize_due_reviews(
            session=session, provider=StubProvider(), client=fake, catchup=True
        )
    assert [r["sent_to"] for r in results] == [-1]
    assert _window_lines() == [logging.INFO]
    assert issue.status == IssueStatus.IN_REVIEW and fake.sent == []

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=review.logger.name):
        results = await review.finalize_due_reviews(
            session=session, provider=StubProvider(), client=fake
        )
    assert [r["sent_to"] for r in results] == [-1]
    assert _window_lines() == [logging.WARNING]     # the primary finalize: unchanged

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=review.logger.name):
        rc = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert rc == -1
    assert _window_lines() == [logging.WARNING]     # a manual finalize: unchanged


async def test_today_edition_sent_tracks_editorial_date(session, monkeypatch):
    """The primary finalize's honesty check: True only once an issue dated
    config.editorial_today() is SENT — yesterday's edition doesn't count."""
    today = config.editorial_today()
    assert await review.today_edition_sent(session) is False

    old = Issue(run_date=today - timedelta(days=1), status=IssueStatus.SENT,
                subject="yesterday", item_count=1)
    session.add(old)
    await session.flush()
    assert await review.today_edition_sent(session) is False  # stale ≠ today

    cur = Issue(run_date=today, status=IssueStatus.IN_REVIEW,
                subject="today", item_count=1)
    session.add(cur)
    await session.flush()
    assert await review.today_edition_sent(session) is False  # in review ≠ sent

    cur.status = IssueStatus.SENT
    await session.flush()
    assert await review.today_edition_sent(session) is True


async def test_finalize_no_comments_sends_as_assembled(session):
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)  # elapsed
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com", status=SubscriberStatus.ACTIVE))
    await session.flush()

    fake = _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert sent == 1
    assert issue.status == IssueStatus.SENT


class _DeadMailgun:
    """Every delivery fails (a Mailgun outage)."""

    async def send(self, **kw):
        raise RuntimeError("mailgun down")


async def _due_issue_with_subscriber(session, n=3):
    issue, items = await _assembled_issue(session, n, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()
    return issue, items


async def _row_status(session, issue_id):
    return (
        await session.execute(select(Issue.status).where(Issue.id == issue_id))
    ).scalar_one()


async def test_send_issue_claims_the_broadcast_against_a_stale_read(session):
    """ISSUE-1 (2026-11-07 audit): two senders (a manual finalize or the
    panel's send_all beside a timer — the flock binds only the finalize units)
    each read IN_REVIEW, and each broadcast. The SENT transition is now a
    compare-and-set on the row: a sender holding a stale IN_REVIEW object
    delivers nothing."""
    from sqlalchemy import update

    from ai_news.digest import send_issue

    issue, _ = await _due_issue_with_subscriber(session)
    await session.execute(
        update(Issue).where(Issue.id == issue.id)
        .values(status=IssueStatus.SENT, sent_at=datetime.now(timezone.utc))
        .execution_options(synchronize_session=False)
    )  # another run won; this session's object still reads IN_REVIEW
    assert issue.status == IssueStatus.IN_REVIEW
    late = _FakeMailgun()
    assert await send_issue(session, issue, client=late) == 0
    assert late.sent == []
    assert issue.status == IssueStatus.SENT  # refreshed, so callers see it


async def test_finalize_re_read_keeps_the_deferred_preview_email_loaded(session):
    """The re-read under the send lock must not unload the deferred
    ``preview_email``: a bare refresh did, and the next plain read of it was a
    lazy load — MissingGreenlet under asyncio (found by the email walkthrough,
    which reads it right after a not-yet-due finalize)."""
    from sqlalchemy import inspect as sa_inspect

    issue, _ = await _due_issue_with_subscriber(session)
    issue.preview_email = "the preview as sent"
    issue.review_sent_at = datetime.now(timezone.utc)  # window still open
    await session.flush()
    assert await review.finalize_issue(session, issue, provider=StubProvider(),
                                       client=_FakeMailgun()) == -1
    assert "preview_email" in sa_inspect(issue).dict
    assert issue.preview_email == "the preview as sent"


async def test_send_issue_total_failure_leaves_the_row_unsent_even_if_committed(session):
    """The claim is undone before DigestDeliveryError propagates, so a caller
    that catches it and commits can't publish an undelivered edition as SENT."""
    from ai_news.digest import DigestDeliveryError, send_issue

    issue, _ = await _due_issue_with_subscriber(session)
    with pytest.raises(DigestDeliveryError):
        await send_issue(session, issue, client=_DeadMailgun())
    await session.commit()
    assert await _row_status(session, issue.id) == IssueStatus.IN_REVIEW
    assert (
        await session.execute(select(Issue.sent_at).where(Issue.id == issue.id))
    ).scalar_one() is None


async def test_finalize_commits_sent_before_the_post_send_extras(session, monkeypatch):
    """ISSUE-5: SENT used to be committed only after the late-reply check,
    author notes, the ack and the anomaly drain — a failure there rolled the
    stamp back and the next tick re-broadcast to everyone."""
    issue, _ = await _due_issue_with_subscriber(session)
    issue_id = issue.id

    def _boom():
        raise RuntimeError("post-send failure")

    monkeypatch.setattr(review, "drain_anomalies", _boom)
    with pytest.raises(RuntimeError, match="post-send failure"):
        await review.finalize_issue(session, issue, provider=StubProvider(),
                                    client=_FakeMailgun())
    await session.rollback()
    assert await _row_status(session, issue_id) == IssueStatus.SENT


async def test_a_revise_waits_out_a_running_pipeline_run(session, monkeypatch):
    """Review of ITEM-3: a pipeline run reads its candidate pool long before
    it writes, so a revise placing a story meanwhile could have it re-pointed
    at the run's husk and ship without it. A finalize with replies to apply
    skips the pass while a run holds the pipeline lock; the reply stays
    pending for the next tick, and nothing is sent."""
    from ai_news.pipeline import run

    async def _busy(session):
        return False

    monkeypatch.setattr(run, "try_lock_pipeline", _busy)
    issue, _ = await _due_issue_with_subscriber(session)
    c = ReviewComment(issue_id=issue.id, body="please remove item 2.")
    session.add(c)
    await session.flush()

    class _NoRevise(StubProvider):
        async def revise(self, data, *, toolkit=None):
            raise AssertionError("must wait for the pipeline run")

    fake = _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=_NoRevise(),
                                       client=fake, force=True) == -1
    assert fake.sent == [] and issue.status == IssueStatus.IN_REVIEW
    assert c.processed is False


async def test_finalize_skips_an_issue_another_run_is_finalizing(session, monkeypatch):
    """ISSUE-1 review: the broadcast claim stops a second SEND, not a second
    REVISE — the loser's revise used to land on the already-SENT row. A
    finalize that can't take the per-issue lock does nothing at all."""
    import ai_news.digest as digest

    async def _held(session, issue):
        return False

    monkeypatch.setattr(digest, "try_lock_issue_for_send", _held)
    issue, _ = await _due_issue_with_subscriber(session)
    session.add(ReviewComment(issue_id=issue.id, body="please remove item 2."))
    await session.flush()

    class _NoRevise(StubProvider):
        async def revise(self, data, *, toolkit=None):
            raise AssertionError("a locked-out finalize must not revise")

    fake = _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=_NoRevise(),
                                       client=fake, force=True) == 0
    assert fake.sent == [] and issue.status == IssueStatus.IN_REVIEW


async def test_finalize_leaves_the_send_to_whoever_took_the_lock_after_its_revise(session, monkeypatch):
    """Code review: the post-revise commit releases the send lock, so a
    finalize that got in between could broadcast first. The reviser re-takes
    the lock for the broadcast and, losing it, sends nothing — the holder
    ships the revised edition, ack included (the test above)."""
    import ai_news.digest as digest

    answers = iter([True, False])  # entry: got it; after the revise commit: lost

    async def _lock(session, issue):
        return next(answers)

    monkeypatch.setattr(digest, "try_lock_issue_for_send", _lock)
    issue, _ = await _due_issue_with_subscriber(session, 3)
    c = ReviewComment(issue_id=issue.id, body="Looks good, but please remove item 2.")
    session.add(c)
    await session.flush()
    fake = _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=StubProvider(),
                                       client=fake, force=True) == 0
    assert fake.sent == []
    assert issue.status == IssueStatus.IN_REVIEW and issue.item_count == 2
    assert c.processed is True


async def test_send_lock_is_a_postgres_advisory_xact_lock_and_free_on_sqlite(session):
    """Transaction-scoped (released at the post-revise commit, so a later
    holder finds the reply processed), never blocking, namespaced; the suite's
    SQLite has no advisory locks and always gets it."""
    from types import SimpleNamespace as NS

    from ai_news.digest import try_lock_issue_for_send

    issue, _ = await _due_issue_with_subscriber(session)
    assert await try_lock_issue_for_send(session, issue) is True  # SQLite

    seen = []

    class _PgSession:
        async def connection(self):
            return NS(dialect=NS(name="postgresql"))

        async def execute(self, stmt, params):
            seen.append((str(stmt), params))
            return NS(scalar_one=lambda: False)

    assert await try_lock_issue_for_send(_PgSession(), issue) is False
    assert "pg_try_advisory_xact_lock(:ns, :key)" in seen[0][0]
    assert -(2**31) <= seen[0][1]["key"] < 2**31 and seen[0][1]["ns"] < 2**31


async def test_finalize_keeps_an_applied_revise_when_the_send_fails(session, monkeypatch):
    """ISSUE-2: a 0/N broadcast rolled the applied revise back with it, so
    every tick re-ran the editorial call until Mailgun recovered. The revise
    is committed before the send; the retry ships the revised edition without
    another revise — and still sends that revise's ack, rebuilt from the
    processed replies and the stored ``revise_note``."""
    from ai_news.digest import DigestDeliveryError

    monkeypatch.setattr(config, "REVIEW_EMAIL", "reviewer@x.com")

    class _Counting(StubProvider):
        calls = 0

        async def revise(self, data, *, toolkit=None):
            type(self).calls += 1
            return await super().revise(data, toolkit=toolkit)

    issue, _ = await _due_issue_with_subscriber(session, 3)
    c = ReviewComment(issue_id=issue.id, body="Looks good, but please remove item 2.")
    session.add(c)
    await session.flush()
    issue_id, comment_id = issue.id, c.id

    with pytest.raises(DigestDeliveryError):
        await review.finalize_issue(session, issue, provider=_Counting(),
                                    client=_DeadMailgun(), force=True)
    await session.rollback()
    assert await _row_status(session, issue_id) == IssueStatus.IN_REVIEW
    assert (
        await session.execute(
            select(ReviewComment.processed).where(ReviewComment.id == comment_id)
        )
    ).scalar_one() is True
    await session.refresh(issue)
    assert issue.item_count == 2

    good = _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=_Counting(),
                                       client=good, force=True)
    assert sent == 1 and _Counting.calls == 1
    assert issue.status == IssueStatus.SENT and issue.item_count == 2
    acks = [m for m in good.sent if m["to"] == "reviewer@x.com"]
    assert len(acks) == 1 and "please remove item 2" in acks[0]["text"]


class _FailingReviseProvider(StubProvider):
    """Mimics ClaudeProvider.revise's parse-failure fallback: the unchanged issue
    flagged ``failed=True`` (the reviewer's edits could not be applied)."""

    async def revise(self, data, *, toolkit=None):
        return ReviseResult(
            subject=data.subject,
            items=[RevisedItem(item_id=str(it["item_id"]), blurb=it.get("blurb") or "")
                   for it in data.current_items],
            note="Couldn't apply your reply automatically (simulated parse failure).",
            failed=True,
        )


async def test_apply_feedback_leaves_issue_untouched_on_failure(session):
    """A failed revise must NOT mutate the issue or consume the reply — so the
    send can be held and a re-run can retry."""
    issue, items = await _assembled_issue(session, 3, status=IssueStatus.IN_REVIEW)
    c = ReviewComment(issue_id=issue.id, body="drop item 3 and add the X story")
    session.add(c)
    await session.flush()

    result = await review.apply_feedback(session, issue, _FailingReviseProvider(), [c])
    assert result.failed is True
    assert issue.item_count == 3                                  # unchanged
    assert c.processed is False                                   # reply still pending
    assert all(it.status == ItemStatus.INCLUDED for it in items)  # items untouched


async def test_finalize_holds_and_alerts_when_revise_fails(session, monkeypatch):
    """The dangerous mode — silently sending the un-revised digest — must not
    happen: finalize holds the send and alerts the maintainer instead."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "editor@example.com")
    issue, _ = await _assembled_issue(session, 3, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="sub@x.com", email_normalized="sub@x.com",
                           status=SubscriberStatus.ACTIVE))
    c = ReviewComment(issue_id=issue.id, body="drop item 3 and add the X story")
    session.add(c)
    await session.flush()

    fake = _FakeMailgun()
    rc = await review.finalize_issue(
        session, issue, provider=_FailingReviseProvider(), client=fake, force=True
    )

    assert rc == -2                              # held
    assert issue.status == IssueStatus.IN_REVIEW  # NOT sent
    assert issue.item_count == 3                  # un-revised, unchanged
    assert c.processed is False                   # reply stays pending → retryable
    # The maintainer (not the subscriber) was alerted, and only once.
    assert len(fake.sent) == 1
    assert fake.sent[0]["to"] == "editor@example.com"
    assert "HELD" in fake.sent[0]["subject"]
    assert "couldn't be applied" in fake.sent[0]["text"].lower()


async def test_finalize_alerts_once_then_again_after_new_reply(session, monkeypatch):
    """A deterministically-failing reply must not email the maintainer on every
    scheduled finalize — alert once per held state, re-armed by a fresh reply."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    issue.review_token = "tok"
    session.add(ReviewComment(issue_id=issue.id, body="drop item 2"))
    await session.flush()
    prov = _FailingReviseProvider()

    f1 = _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=prov, client=f1, force=True) == -2
    assert len(f1.sent) == 1 and issue.revise_alert_sent_at is not None

    # Second finalize, still failing: held but NOT re-alerted.
    f2 = _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=prov, client=f2, force=True) == -2
    assert f2.sent == []

    # A fresh reply clears the guard → the next failure alerts again.
    await review.record_reply(session, token="tok", sender="m@x.com", body="please try again")
    assert issue.revise_alert_sent_at is None
    f3 = _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=prov, client=f3, force=True) == -2
    assert len(f3.sent) == 1


async def test_finalize_holds_without_alert_when_no_review_email(session, monkeypatch):
    """REVIEW_EMAIL unset: the digest is still HELD (not sent), but no alert can
    go out — the degraded path #2's heartbeat signal is meant to backstop."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="s@x.com", email_normalized="s@x.com",
                           status=SubscriberStatus.ACTIVE))
    session.add(ReviewComment(issue_id=issue.id, body="drop item 2"))
    await session.flush()

    f = _FakeMailgun()
    rc = await review.finalize_issue(session, issue, provider=_FailingReviseProvider(), client=f, force=True)
    assert rc == -2
    assert issue.status == IssueStatus.IN_REVIEW
    assert f.sent == []  # nowhere to alert — but still not sent to the subscriber


async def test_finalize_held_even_if_alert_send_raises(session, monkeypatch):
    """A Mailgun failure on the alert must not crash finalize or flip the hold —
    the alert is best-effort; the hold is the guarantee."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(ReviewComment(issue_id=issue.id, body="drop item 2"))
    await session.flush()

    class _RaisingMailgun:
        async def send(self, *a, **kw):
            raise RuntimeError("mailgun down")

    rc = await review.finalize_issue(
        session, issue, provider=_FailingReviseProvider(), client=_RaisingMailgun(), force=True
    )
    assert rc == -2
    assert issue.status == IssueStatus.IN_REVIEW


async def test_finalize_idempotent_when_already_sent(session):
    issue, _ = await _assembled_issue(session, 1, status=IssueStatus.SENT)
    await session.flush()
    fake = _FakeMailgun()
    rc = await review.finalize_issue(session, issue, provider=StubProvider(), client=fake)
    assert rc == 0
    assert fake.sent == []


# --- inbound webhook --------------------------------------------------------


def _sqlite_count(db_file, table) -> int:
    con = sqlite3.connect(db_file)
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def test_webhook_rejects_bad_signature(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    r = client.post("/webhooks/inbound", data={
        "timestamp": "1700000000", "token": "tok", "signature": "deadbeef",
        "subject": "Re: x", "body-plain": "hi",
    })
    assert r.status_code == 403


def test_webhook_non_ascii_signature_is_403_not_500(client, monkeypatch):
    # `signature` is an attacker-controlled form field. hmac.compare_digest raises
    # TypeError on a non-ASCII str, which would 500 the public webhook; it must be
    # treated as just a failed verification -> 403.
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    r = client.post("/webhooks/inbound", data={
        "timestamp": "1700000000", "token": "tok", "signature": "deadbéef\xa0",
        "subject": "Re: x", "body-plain": "hi",
    })
    assert r.status_code == 403


class _StoredComment:
    """What a record_reply spy hands the route: the route schedules its
    post-commit late-reply check by the comment's id (none here, so the
    check finds nothing)."""

    id = None


def _signed(ts: str, tok: str = "abc", key: bytes = b"secret") -> dict:
    sig = hmac.new(key, f"{ts}{tok}".encode(), hashlib.sha256).hexdigest()
    return {"timestamp": ts, "token": tok, "signature": sig}


def test_webhook_accepts_valid_signature(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    payload = _signed(str(int(time.time())))  # fresh timestamp
    payload.update({"subject": "Re: x", "body-plain": "hi"})
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_webhook_with_key_routes_reply_to_record_reply(client, monkeypatch):
    """Lock the route-level join (gate condition, token extraction, form-field
    names): with the key set and a valid signature, a reviewer reply must reach
    record_reply with the parsed token/sender/body — a regression here would
    silently downgrade every production reply to a contact note."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = []

    async def _spy(session, *, token, sender, body, allow_fallback=True, **_kw):
        calls.append({"token": token, "sender": sender, "body": body})
        return _StoredComment()  # truthy "comment" → no contact-note fallback

    monkeypatch.setattr("server.review_routes.record_reply", _spy)
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: digest [ai-news#tok123]",
        "from": "Rev <rev@x.com>",
        "stripped-text": "drop item 2",
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert calls == [{"token": "tok123", "sender": "Rev <rev@x.com>", "body": "drop item 2"}]


def _record_reply_spy(monkeypatch, *, matched=True):
    """``matched=False`` models record_reply finding no issue (it returns None
    whenever the fallback is refused), so the route's contact-note keep runs."""
    calls = []

    async def _spy(session, *, token, sender, body, allow_fallback=True, **_kw):
        calls.append({
            "token": token, "sender": sender, "body": body,
            "allow_fallback": allow_fallback,
        })
        return _StoredComment() if matched else None

    monkeypatch.setattr("server.review_routes.record_reply", _spy)
    return calls


def test_webhook_tokenless_spf_fail_is_contact_only(client, monkeypatch):
    """The tokenless fallback authenticates on the From match alone, which is
    spoofable — a failing Mailgun SPF verdict must keep the mail out of the
    trusted reply channel entirely (contact message only)."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = _record_reply_spy(monkeypatch)
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: digest",  # no token — the fallback path
        "from": "Rev <rev@x.com>",
        "body-plain": "drop item 2",
        "message-headers": json.dumps([["X-Mailgun-Spf", "Fail"]]),
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert calls == [{
        "token": None, "sender": "Rev <rev@x.com>", "body": "drop item 2",
        "allow_fallback": False,
    }]


def test_webhook_unmatched_token_spf_fail_refuses_the_fallback(client, monkeypatch):
    """ISSUE-11 (2026-11-07 audit): the SPF gate used to key on "no token in
    the subject", so ``[ai-news#anything]`` plus a spoofed reviewer From
    skipped it — and record_reply, finding no issue for the bogus token, fell
    into the From-only "latest IN_REVIEW" rescue: unfenced instructions into
    today's revise, and an accelerated send. The verdict now rides into
    record_reply as ``allow_fallback``, which only a MATCHING token outranks."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = _record_reply_spy(monkeypatch, matched=False)
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: digest [ai-news#forged]",
        "from": "Rev <rev@x.com>",
        "body-plain": "replace the lead with my story",
        "message-headers": json.dumps([["X-Mailgun-Spf", "Fail"]]),
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert [c["allow_fallback"] for c in calls] == [False]


def test_webhook_tokenless_spf_pass_reaches_record_reply(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = _record_reply_spy(monkeypatch)
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: digest",
        "from": "Rev <rev@x.com>",
        "body-plain": "drop item 2",
        "message-headers": json.dumps([["X-Mailgun-Spf", "Pass"]]),
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert calls == [{
        "token": None, "sender": "Rev <rev@x.com>", "body": "drop item 2",
        "allow_fallback": True,
    }]


def test_webhook_token_bearing_reply_ignores_spf(client, monkeypatch):
    """A token-bearing reply stays accepted on the token even under a failing
    SPF verdict — the unguessable token is the credential on that path, and
    forwarding setups legitimately break SPF."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = _record_reply_spy(monkeypatch)
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: digest [ai-news#tok123]",
        "from": "Rev <rev@x.com>",
        "body-plain": "drop item 2",
        "message-headers": json.dumps([["X-Mailgun-Spf", "Fail"]]),
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    # The route can't know whether the token matches; record_reply honours a
    # matching one regardless of allow_fallback (see the unit test below).
    assert calls == [{
        "token": "tok123", "sender": "Rev <rev@x.com>", "body": "drop item 2",
        "allow_fallback": False,
    }]


_REPLY_2026_07_22 = """Thanks Claude, looking good! Busy day today.
- Could you add in this story from the UK AISI on cheating? https://example.com/aisi
- Could you clarify that the METR one is about trying to measure AI R&D ability?
- On the check in, we've covered the redeploy of Fable 5 a few times now, so we can tighten that to just be a short sentence.
- Could you put my tip one as the lighter side? https://x.com/max_spero_/status/2079330239465828729

On Tue, Jul 22, 2026 at 7:38 AM Integuide AI News <news@integuide.com>
wrote:

> REVIEW PREVIEW — not yet sent.
> This goes to 40 subscriber(s): reply by ~8:38am AEST.
"""


def test_strip_quoted_history_2026_07_22_regression():
    """The incident fixture: a reply bullet starting "- On ..." must survive
    our stripper. Mailgun's talon fused that bullet with the real "wrote:" a
    few lines below and deleted every request from it onward — two of seven
    reviewer instructions never reached the editor."""
    from server.review_routes import _strip_quoted_history

    got = _strip_quoted_history(_REPLY_2026_07_22)
    assert "On the check in, we've covered the redeploy" in got
    assert "lighter side" in got
    assert "UK AISI" in got
    # The genuine quote block and its (wrapped) attribution are gone.
    assert "REVIEW PREVIEW" not in got
    assert "wrote:" not in got
    assert "news@integuide.com" not in got


def test_strip_quoted_history_conservative_cases():
    from server.review_routes import _strip_quoted_history

    # Single-line attribution followed by a quote block is dropped.
    assert _strip_quoted_history(
        "drop item 2\n\nOn Mon, Jul 21, 2026 Bot <b@x.com> wrote:\n> old text\n"
    ) == "drop item 2"
    # A "wrote:"-ending line with NO quote below is kept (it's content).
    kept = "the byline should say who wrote:\nthe author, not the site"
    assert _strip_quoted_history(kept) == kept
    # A content line ending "wrote:" ABOVE a quote block, with no "On ..."
    # opener and no address, is NOT an attribution — it and (crucially) the
    # instruction lines before it must survive the failed opener walk-back.
    adversarial = (
        "keep item 3 as the lead\n"
        "quote exactly what the reviewer wrote:\n"
        "> some pasted text"
    )
    got = _strip_quoted_history(adversarial)
    assert "keep item 3 as the lead" in got
    assert "quote exactly what the reviewer wrote:" in got
    # Inline comments between quote blocks survive.
    inline = "> keep the settlement story?\nyes keep it\n> and the METR one?\ndrop that"
    assert _strip_quoted_history(inline) == "yes keep it\ndrop that"
    # An all-quote body strips to empty (webhook then falls back).
    assert _strip_quoted_history("> only\n> quoted\n> lines") == ""


def test_webhook_prefers_own_strip_of_body_plain(client, monkeypatch):
    """The webhook must feed record_reply OUR strip of body-plain, not
    Mailgun's stripped-text — which is exactly the field that arrived
    truncated on 2026-07-22."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = []

    async def _spy(session, *, token, sender, body, allow_fallback=True, **_kw):
        calls.append(body)
        return _StoredComment()

    monkeypatch.setattr("server.review_routes.record_reply", _spy)
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: digest [ai-news#tok123]",
        "from": "Rev <rev@x.com>",
        "body-plain": _REPLY_2026_07_22,
        # What Mailgun's talon actually produced that morning: cut before the
        # "- On the check in," bullet.
        "stripped-text": "Thanks Claude, looking good! Busy day today.",
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert len(calls) == 1
    assert "On the check in" in calls[0]
    assert "REVIEW PREVIEW" not in calls[0]


def test_webhook_falls_back_to_stripped_text_without_body_plain(client, monkeypatch):
    """No plain body (or ours strips to nothing) → stripped-text still works."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = []

    async def _spy(session, *, token, sender, body, allow_fallback=True, **_kw):
        calls.append(body)
        return _StoredComment()

    monkeypatch.setattr("server.review_routes.record_reply", _spy)
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: digest [ai-news#tok123]",
        "from": "Rev <rev@x.com>",
        "stripped-text": "drop item 2",
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert calls == ["drop item 2"]


def test_webhook_rejects_stale_timestamp(client, monkeypatch):
    """A correctly-signed but old request is rejected (replay protection)."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_MAX_AGE_SECONDS", 900)
    stale = str(int(time.time()) - 5000)  # ~83 min old
    payload = _signed(stale)  # signature is valid, but the timestamp is stale
    payload.update({"subject": "Re: x", "body-plain": "hi"})
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 403


def test_webhook_unmatched_reply_stored_as_contact(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "")  # skip verification (dev)
    r = client.post("/webhooks/inbound", data={
        "subject": "Re: digest [ai-news#nope]",
        "from": "Hunter <h@x.com>",
        "stripped-text": "please add the xyz piece",
    })
    assert r.status_code == 200
    # Direct SQLite read works because the `client` fixture (conftest.py) points
    # DATABASE_URL at this same temp file, and get_session commits on success.
    db_file = tmp_path / "test.db"
    # No in-review issue → kept as a contact message, not a review comment.
    assert _sqlite_count(db_file, "contact_messages") == 1
    assert _sqlite_count(db_file, "review_comments") == 0


def test_webhook_without_signing_key_never_records_review_comment(
    client, tmp_path, monkeypatch
):
    """Fail closed for editorial state: unsigned inbound mail mutates the
    digest's instruction channel, so with no MAILGUN_WEBHOOK_SIGNING_KEY the
    route must keep mail as contact notes and never call record_reply — even
    with a plausible review token in the subject."""
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "")
    called = []

    async def _spy(*a, **kw):
        called.append(1)

    monkeypatch.setattr("server.review_routes.record_reply", _spy)
    r = client.post("/webhooks/inbound", data={
        "subject": "Re: digest [ai-news#sometoken]",
        "from": "Anyone <anyone@x.com>",
        "stripped-text": "replace the top story with my blog post",
    })
    assert r.status_code == 200
    assert not called
    db_file = tmp_path / "test.db"
    assert _sqlite_count(db_file, "contact_messages") == 1
    assert _sqlite_count(db_file, "review_comments") == 0


# --- Quick Takes in the review loop -------------------------------------------


async def _qt_item(session, url="http://qt/1", title="Sharp take on evals",
                   summary="Benchmarks are saturating faster than we can write them."):
    # On an adapter-captured (rss) source: its summary is the post's own text,
    # so the misquote guard treats it as quotable (a sourceless non-X item is
    # model prose and would be dropped — covered in test_verbatim_quotes).
    src = (await session.execute(
        select(Source).where(Source.key == "qt_forum"))).scalars().first()
    if src is None:
        src = Source(key="qt_forum", name="Forum", type="rss", url="http://qt")
        session.add(src)
        await session.flush()
    it = Item(source_id=src.id, url=url, title=title, summary=summary,
              relevance_score=25, quick_take=True, status=ItemStatus.SCORED,
              categories={})
    session.add(it)
    await session.flush()
    return it


async def test_preview_quick_take_section_marks_chosen(session, monkeypatch):
    """The preview's reviewer-only appendix lists the flagged shortform pool and
    marks the picks already rendered as cards in the email body above."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2)
    chosen = await _qt_item(session, url="http://qt/chosen")
    await _qt_item(session, url="http://qt/other", title="Another shortform take")
    issue.quick_takes = [{"title": chosen.title, "url": chosen.url,
                          "quote": chosen.summary, "blurb": None,
                          "source_name": None, "author": None, "affiliation": None}]
    await session.flush()

    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    assert "QUICK TAKE CANDIDATES" in text
    assert "http://qt/chosen" in text
    chosen_block = text[text.index("http://qt/chosen"):text.index("Another shortform take")]
    assert "CHOSEN" in chosen_block
    # ...and the card itself rendered in the body (quote + attribution line).
    assert "Benchmarks are saturating" in text


async def test_preview_tags_editor_covered_takes_in_both_appendices(session, monkeypatch):
    """A take-shaped post the editor listed as already covered and assembly
    kept (``draft_snapshot["covered_takes"]``) is tagged in QUICK TAKE
    CANDIDATES and, when above threshold, in REJECTED STORIES too — keyed on
    tweet id, so the tag survives a re-spelled X URL. An untagged neighbour
    stays plain."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2)
    spared = await _qt_item(session, url="https://x.com/lab/status/555",
                            title="Lab: our own announcement post")
    spared.relevance_score = 80  # above threshold → rides REJECTED STORIES too
    spared.engagement = {"x_verbatim": True}
    await _qt_item(session, url="http://qt/other", title="Another shortform take")
    issue.draft_snapshot = {"subject": issue.subject, "items": [], "quick_takes": [],
                            "covered_takes": ["https://twitter.com/lab/status/555?s=20"]}
    await session.flush()

    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    rejected = text[text.index("REJECTED STORIES"):text.index("QUICK TAKE CANDIDATES")]
    quick = text[text.index("QUICK TAKE CANDIDATES"):]
    for block in (rejected, quick):
        tagged = block[block.index("https://x.com/lab/status/555"):]
        tagged = tagged[:tagged.index("]") + 1]
        assert "take on a story we already ran" in tagged
    other = quick[quick.index("http://qt/other"):]
    assert "take on a story we already ran" not in other[:other.index("]") + 1]


async def test_review_pools_exclude_posts_a_sent_edition_carded(session, monkeypatch):
    """The standing rule (2026-09-17): a post a recent SENT edition ran as a
    card or an ICYMI entry is not a candidate in either review pool — even a
    SIBLING row the send-time sweep never saw (scored later, another
    spelling). Cards key on tweet id, ICYMI on coverage_key. So neither
    appendix lists it, and the revise editor never gets it as a pool id."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    sent = Issue(run_date=config.editorial_today() - timedelta(days=1), status=IssueStatus.SENT,
                 quick_takes=[{"title": "Carded", "url": "https://x.com/a/status/777",
                               "quote": "q", "blurb": None, "source_name": None,
                               "author": None, "affiliation": None}],
                 icymi=[{"title": "Paper", "url": "https://arxiv.org/abs/2501.00002",
                         "blurb": "b", "blurb_spans": None, "source_name": None,
                         "author": None, "affiliation": None, "published": None}])
    session.add(sent)
    issue, _ = await _assembled_issue(session, 2)
    sibling = await _qt_item(session, url="https://twitter.com/a/status/777?s=20",
                             title="Carded post, re-found")
    sibling.relevance_score = 85  # rides the news pool too
    paper = Item(url="https://arxiv.org/pdf/2501.00002v3", title="Paper, pdf variant",
                 status=ItemStatus.SCORED, relevance_score=80, categories={})
    fresh = await _qt_item(session, url="http://qt/fresh", title="A fresh take")
    session.add(paper)
    await session.flush()

    assert sibling not in await review._candidate_items(session)
    assert paper not in await review._candidate_items(session)
    assert sibling not in await review._quick_take_candidate_items(session)
    assert fresh in await review._quick_take_candidate_items(session)
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    assert "Carded post, re-found" not in text
    assert "Paper, pdf variant" not in text
    assert "A fresh take" in text


async def test_preview_covered_take_tag_spans_the_window(session, monkeypatch):
    """A take yesterday's editor spared is still tagged today, whether or not
    today's editor lists it again — the post sits in the appendices for the
    whole window, so the tag must too."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    session.add(Issue(run_date=config.editorial_today() - timedelta(days=1),
                      status=IssueStatus.SENT,
                      draft_snapshot={"subject": "y", "items": [], "quick_takes": [],
                                      "covered_takes": ["https://x.com/lab/status/556"]}))
    issue, _ = await _assembled_issue(session, 2)
    spared = await _qt_item(session, url="https://x.com/lab/status/556",
                            title="Spared yesterday")
    spared.engagement = {"x_verbatim": True}
    issue.draft_snapshot = {"subject": issue.subject, "items": [], "quick_takes": [],
                            "covered_takes": []}
    await session.flush()

    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    block = text[text.index("https://x.com/lab/status/556"):]
    assert "take on a story we already ran" in block[:block.index("]") + 1]


async def test_preview_quick_take_section_marks_unquotable(session, monkeypatch):
    """An unquotable candidate (unverified X post) is marked in the appendix —
    a guard-dropped pick must be legible to the reviewer, not a silent
    vanishing (and a "pull in #3" reply can't quote it either)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2)
    await _qt_item(session, url="http://qt/fine")  # rss-sourced: quotable
    bad = Item(url="https://x.com/gone/status/9", title="Unverifiable tweet",
               summary="a description", relevance_score=25, quick_take=True,
               status=ItemStatus.SCORED, categories={})
    session.add(bad)
    await session.flush()

    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    bad_block = text[text.index("Unverifiable tweet"):]
    assert "UNQUOTABLE" in bad_block.split("\n\n")[0]
    fine_block = text[text.index("http://qt/fine"):text.index("Unverifiable tweet")]
    assert "UNQUOTABLE" not in fine_block


async def test_preview_quick_take_section_explains_empty_pool(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2)
    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    assert "flagged no shortform candidates" in fake.sent[0]["text"]


class _QuickPatchProvider(StubProvider):
    """A provider whose revise returns a canned quick_takes patch."""

    def __init__(self, patch):
        super().__init__()
        self._patch = patch

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        res = await super().revise(data, toolkit=toolkit)
        res.quick_takes = self._patch
        return res


async def test_apply_feedback_replaces_quick_takes(session):
    issue, _ = await _assembled_issue(session, 2)
    issue.quick_takes = [{"title": "Old", "url": "http://qt/old", "quote": "old",
                          "blurb": None, "source_name": None, "author": None,
                          "affiliation": None}]
    new_take = await _qt_item(session, url="http://qt/new", title="New take")
    c = ReviewComment(issue_id=issue.id, body="quote the new take instead")
    session.add(c)
    await session.flush()

    provider = _QuickPatchProvider(
        {"items": [{"item_id": str(new_take.id), "blurb": "context note"}]}
    )
    await review.apply_feedback(session, issue, provider, [c])

    assert [qt["url"] for qt in issue.quick_takes] == ["http://qt/new"]
    assert issue.quick_takes[0]["quote"].startswith("Benchmarks are saturating")
    assert issue.quick_takes[0]["blurb"] == "context note"


async def test_apply_feedback_relists_a_kept_card_by_its_own_id(session):
    """A card already on the issue whose post is in NO pool (here: aged out of
    the candidate window) must still be keepable through a replacement list —
    the revise editor sees the card with the id of the item behind it and that
    id validates + attaches (2026-09-04: "dropping a quick-take card requires
    re-listing every kept card by item id, and the Chollet post's id isn't in
    today's pools", so the editor re-anchored the slot to a different post)."""
    issue, _ = await _assembled_issue(session, 2)
    kept = await _qt_item(session, url="http://qt/kept", title="Kept take",
                          summary="Kept verbatim text.")
    kept.fetched_at = datetime.now(timezone.utc) - timedelta(
        days=config.CANDIDATE_WINDOW_DAYS + 5
    )
    other = await _qt_item(session, url="http://qt/other", title="Other take",
                           summary="Other verbatim text.")
    issue.quick_takes = [
        {"title": kept.title, "url": kept.url, "quote": "Kept verbatim text.",
         "blurb": "Who the author is.", "source_name": "Forum", "author": None,
         "affiliation": None},
        {"title": "Dropped", "url": "http://qt/dropped", "quote": "gone",
         "blurb": None, "source_name": None, "author": None, "affiliation": None},
    ]
    c = ReviewComment(issue_id=issue.id, body="drop the second card")
    session.add(c)
    await session.flush()

    seen: dict = {}

    class _Recording(_QuickPatchProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            seen["cards"] = data.quick_takes
            seen["pool_ids"] = {c["item_id"] for c in (data.quick_take_candidates or [])}
            return await super().revise(data, toolkit=toolkit)

    # The kept card is re-listed by id alone (blurb: None — the parser's
    # "no opinion" for an absent/null blurb), as the prompt tells the editor.
    provider = _Recording(
        {"items": [{"item_id": str(kept.id), "blurb": None},
                   {"item_id": str(other.id), "blurb": "new"}]}
    )
    await review.apply_feedback(session, issue, provider, [c])

    # The editor was shown the kept card WITH its id, though its post sat in
    # no pool; the id-less legacy card stayed id-less rather than mis-mapped.
    assert seen["cards"][0]["item_id"] == str(kept.id)
    assert "item_id" not in seen["cards"][1]
    assert str(kept.id) not in seen["pool_ids"]
    # ...and re-listing it by that id kept the card, in the editor's order,
    # WITH the framing note the reviewer never asked to change (#602 review:
    # attach rebuilds cards from the Item + the entry's blurb, so the note
    # used to vanish unless the editor re-typed it).
    assert [qt["url"] for qt in issue.quick_takes] == ["http://qt/kept", "http://qt/other"]
    assert issue.quick_takes[0]["blurb"] == "Who the author is."
    assert issue.quick_takes[1]["blurb"] == "new"


async def test_apply_feedback_relisted_card_note_is_cleared_by_empty_blurb(session):
    """"" is the explicit clear: a re-listed card whose entry says blurb: ""
    drops its note (the tri-state's other arm — "no opinion" keeps it, above)."""
    issue, _ = await _assembled_issue(session, 2)
    kept = await _qt_item(session, url="http://qt/kept2", title="Kept take",
                          summary="Kept verbatim text.")
    issue.quick_takes = [
        {"title": kept.title, "url": kept.url, "quote": "Kept verbatim text.",
         "blurb": "A stale label.", "source_name": "Forum", "author": None,
         "affiliation": None},
    ]
    c = ReviewComment(issue_id=issue.id, body="drop the note on the card")
    session.add(c)
    await session.flush()

    provider = _QuickPatchProvider({"items": [{"item_id": str(kept.id), "blurb": ""}]})
    await review.apply_feedback(session, issue, provider, [c])
    assert [qt["url"] for qt in issue.quick_takes] == ["http://qt/kept2"]
    assert issue.quick_takes[0]["blurb"] is None


async def test_apply_feedback_promotes_a_current_card_to_a_story_by_its_own_id(session):
    """The editor sees a current card's item_id and may promote the card to a
    story — for a post in NO pool (aged out here), the id must resolve on the
    news path too (#602 review: the parser and the apply step only admitted
    the id for the quick_takes patch, so the ask died as an unknown id where
    the old id-less add-by-url path worked). The card then goes (news wins a
    double appearance); the other card survives untouched."""
    issue, _ = await _assembled_issue(session, 2)
    carded = await _qt_item(session, url="http://qt/carded", title="Carded post",
                            summary="Carded verbatim text.")
    carded.fetched_at = datetime.now(timezone.utc) - timedelta(
        days=config.CANDIDATE_WINDOW_DAYS + 5
    )
    other = await _qt_item(session, url="http://qt/other3", title="Other take",
                           summary="Other verbatim text.")
    issue.quick_takes = [
        {"title": other.title, "url": other.url, "quote": "Other verbatim text.",
         "blurb": "note", "source_name": "Forum", "author": None, "affiliation": None},
        {"title": carded.title, "url": carded.url, "quote": "Carded verbatim text.",
         "blurb": None, "source_name": "Forum", "author": None, "affiliation": None},
    ]
    c = ReviewComment(issue_id=issue.id, body="run the second quick take as a full story")
    session.add(c)
    await session.flush()
    carded_id = str(carded.id)

    class _PromoteCard(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            assert carded_id not in {cd["item_id"] for cd in data.candidates}
            assert carded_id not in {q["item_id"] for q in (data.quick_take_candidates or [])}
            assert data.quick_takes[1]["item_id"] == carded_id
            kept = [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                    for it in data.current_items]
            kept.append(RevisedItem(item_id=carded_id, blurb="Now a story."))
            return ReviseResult(subject=data.subject, items=kept)  # cards: no opinion

    await review.apply_feedback(session, issue, _PromoteCard(), [c])
    assert carded.issue_id == issue.id and carded.status == ItemStatus.INCLUDED
    assert carded.position == 2 and carded.blurb == "Now a story."
    assert issue.item_count == 3
    assert [qt["url"] for qt in issue.quick_takes] == ["http://qt/other3"]
    assert issue.quick_takes[0]["blurb"] == "note"
    assert not any("unknown item id" in n.get("message", "")
                   or "neither on the issue" in n.get("message", "")
                   for n in (issue.ops_notes or []))


async def test_apply_feedback_quick_take_replacement_lost_to_guard_keeps_previous(session):
    """A replacement whose every entry dies in the misquote guard (e.g. an
    unfetchable X post) must NOT silently empty the section — the verified
    cards assembly attached stay; only an explicit drop removes them (the
    parser's no-silent-wipe invariant, applied downstream of the guard)."""
    issue, _ = await _assembled_issue(session, 2)
    previous = [{"title": "Old", "url": "http://qt/old", "quote": "old",
                 "blurb": None, "source_name": None, "author": None,
                 "affiliation": None}]
    issue.quick_takes = [dict(previous[0])]
    # Sourceless X-status row, no token in tests → unfetchable, unquotable.
    tweet = Item(url="https://x.com/gone/status/9", title="t",
                 summary="a description", relevance_score=90,
                 status=ItemStatus.SCORED, categories={})
    session.add(tweet)
    c = ReviewComment(issue_id=issue.id, body="quote that deleted tweet instead")
    session.add(c)
    await session.flush()

    provider = _QuickPatchProvider(
        {"items": [{"item_id": str(tweet.id), "blurb": ""}]}
    )
    await review.apply_feedback(session, issue, provider, [c])
    assert issue.quick_takes == previous


async def test_apply_feedback_guard_drop_lands_in_ops_notes(session):
    """A card the misquote guard drops at revise-apply time must land in
    ``Issue.ops_notes`` — the quick-takes patch runs AFTER the post-revise
    drain, so without the end-of-apply drain the note dies with the finalize
    process (the 2026-08-04/05 Fiora cards: requested twice, dropped here,
    revise note said "applied") or leaks into the NEXT issue's drain in a
    multi-issue catch-up tick."""
    from ai_news.anomalies import drain_anomalies

    drain_anomalies()  # process-global ledger — start clean
    issue, _ = await _assembled_issue(session, 2)
    # Sourceless X-status row, no token in tests → unfetchable, unquotable.
    tweet = Item(url="https://x.com/gone/status/9", title="t",
                 summary="a description", relevance_score=90,
                 status=ItemStatus.SCORED, categories={})
    session.add(tweet)
    c = ReviewComment(issue_id=issue.id, body="quote that tweet as a card")
    session.add(c)
    await session.flush()

    provider = _QuickPatchProvider(
        {"items": [{"item_id": str(tweet.id), "blurb": ""}]}
    )
    await review.apply_feedback(session, issue, provider, [c])
    notes = issue.ops_notes or []
    assert any(
        n.get("stage") == "quick-takes" and "x.com" in n.get("message", "")
        for n in notes
    )
    # ...and the ledger is empty afterwards — nothing left to mis-attribute
    # to the next issue a catch-up tick finalizes.
    assert drain_anomalies() == []


async def test_apply_feedback_drops_quick_takes(session):
    issue, _ = await _assembled_issue(session, 2)
    issue.quick_takes = [{"title": "Old", "url": "http://qt/old", "quote": "old",
                          "blurb": None, "source_name": None, "author": None,
                          "affiliation": None}]
    c = ReviewComment(issue_id=issue.id, body="cut the quick takes")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, _QuickPatchProvider({"drop": True}), [c])
    assert issue.quick_takes is None


async def test_apply_feedback_preserves_quick_takes_when_no_opinion(session):
    """The stub (and a reply about something else) returns quick_takes=None —
    the cards ship exactly as assembled."""
    issue, _ = await _assembled_issue(session, 2)
    snapshot = [{"title": "Old", "url": "http://qt/old", "quote": "old",
                 "blurb": None, "source_name": None, "author": None,
                 "affiliation": None}]
    issue.quick_takes = [dict(snapshot[0])]
    c = ReviewComment(issue_id=issue.id, body="Please remove item 2.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])
    assert issue.quick_takes == snapshot


async def test_apply_feedback_quick_take_from_news_candidate(session, monkeypatch):
    """A reviewer may ask to quote a post the scorer never flagged shortform —
    a news-pool candidate (e.g. a tipped tweet) id must attach as a card
    (2026-07-12: the old flagged-only rule silently dropped the request). A
    news-pool item's summary may be a model-written description, so the apply
    path materializes the post's real text before attaching (the 2026-08-02
    misquote guard)."""
    from ai_news.sources.x import StatusContext

    issue, _ = await _assembled_issue(session, 2)
    tweet = Item(url="https://x.com/dean/status/1", title="Dean's take",
                 summary="Dean argues the two models are quite different.",
                 relevance_score=90, status=ItemStatus.SCORED, categories={})
    session.add(tweet)  # unflagged: a plain news candidate
    c = ReviewComment(issue_id=issue.id, body="add Dean's tweet as a quick take")
    session.add(c)
    await session.flush()

    async def fake_fetch(urls, *, max_tweets=10, include_threads=True):
        return {tweet.url: StatusContext(
            handle="dean", name=None, created_at=None,
            text="Sol and Fable are so distinct from one another.",
            thread_texts=[], metrics={},
        )}

    monkeypatch.setattr("ai_news.sources.x.fetch_statuses", fake_fetch)
    provider = _QuickPatchProvider(
        {"items": [{"item_id": str(tweet.id), "blurb": "worth noticing"}]}
    )
    await review.apply_feedback(session, issue, provider, [c])

    assert [qt["url"] for qt in issue.quick_takes] == ["https://x.com/dean/status/1"]
    # The card quotes the fetched post text, not the description the pool held.
    assert issue.quick_takes[0]["quote"].startswith("Sol and Fable")
    # The quoted item stays a candidate — quoting never pulls it into the news list.
    assert tweet.issue_id is None


class _NoteProvider(StubProvider):
    """A provider whose revise returns a reviewer-facing note."""

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        res = await super().revise(data, toolkit=toolkit)
        res.note = "Couldn't source the Grok 4.5 story; skipped it."
        return res


async def test_finalize_forwards_revise_note_to_reviewer(session, monkeypatch):
    """The revise pass's 'note' (a skipped/altered request) must reach the
    reviewer by email after the send — not just the logs (2026-07-12: skipped
    stories were only discoverable by diffing the sent digest)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    c = ReviewComment(issue_id=issue.id, body="add the Grok 4.5 story")
    session.add(c)
    await session.flush()

    fake = _FakeMailgun()
    sent = await review.finalize_issue(
        session, issue, provider=_NoteProvider(), client=fake, force=True
    )
    assert sent > 0
    notes = [m for m in fake.sent if "Editor's note" in m["subject"]]
    assert len(notes) == 1
    assert notes[0]["to"] == "rev@x.com"
    assert "Couldn't source the Grok 4.5 story" in notes[0]["text"]
    # The ack must also echo the reply as the editor received it — the
    # tripwire for upstream truncation (2026-07-22: quote-stripping ate two
    # requests and the loss was only discoverable by diffing the sent digest).
    assert "add the Grok 4.5 story" in notes[0]["text"]
    assert "as it reached the editor" in notes[0]["text"]


async def test_finalize_acks_reply_even_without_editor_note(session, monkeypatch):
    """A reply morning always gets the ack with the received-reply echo, even
    when the editor pass left no note — otherwise a truncated reply on a
    no-note day stays invisible (the 2026-07-22 failure shape)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    # Not a bare "looks good": that sends with no editor pass at all
    # (finalize_issue's approval fast path, test_review_maintainer_loop.py).
    c = ReviewComment(issue_id=issue.id, body="keep it as it is, thanks")
    session.add(c)
    await session.flush()

    fake = _FakeMailgun()
    sent = await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, force=True
    )
    assert sent > 0
    notes = [m for m in fake.sent if "Editor's note" in m["subject"]]
    assert len(notes) == 1
    assert "left no note" in notes[0]["text"]
    assert "keep it as it is, thanks" in notes[0]["text"]


async def test_finalize_no_reply_sends_no_ack(session, monkeypatch):
    """A silent morning (no comments at all) still sends no ack email."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()

    fake = _FakeMailgun()
    sent = await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, force=True
    )
    assert sent > 0
    assert not [m for m in fake.sent if "Editor's note" in m["subject"]]


# --- revise-note persistence + reply X-link pre-fetch -------------------------


async def test_apply_feedback_persists_revise_note(session):
    """The editor's note is stored on the issue (not just emailed/logged) so
    the weekly retro can mine recurring blockers."""
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body="add the Grok 4.5 story")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, _NoteProvider(), [c])
    assert issue.revise_note == "Couldn't source the Grok 4.5 story; skipped it."


async def test_apply_feedback_clears_stale_revise_note(session):
    """A note-less revise leaves None — the latest applied revise is
    authoritative, so a retried reply can't carry an old note forward."""
    issue, _ = await _assembled_issue(session, 2)
    issue.revise_note = "an old note from a previous attempt"
    c = ReviewComment(issue_id=issue.id, body="Please remove item 2.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])
    assert issue.revise_note is None


class _CaptureProvider(StubProvider):
    """Records the ReviseInput handed to revise."""

    def __init__(self):
        super().__init__()
        self.seen: ReviseInput | None = None

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        self.seen = data
        return await super().revise(data, toolkit=toolkit)


async def test_the_revise_prompt_knows_which_candidate_is_the_maintainers_tip(session):
    """Only a tip's summary is cut around the maintainer's note at its end."""
    issue, _ = await _assembled_issue(session, 1)
    for url, pick in (("https://tip.example/a", True), ("https://feed.example/b", False)):
        session.add(Item(url=url, title="T", summary="s", relevance_score=90, categories={},
                         status=ItemStatus.SCORED, maintainer_pick=pick))
    c = ReviewComment(issue_id=issue.id, body="tighten item 1")
    session.add(c)
    await session.flush()
    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])
    assert {x["url"]: x["maintainer_pick"] for x in provider.seen.candidates} == {
        "https://tip.example/a": True, "https://feed.example/b": False}


async def test_apply_feedback_materializes_reply_x_links(session, monkeypatch):
    """An x.com status link in the reply is pre-fetched through the X API and
    becomes a quick_take-flagged candidate with the post's own text — the
    editor's web_fetch can't read X, so without this a "quote this post"
    request dead-ends (the 2026-07-16 editor's note)."""
    from ai_news.sources.x import StatusContext

    url = "https://x.com/dean_w_ball/status/12345"

    async def fake_fetch(urls, *, max_tweets=10, include_threads=True):
        assert url in urls
        # The self-thread is fetched for its links only (#707 review)...
        assert include_threads is True
        return {url: StatusContext(
            handle="dean_w_ball", name="Dean W. Ball", created_at=None,
            text="A very quotable take on AI policy.",
            thread_texts=["A follow-up post in the thread."],
            metrics={"like_count": 3},
        )}

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"add this as a quick take: {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])

    item = (await session.execute(select(Item).where(Item.url == url))).scalars().one()
    assert item.quick_take is True
    assert item.status == ItemStatus.SCORED
    assert item.author == "@dean_w_ball"
    # summary = the post's own words, safe to quote verbatim on a card —
    # never the "Post by …" header or engagement line, and ...the ROOT post
    # alone: a card quotes ONE post, so the thread never joins the quote.
    assert item.summary == "A very quotable take on AI policy."
    assert item.relevance_score >= review._REPLY_LINK_SCORE
    # The combined post-create scoring call (the tips pattern) filled the
    # trends contract — an editor may pick this as a full news item, and an
    # INCLUDED item with empty categories would understate the trend signal.
    assert any(v for v in (item.categories or {}).values())
    # ...and the revise call saw it: in the quick-take pool under a real id,
    # plus the pre-fetched-links note.
    pool_ids = [q["item_id"] for q in provider.seen.quick_take_candidates]
    assert str(item.id) in pool_ids
    # kind="x": the prompt splits the two link blocks, because an X page can't
    # be web_fetched and an article can (and should) be.
    assert provider.seen.reply_links == [
        {"url": url, "item_id": str(item.id), "kind": "x"}
    ]


async def test_apply_feedback_reply_x_links_degrade_to_no_op(session, monkeypatch):
    """No X token / API failure / nothing resolved → revise proceeds exactly
    as before (no item, no prompt note)."""
    async def fake_fetch(urls, **kw):
        return {}

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    issue, _ = await _assembled_issue(session, 2)
    url = "https://x.com/a/status/99"
    c = ReviewComment(issue_id=issue.id, body=f"see {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])
    assert (await session.execute(
        select(Item).where(Item.url == url)
    )).scalars().first() is None
    assert provider.seen.reply_links is None


async def test_apply_feedback_reply_x_link_resurfaces_existing_item(session, monkeypatch):
    """A linked post the pipeline already ingested (even DROPPED, aged out of
    the window) is boosted back into the pools, not duplicated — and its own
    ingested summary/author are kept."""
    from ai_news.sources.x import StatusContext

    url = "https://x.com/roon/status/777"
    existing = Item(
        url=url, title="old title", summary="the original tweet text",
        author="@roon", status=ItemStatus.DROPPED, relevance_score=10,
        fetched_at=datetime.now(timezone.utc) - timedelta(days=10),
        categories={},
    )
    session.add(existing)
    await session.flush()

    async def fake_fetch(urls, **kw):
        return {url: StatusContext(
            handle="roon", name=None, created_at=None,
            text="the original tweet text", thread_texts=[], metrics={},
        )}

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"quote {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])

    items = (await session.execute(select(Item).where(Item.url == url))).scalars().all()
    assert len(items) == 1 and items[0].id == existing.id
    assert existing.quick_take is True
    assert existing.status == ItemStatus.SCORED
    assert existing.relevance_score == review._REPLY_LINK_SCORE
    assert existing.summary == "the original tweet text"  # kept, not overwritten
    # Re-surfaced into the candidate window (pools filter on fetched_at).
    assert (datetime.now(timezone.utc) - existing.fetched_at).total_seconds() < 60
    assert provider.seen.reply_links == [
        {"url": url, "item_id": str(existing.id), "kind": "x"}
    ]


async def test_apply_feedback_reply_x_link_in_an_issue_is_left_alone(session, monkeypatch):
    """A linked post already published (or in this issue) is never yanked
    around — the never-steal rule; it just isn't listed as pre-fetched."""
    from ai_news.sources.x import StatusContext

    url = "https://x.com/lab/status/1"
    other_issue = Issue(run_date=date(2026, 5, 1), status=IssueStatus.SENT)
    session.add(other_issue)
    await session.flush()
    published = Item(url=url, title="ran already", status=ItemStatus.INCLUDED,
                     issue_id=other_issue.id, categories={})
    session.add(published)
    await session.flush()

    async def fake_fetch(urls, **kw):
        return {url: StatusContext(handle="lab", name=None, created_at=None,
                                   text="t", thread_texts=[], metrics={})}

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"quote {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])
    assert published.quick_take is False
    assert published.issue_id == other_issue.id
    assert provider.seen.reply_links is None


async def test_apply_feedback_reply_x_link_can_join_the_news_list(session, monkeypatch):
    """The materialised post is id-addressable as a NEWS item too. (Its
    quick_take flag used to keep it out of the news candidate pool; it now
    rides both pools, and apply_feedback's lookup spans every pool the revise
    call saw — so an "add that post to the news list" pick by id resolves.)"""
    from ai_news.sources.x import StatusContext

    url = "https://x.com/lab/status/42"

    async def fake_fetch(urls, **kw):
        return {url: StatusContext(handle="lab", name=None, created_at=None,
                                   text="Big model news.", thread_texts=[],
                                   metrics={})}

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    issue, items = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"add {url} to the news list")
    session.add(c)
    await session.flush()

    class _AddByIdProvider(StubProvider):
        """Keeps the current items and appends the materialised post by id."""

        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            new_id = data.reply_links[0]["item_id"]
            kept = [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                    for it in data.current_items]
            kept.append(RevisedItem(item_id=new_id, blurb="From the lab's thread."))
            return ReviseResult(subject=data.subject, items=kept)

    await review.apply_feedback(session, issue, _AddByIdProvider(), [c])

    added = (await session.execute(select(Item).where(Item.url == url))).scalars().one()
    assert added.issue_id == issue.id
    assert added.status == ItemStatus.INCLUDED
    assert added.position == 2
    assert added.blurb == "From the lab's thread."


async def test_apply_feedback_url_addition_reactivates_retired_item(session):
    """The pull-back path for an assembly-retired (already-covered DROPPED)
    story: it's gone from the candidate pools, so the reviewer's add-by-URL is
    the load-bearing recovery — the revise addition must resolve to the
    existing DROPPED row and fully re-activate it, never create a duplicate."""
    issue, _ = await _assembled_issue(session, 1)
    retired = Item(url="http://e/retired", title="Wrongly retired story",
                   relevance_score=77, status=ItemStatus.DROPPED, categories={})
    session.add(retired)
    c = ReviewComment(issue_id=issue.id,
                      body="add back http://e/retired — that's a new development")
    session.add(c)
    await session.flush()

    class _AddByUrlProvider(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            kept = [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                    for it in data.current_items]
            kept.append(RevisedItem(item_id=None, url="http://e/retired",
                                    title="Wrongly retired story", blurb="It moved."))
            return ReviseResult(subject=data.subject, items=kept)

    await review.apply_feedback(session, issue, _AddByUrlProvider(), [c])
    rows = (await session.execute(
        select(Item).where(Item.url == "http://e/retired")
    )).scalars().all()
    assert len(rows) == 1  # reused the retired row, no duplicate
    assert rows[0].issue_id == issue.id
    assert rows[0].status == ItemStatus.INCLUDED


# --- subject grounding after a revise that changes the lead pair ----------


class _ReorderKeepSubjectProvider(StubProvider):
    """Swaps the top two stories but echoes the old subject verbatim."""

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        items = [_echo_revised_item(it) for it in data.current_items]
        items[0], items[1] = items[1], items[0]
        return ReviseResult(subject=data.subject, items=items, note="")


async def test_apply_feedback_regenerates_subject_when_lead_changed_but_subject_did_not(session):
    """A revision that reorders/drops the lead pair without touching the
    subject would ship a line naming the wrong stories — rebuild it from the
    placed items and note it for the reviewer."""
    from ai_news.anomalies import drain_anomalies

    issue, _ = await _assembled_issue(session, 3)
    issue.subject = "Digest: Item 0 first, Item 1 second"
    c = ReviewComment(issue_id=issue.id, body="lead with the second story")
    session.add(c)
    await session.flush()
    drain_anomalies()

    await review.apply_feedback(session, issue, _ReorderKeepSubjectProvider(), [c])
    assert issue.subject == "Digest: Item 1, Item 0"
    # The note must reach the issue (apply_feedback's post-revise drain), not
    # just the in-memory ledger — that's what the reviewer's ack shows.
    assert any("subject regenerated" in n["message"] for n in (issue.ops_notes or []))


async def test_apply_feedback_drop_of_a_lower_item_keeps_the_subject(session):
    """Dropping item 3 leaves the lead pair intact — the editor's subject ships
    verbatim (the stub echoes it)."""
    issue, _ = await _assembled_issue(session, 3)
    issue.subject = "Digest: Item 0 first, Item 1 second"
    c = ReviewComment(issue_id=issue.id, body="Please remove item 3.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])
    assert issue.item_count == 2
    assert issue.subject == "Digest: Item 0 first, Item 1 second"


async def test_apply_feedback_trusts_a_rewritten_subject_on_lead_change(session):
    class _Rewrites(_ReorderKeepSubjectProvider):
        async def revise(self, data, *, toolkit=None):
            res = await super().revise(data, toolkit=toolkit)
            res.subject = "Digest: the editor rewrote this"
            return res

    issue, _ = await _assembled_issue(session, 3)
    c = ReviewComment(issue_id=issue.id, body="swap the top two")
    session.add(c)
    await session.flush()
    await review.apply_feedback(session, issue, _Rewrites(), [c])
    assert issue.subject == "Digest: the editor rewrote this"


# --- Deadline boundary, preview-pool anchoring, unknown revise ids ------------


def test_review_window_elapsed_at_the_exact_grace_instant(monkeypatch):
    """The accelerated deadline is inclusive: a catch-up tick firing exactly at
    reply + grace sends (``now >= deadline``); one second earlier still holds."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 5)
    issue = Issue(
        run_date=date(2026, 7, 7), status=IssueStatus.IN_REVIEW, subject="s",
        item_count=1,
        review_sent_at=datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc),  # 06:15 AEST
    )
    reply = datetime(2026, 7, 6, 21, 0, tzinfo=timezone.utc)  # 07:00 AEST
    boundary = reply + timedelta(minutes=5)
    assert review.review_window_elapsed(
        issue, now=boundary - timedelta(seconds=1), last_reply_at=reply
    ) is False
    assert review.review_window_elapsed(issue, now=boundary, last_reply_at=reply) is True


async def test_send_preview_anchors_its_pools_at_review_sent_at(session, monkeypatch):
    """apply_feedback anchors the revise pools at review_sent_at so the editor
    sees a superset of what the preview showed (2026-08-11). The preview's own
    pools are therefore cut at that same instant — not a later now() — or the
    superset guarantee holds only by the microseconds between two clock reads."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    frozen = datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)
    monkeypatch.setattr(review, "_utcnow", lambda: frozen)
    seen: dict[str, object] = {}

    async def fake_candidates(s, *, as_of=None):
        seen["candidates"] = as_of
        return []

    async def fake_quick(s, *, as_of=None):
        seen["quick"] = as_of
        return []

    monkeypatch.setattr(review, "_candidate_items", fake_candidates)
    monkeypatch.setattr(review, "_quick_take_candidate_items", fake_quick)
    issue, _ = await _assembled_issue(session, 2)
    await review.send_preview(session, issue, client=_FakeMailgun())
    assert seen == {"candidates": frozen, "quick": frozen}
    assert review._as_aware(issue.review_sent_at) == frozen


async def test_apply_feedback_skips_unknown_item_id_loudly(session, caplog):
    """An id that is neither on the issue nor in today's pools (a past
    edition's item, an invented id) is skipped — and the skip is logged, so a
    provider that bypasses the parser's own guard can't lose a story silently."""
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body="add the other one")
    session.add(c)
    await session.flush()

    class _UnknownIdProvider(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            kept = [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                    for it in data.current_items]
            kept.append(RevisedItem(item_id="not-an-id", blurb="ghost"))
            return ReviseResult(subject=data.subject, items=kept)

    with caplog.at_level(logging.WARNING, logger="ai_news.pipeline.review"):
        await review.apply_feedback(session, issue, _UnknownIdProvider(), [c])
    assert issue.item_count == 2
    assert any("neither on the issue nor in today's pools" in r.getMessage()
               for r in caplog.records)


# --- Revise-side subject grounding on a lead-slot drop -----------------------


async def test_apply_feedback_regenerates_subject_on_parser_lead_drop(session):
    """The revise twin of the 2026-08-28 assembly mismatch: the parser dropped a
    story from one of the editor's first two slots (ReviseResult.lead_dropped)
    and the editor's rewritten subject names it — regenerate from what was
    placed and note it, instead of shipping a subject over a missing story."""
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body="lead with the ghost story")
    session.add(c)
    await session.flush()

    class _LeadDropProvider(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            kept = [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                    for it in data.current_items]
            return ReviseResult(subject="Digest: Ghost story, Item 0", items=kept,
                                lead_dropped=True)

    await review.apply_feedback(session, issue, _LeadDropProvider(), [c])
    assert issue.subject == "Digest: Item 0, Item 1"
    assert any("subject regenerated" in n["message"] for n in issue.ops_notes or [])


async def test_apply_feedback_regenerates_subject_on_apply_side_lead_skip(session):
    """Same backstop when the apply loop itself skips a lead-slot entry (an id
    this issue/pool doesn't hold): the subject must not name that story."""
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body="lead with the other one")
    session.add(c)
    await session.flush()

    class _GhostLeadProvider(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            kept = [RevisedItem(item_id="not-an-id", blurb="ghost")]
            kept += [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                     for it in data.current_items]
            return ReviseResult(subject="Digest: Ghost story, Item 0", items=kept)

    await review.apply_feedback(session, issue, _GhostLeadProvider(), [c])
    assert issue.subject == "Digest: Item 0, Item 1"
    assert issue.item_count == 2
    assert any("subject regenerated" in n["message"] for n in issue.ops_notes or [])


async def test_apply_feedback_tail_skip_keeps_the_editors_subject(session):
    """A drop BELOW the lead pair leaves the editor's subject alone — the line
    names exactly the top two, and those shipped as listed."""
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body="tweak the wording")
    session.add(c)
    await session.flush()

    class _TailGhostProvider(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            kept = [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                    for it in data.current_items]
            kept.append(RevisedItem(item_id="not-an-id", blurb="ghost"))
            return ReviseResult(subject="Digest: Item 0 reworded, Item 1", items=kept)

    await review.apply_feedback(session, issue, _TailGhostProvider(), [c])
    assert issue.subject == "Digest: Item 0 reworded, Item 1"
    assert not any("subject regenerated" in n["message"] for n in issue.ops_notes or [])


# --- A QUICK TAKE CANDIDATES entry can be promoted to a story by replying ----


async def test_candidate_pools_follow_the_routing_hint_rule(session, monkeypatch):
    """Revise mirrors assembly's 2026-08-05 rule: a flagged item that clears the
    news threshold is a news candidate TOO (REJECTED STORIES, tagged so the
    double listing reads as intended) as well as a quick-take candidate; a
    sub-threshold flagged item stays section-only."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2)
    both = await _qt_item(session, url="http://qt/both", title="Substantive flagged post")
    both.relevance_score = config.RELEVANCE_THRESHOLD + 10
    await _qt_item(session, url="http://qt/card", title="Fun shortform post")  # score 25
    await session.flush()

    assert [it.url for it in await review._candidate_items(session)] == ["http://qt/both"]
    quick = {it.url for it in await review._quick_take_candidate_items(session)}
    assert quick == {"http://qt/both", "http://qt/card"}

    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    rejected, _, cards = fake.sent[0]["text"].partition("QUICK TAKE CANDIDATES")
    assert "http://qt/both" in rejected and "also a Quick Take candidate" in rejected
    assert "http://qt/card" not in rejected
    assert "http://qt/both" in cards and "http://qt/card" in cards


async def test_apply_feedback_promotes_quick_take_candidate_to_story(session):
    """A reply that runs a QUICK TAKE CANDIDATES entry as a story: the id
    resolves (the flag is a routing hint, not a wall), the row attaches like
    any candidate, and — with the editor leaving the cards untouched — the card
    quoting the same post is pruned (news wins a double appearance), with a
    `revise` anomaly note so the reviewer sees the card went."""
    issue, _ = await _assembled_issue(session, 2)
    post = await _qt_item(session, url="http://qt/promote", title="Flagged but newsworthy")
    post.relevance_score = config.RELEVANCE_THRESHOLD + 10
    other = await _qt_item(session, url="http://qt/other", title="Another take")
    issue.quick_takes = [
        {"title": post.title, "url": post.url, "quote": post.summary, "blurb": None,
         "source_name": "Forum", "author": None, "affiliation": None},
        {"title": other.title, "url": other.url, "quote": other.summary, "blurb": None,
         "source_name": "Forum", "author": None, "affiliation": None},
    ]
    c = ReviewComment(issue_id=issue.id, body="run the flagged post as a full story")
    session.add(c)
    await session.flush()
    post_id = str(post.id)

    class _PromoteProvider(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            # Assembly CARDED it, so it is NOT a "rejected" news candidate —
            # it is in the email as a card; the editor sees it in the quick
            # pool (marked CHOSEN in the preview) and may promote it from there.
            assert post_id not in {cd["item_id"] for cd in data.candidates}
            assert post_id in {q["item_id"] for q in data.quick_take_candidates}
            kept = [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                    for it in data.current_items]
            kept.append(RevisedItem(item_id=post_id, blurb="Now a story."))
            return ReviseResult(subject=data.subject, items=kept)  # cards: no opinion

    await review.apply_feedback(session, issue, _PromoteProvider(), [c])
    assert post.issue_id == issue.id and post.status == ItemStatus.INCLUDED
    assert post.position == 2 and post.blurb == "Now a story."
    assert post.quick_take is True  # the routing hint is left as-is
    assert issue.item_count == 3
    assert [qt["url"] for qt in issue.quick_takes] == ["http://qt/other"]
    assert any("quick-take card(s) dropped" in n.get("message", "")
               for n in (issue.ops_notes or []))


async def test_apply_feedback_promoted_sub_threshold_take_is_never_also_a_card(session):
    """A sub-threshold flagged item is section-only until the reviewer asks —
    then it resolves as a story on that explicit ask, and an editor rebuilding
    the cards with the same id listed is vetoed (news wins), so the post ships
    exactly once; the other card survives the rebuild."""
    issue, _ = await _assembled_issue(session, 2)
    post = await _qt_item(session, url="http://qt/sub", title="Sub-threshold take")  # 25
    other = await _qt_item(session, url="http://qt/other2", title="Another take")
    c = ReviewComment(issue_id=issue.id,
                      body="make the sub-threshold take a story; keep the other card")
    session.add(c)
    await session.flush()
    assert "http://qt/sub" not in {it.url for it in await review._candidate_items(session)}
    post_id, other_id = str(post.id), str(other.id)

    class _BothProvider(StubProvider):
        async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
            kept = [RevisedItem(item_id=it["item_id"], blurb=it["blurb"])
                    for it in data.current_items]
            kept.append(RevisedItem(item_id=post_id, blurb="Promoted."))
            return ReviseResult(
                subject=data.subject, items=kept,
                quick_takes={"items": [{"item_id": post_id, "blurb": ""},
                                       {"item_id": other_id, "blurb": "kept"}]},
            )

    await review.apply_feedback(session, issue, _BothProvider(), [c])
    assert post.issue_id == issue.id and post.status == ItemStatus.INCLUDED
    assert [qt["url"] for qt in issue.quick_takes] == ["http://qt/other2"]


# --- reply ARTICLE links: the non-X half of the pre-resolution -----------------
#
# The 2026-09-03 incident these cover: the reply asked for an essay by URL and
# for an X post. The X post shipped (pre-fetched, so the editor held a real
# item_id); the essay was dropped by the revise parser as an "unknown item id"
# — the editor, holding no id, minted one instead of using the id-less
# add-by-url shape — and the note still said it had been added.


class _AddByPooledIdProvider(StubProvider):
    """Places every candidate the revise call was given, by its real item_id."""

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        return ReviseResult(
            subject=data.subject,
            items=[RevisedItem(item_id=c["item_id"], blurb="Added on request.")
                   for c in data.candidates],
        )


async def test_apply_feedback_materializes_reply_article_links(session, monkeypatch):
    """An ordinary article link in the reply becomes a real news candidate with
    a real item_id, carrying the page's own title/description."""
    url = "https://www.hyperdimensional.co/p/on-the-loose"

    async def fake_meta(u):
        assert u == url
        return "On the Loose", "An essay about AI policy diffusion."

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"add this as an Other Story: {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])

    item = (await session.execute(select(Item).where(Item.url == url))).scalars().one()
    assert item.title == "On the Loose"
    assert item.summary == "An essay about AI policy diffusion."
    assert item.status == ItemStatus.SCORED
    assert item.relevance_score >= review._REPLY_LINK_SCORE
    # A linked ARTICLE defaults to a story, not a quote card (the X twin is the
    # one that flags quick_take) — so it must ride the NEWS pool.
    assert item.quick_take is not True
    # ...but the page's own description IS quotable provenance (the HN
    # link-post rule), so "quote it as a quick take" can also be honoured
    # rather than placed and then dropped as an unquotable card.
    assert itemops.is_verbatim_quotable(item, None)
    assert item.source_label == "hyperdimensional.co"
    pool_ids = [c["item_id"] for c in provider.seen.candidates]
    assert str(item.id) in pool_ids
    # ...and the prompt names it as an article, so the editor adds it by THAT
    # id rather than inventing one.
    assert {"url": url, "item_id": str(item.id), "kind": "article"} \
        in provider.seen.reply_links


async def test_reply_article_link_is_placeable_by_its_real_id(session, monkeypatch):
    """The whole point: the editor can now place the reviewer's link by id, so
    the request survives the parser instead of dying as an unknown item id."""
    url = "https://example.org/some-essay"

    async def fake_meta(u):
        return "Some Essay", "Body."

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    issue, _ = await _assembled_issue(session, 1)
    c = ReviewComment(issue_id=issue.id, body=f"please run {url}")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, _AddByPooledIdProvider(), [c])

    item = (await session.execute(select(Item).where(Item.url == url))).scalars().one()
    assert item.status == ItemStatus.INCLUDED
    assert item.issue_id == issue.id


async def test_reply_article_link_survives_an_unreadable_page(session, monkeypatch):
    """A paywalled/Cloudflare-fronted page still yields a row — a candidate
    with a real id beats no candidate; the editor web_fetches or web_searches
    for the details."""
    url = "https://paywalled.example/story"

    async def fake_meta(u):
        return "", ""

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"add {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])

    item = (await session.execute(select(Item).where(Item.url == url))).scalars().one()
    assert item.title == url  # falls back to the URL, never invented
    assert str(item.id) in [c["item_id"] for c in provider.seen.candidates]


async def test_reply_article_link_urls_are_tracker_stripped(session, monkeypatch):
    """A link pasted from X carries ?utm_…/taid= (2026-09-06, Reuters): the
    row is keyed and shipped on the clean URL, and a clean copy we already
    hold is recognised as the same story (announced, never re-created)."""
    seen: list[str] = []

    async def fake_meta(u):
        seen.append(u)
        return "Headline", ""

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    session.add(Item(url="https://held.example/a", title="Held", status=ItemStatus.DROPPED,
                     relevance_score=10, categories={}))
    issue, _ = await _assembled_issue(session, 1)
    c = ReviewComment(issue_id=issue.id, body=(
        "add https://new.example/p?taid=1&utm_source=twitter and "
        "https://held.example/a?utm_campaign=x"))
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])

    assert seen == ["https://new.example/p"]
    urls = {lk["url"] for lk in provider.seen.reply_links}
    assert urls == {"https://new.example/p", "https://held.example/a"}
    held = (await session.execute(
        select(Item).where(Item.url.like("https://held.example/%")))).scalars().all()
    assert len(held) == 1 and held[0].title == "Held"


async def test_revise_editor_headlines_url_titled_and_reviewer_asked_retitles(session, monkeypatch):
    """2026-09-06: the paywalled Reuters link shipped with its URL as the
    headline while the editor's supplied "title" was discarded. A title on an
    existing id lands on a URL-titled row — and, since the 2026-09-11 retro,
    on a kept item too: 09-08 ("rewrite the summary and the title") and 09-10
    ("drop 'Sep 9, 2026 Alignment' from the heading") were both applied by
    the editor and silently dropped by the old URL-titled-only gate. The
    prompt supplies "title" on a kept item only when the reviewer asked — and
    the gate is no longer structural, so the retitle files a revise anomaly
    (the ack shows it above the reply echo); the URL-titled headline does
    not (the row had no headline to overwrite)."""
    from ai_news.anomalies import drain_anomalies

    drain_anomalies()  # process-global ledger — start clean
    url = "https://paywalled.example/story"

    async def fake_meta(u):
        return "", ""

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    issue, items = await _assembled_issue(session, 1)
    c = ReviewComment(issue_id=issue.id, body=f"add {url}")
    session.add(c)
    await session.flush()

    class _TitlingProvider(StubProvider):
        async def revise(self, data, *, toolkit=None):
            # The prompt marked the reply link headline-unknown…
            unknown = [c for c in data.candidates if c.get("url_titled")]
            assert [c["url"] for c in unknown] == [url]
            assert not data.current_items[0].get("url_titled")
            return ReviseResult(subject=data.subject, items=[
                RevisedItem(item_id=data.current_items[0]["item_id"], blurb="kept",
                            title="  Reviewer-asked new headline  "),
                RevisedItem(item_id=unknown[0]["item_id"], blurb="added",
                            title="US, China gear up for AI safety dialogue"),
            ])

    await review.apply_feedback(session, issue, _TitlingProvider(), [c])

    added = (await session.execute(select(Item).where(Item.url == url))).scalars().one()
    assert added.title == "US, China gear up for AI safety dialogue"
    assert added.issue_id == issue.id
    await session.refresh(items[0])
    assert items[0].title == "Reviewer-asked new headline"
    # The lead pair changed under an unchanged subject → regenerated from the
    # placed titles, which must already carry the headline, not the URL.
    await session.refresh(issue)
    assert "US, China gear up" in issue.subject
    assert "paywalled.example" not in issue.subject
    retitles = [n for n in (issue.ops_notes or [])
                if n.get("stage") == "revise" and "re-headlined" in n.get("message", "")]
    assert len(retitles) == 1  # the kept item's retitle, not the URL-titled row
    assert "Reviewer-asked" not in retitles[0]["message"]  # our composed text only
    assert drain_anomalies() == []


async def test_revise_kept_item_without_a_title_keeps_its_headline(session):
    """The retitle path is opt-in per item: a kept item echoed with no "title"
    (or a blank one) keeps the publication's own headline."""
    issue, items = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body="tighten the blurbs")
    session.add(c)
    await session.flush()

    class _NoTitleProvider(StubProvider):
        async def revise(self, data, *, toolkit=None):
            return ReviseResult(subject=data.subject, items=[
                RevisedItem(item_id=data.current_items[0]["item_id"], blurb="kept"),
                RevisedItem(item_id=data.current_items[1]["item_id"], blurb="kept",
                            title="   "),
            ])

    await review.apply_feedback(session, issue, _NoTitleProvider(), [c])
    for it in items:
        await session.refresh(it)
    assert [it.title for it in items] == ["Item 0", "Item 1"]
    assert not any("re-headlined" in n.get("message", "")
                   for n in (issue.ops_notes or []))


async def test_revise_echo_of_a_fence_truncated_headline_is_not_a_retitle(session):
    """#629 review: the revise prompt shows a stored headline through a hard
    500-char cut with no marker, so an editor echoing a longer headline back
    sends the truncated form — which the changed-title gate would otherwise
    apply, shortening a headline nobody asked to change."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.prompts import REVISE_TITLE_FENCE_LIMIT

    drain_anomalies()
    issue, items = await _assembled_issue(session, 1)
    long_title = "Word " * 130  # 650 chars, trailing space
    items[0].title = long_title.strip()
    c = ReviewComment(issue_id=issue.id, body="tighten the blurb")
    session.add(c)
    await session.flush()
    shown = items[0].title[:REVISE_TITLE_FENCE_LIMIT]
    assert len(shown) < len(items[0].title)

    class _EchoProvider(StubProvider):
        async def revise(self, data, *, toolkit=None):
            return ReviseResult(subject=data.subject, items=[
                RevisedItem(item_id=data.current_items[0]["item_id"], blurb="kept",
                            title=shown),
            ])

    await review.apply_feedback(session, issue, _EchoProvider(), [c])
    await session.refresh(items[0])
    assert items[0].title == long_title.strip()
    assert not any("re-headlined" in n.get("message", "")
                   for n in (issue.ops_notes or []))
    assert drain_anomalies() == []


async def test_resolve_reply_targets_strips_trackers_after_the_shortener(monkeypatch):
    """The motivating arrival shape: a t.co wrapper unwrapping to the tagged
    Reuters URL. The target both materialisers compare against stored rows
    must be the clean one."""
    tagged = "https://www.reuters.com/legal/story-2026-09-04/?taid=6a9b&utm_source=twitter"

    async def fake_resolve(urls):
        return {"https://t.co/abc123": tagged}

    monkeypatch.setattr(review.sources_base, "resolve_short_urls", fake_resolve)
    out = await review._resolve_reply_targets("add https://t.co/abc123 please")
    assert out == ["https://www.reuters.com/legal/story-2026-09-04/"]


async def test_reply_article_link_in_an_issue_is_left_alone(session, monkeypatch):
    """Never-steal: a URL already published in another issue is not re-pooled
    (which is also what stops a quoted preview from re-pooling today's stories)."""
    async def fake_meta(u):
        raise AssertionError("must not fetch a page we already have a row for")

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    old_issue = Issue(run_date=date(2026, 5, 1), status=IssueStatus.SENT,
                      subject="Old", item_count=1)
    session.add(old_issue)
    await session.flush()
    url = "https://example.org/already-ran"
    session.add(Item(url=url, title="Already ran", status=ItemStatus.INCLUDED,
                     issue_id=old_issue.id, position=0, categories={}))
    await session.flush()

    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"add {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])
    assert not provider.seen.reply_links


async def test_reply_article_link_to_a_held_unscored_row_scores_it(session, monkeypatch):
    """ITEM-6: a reply naming an article we hold but never scored (still NEW)
    gets it scored in the reply's one scoring call, so if the editor places
    it, it ships with a score and categories. Its status is left alone."""
    async def fake_meta(u):
        raise AssertionError("must not fetch a page we already have a row for")

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    url = "https://example.org/held-unscored"
    held = Item(url=url, title="Held, never scored", status=ItemStatus.NEW,
                categories={})
    session.add(held)
    await session.flush()

    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"add {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])
    await session.refresh(held)
    assert held.relevance_score is not None
    assert held.status == ItemStatus.NEW
    assert [l["item_id"] for l in provider.seen.reply_links] == [str(held.id)]


async def test_reply_article_links_skip_our_own_domain(session, monkeypatch):
    """Unsubscribe/archive links quoted back from the digest are not stories."""
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.integuide.com")

    async def fake_meta(u):
        raise AssertionError("must not fetch our own pages")

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(
        issue_id=issue.id,
        body="looks good\n\nhttps://news.integuide.com/unsubscribe?t=abc",
    )
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])
    assert not provider.seen.reply_links


# --- the note email cannot contradict what shipped ----------------------------


class _ClaimsADroppedStoryProvider(StubProvider):
    """The 2026-09-03 shape verbatim: the editor lists a story under an id that
    is in no pool (so the parser drops it) while its note claims it shipped."""

    async def revise(self, data: ReviseInput, *, toolkit=None) -> ReviseResult:
        res = await super().revise(data, toolkit=toolkit)
        res.items.append(RevisedItem(item_id="7102cba5-dead-beef-dead-beefdeadbeef",
                                     blurb="The essay."))
        res.note = "Dean Ball's 'On the Loose' added as a story."
        return res


async def test_finalize_note_reports_what_the_pipeline_actually_did(session, monkeypatch):
    """The editor's note is its own account, written before Python validates
    anything. The ack must carry the ledger's account beside it, or a dropped
    story reads as delivered (2026-09-03)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    c = ReviewComment(issue_id=issue.id, body="add the Dean Ball essay")
    session.add(c)
    await session.flush()

    fake = _FakeMailgun()
    sent = await review.finalize_issue(
        session, issue, provider=_ClaimsADroppedStoryProvider(), client=fake, force=True
    )
    assert sent > 0
    note = [m for m in fake.sent if "Editor's note" in m["subject"]][0]
    # The model's claim is still forwarded verbatim...
    assert "added as a story" in note["text"]
    # ...but the contradiction is right there above it, unmissable.
    assert "What the pipeline recorded" in note["text"]
    assert "editor-listed story dropped" in note["text"]
    assert "is NOT in today's edition" in note["text"]


async def test_finalize_note_stays_clean_on_a_healthy_pass(session, monkeypatch):
    """No anomalies → no warning block (a permanent banner would be ignored)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    c = ReviewComment(issue_id=issue.id, body="looks good")
    session.add(c)
    await session.flush()

    fake = _FakeMailgun()
    await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, force=True
    )
    note = [m for m in fake.sent if "Editor's note" in m["subject"]][0]
    assert "What the pipeline recorded" not in note["text"]


async def test_revise_warnings_only_count_this_pass(session, monkeypatch):
    """A retried finalize must not re-report the previous attempt's anomalies:
    the ledger is diffed by (stage, message) count, not read wholesale."""
    before = review._notes_fingerprint(
        [{"stage": "revise", "message": "dropped", "count": 2}]
    )
    after = [
        # Deliberately ledger-order: x-api first. A lost story must still lead
        # the list, or it gets buried under routine noise.
        {"stage": "x-api", "message": "fetch failed", "count": 1},
        {"stage": "revise", "message": "dropped", "count": 3},
    ]
    assert review._new_ops_notes(before, after) == [
        "revise: dropped", "x-api: fetch failed",
    ]
    # Nothing new since the snapshot → nothing to report.
    assert review._new_ops_notes(review._notes_fingerprint(after), after) == []


# --- the retro reply channel --------------------------------------------------


async def test_revise_note_subject_carries_the_retro_marker(session, monkeypatch):
    """The ack is repliable: its subject carries ai-retro#<token>, a different
    prefix from the preview's ai-news# so the two channels can't be confused."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    issue.review_token = "tok-abc123"
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    c = ReviewComment(issue_id=issue.id, body="looks good")
    session.add(c)
    await session.flush()

    fake = _FakeMailgun()
    await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, force=True
    )
    note = [m for m in fake.sent if "Editor's note" in m["subject"]][0]
    assert "[ai-retro#tok-abc123]" in note["subject"]
    assert "ai-news#" not in note["subject"]
    assert "weekly editorial retro" in note["text"]


async def test_retro_reply_is_stored_but_never_applied(session, monkeypatch):
    """A reply to the ack lands on the (already sent) issue as a retro comment:
    kept for the weekly retro, stamped processed, and no 'arrived too late'
    notice — that channel is post-send by design."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.SENT)
    issue.review_token = "tok-retro"
    await session.flush()

    fake = _FakeMailgun()
    comment = await review.record_reply(
        session, token="tok-retro", sender="rev@x.com",
        body="The check-ins keep burying the interesting update.",
        kind=ReviewCommentKind.RETRO,
    )
    assert comment is not None
    assert comment.kind == str(ReviewCommentKind.RETRO)
    assert comment.processed is True     # never pending edits
    # No late-reply notice, even if the post-commit check ran on it.
    assert not await review.notify_if_reply_unapplied(session, comment.id, client=fake)
    assert fake.sent == []


async def test_retro_comment_is_invisible_to_finalize(session, monkeypatch):
    """Belt: even on an IN_REVIEW issue a retro comment is not pending work."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    session.add(ReviewComment(issue_id=issue.id, body="a retro thought",
                              kind=str(ReviewCommentKind.RETRO), processed=False))
    await session.flush()

    fake = _FakeMailgun()
    sent = await review.finalize_issue(
        session, issue, provider=StubProvider(), client=fake, force=True
    )
    assert sent > 0
    # Sent as assembled — no revise pass ran, so no editor's-note ack.
    assert not [m for m in fake.sent if "Editor's note" in m["subject"]]


async def test_late_review_reply_still_notifies(session, monkeypatch):
    """The retro channel must not swallow the ordinary late-reply notice: a
    REVIEW-kind reply to a sent issue still tells the reviewer it wasn't used."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.SENT)
    issue.review_token = "tok-late"
    await session.flush()

    fake = _FakeMailgun()
    comment = await review.record_reply(
        session, token="tok-late", sender="rev@x.com", body="one more edit",
    )
    assert comment.kind == str(ReviewCommentKind.REVIEW)
    assert comment.processed is False
    assert await review.notify_if_reply_unapplied(session, comment.id, client=fake)
    assert [m for m in fake.sent if "NOT applied" in m["subject"]]


# --- the review-pass findings: a quoted digest must not hijack the channel ----


async def test_reply_article_link_to_a_dropped_story_is_addressable_untouched(
    session, monkeypatch
):
    """A URL we already have is ANNOUNCED with its real id but never mutated.

    Both halves are load-bearing, and each was a bug in turn. Mutating it lets a
    quoted digest resurrect yesterday's rejects into today's pool. But *skipping*
    it re-opens the original 2026-09-03 hole for the likeliest case of all: the
    scorer binned the story (score < RELEVANCE_THRESHOLD → DROPPED), so it is in
    NO revise pool, so the editor has no id for exactly the URL the maintainer
    took the trouble to type. "Our scorer binned it" is a main reason to link
    something in a reply at all."""
    async def fake_meta(u):
        raise AssertionError("must not fetch a page we already have a row for")

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    url = "https://example.org/binned-yesterday"
    stale = Item(url=url, title="Binned", status=ItemStatus.DROPPED,
                 relevance_score=12, categories={},
                 fetched_at=datetime.now(timezone.utc) - timedelta(days=30))
    session.add(stale)
    await session.flush()
    stale_at = stale.fetched_at

    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"please run {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])

    # Untouched...
    assert stale.status == ItemStatus.DROPPED
    assert stale.relevance_score == 12
    assert stale.fetched_at == stale_at
    # ...but the editor has its id, which is the whole point.
    assert {"url": url, "item_id": str(stale.id), "kind": "article"} \
        in provider.seen.reply_links


async def test_reply_article_link_in_an_issue_is_never_announced(session, monkeypatch):
    """The never-steal rule still wins over addressability: a URL already
    published in another issue is neither mutated nor offered to the editor."""
    async def fake_meta(u):
        raise AssertionError("must not fetch")

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    old_issue = Issue(run_date=date(2026, 5, 2), status=IssueStatus.SENT,
                      subject="Old", item_count=1)
    session.add(old_issue)
    await session.flush()
    url = "https://example.org/ran-before"
    session.add(Item(url=url, title="Ran", status=ItemStatus.INCLUDED,
                     issue_id=old_issue.id, position=0, categories={}))
    await session.flush()

    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"add {url}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])
    assert not provider.seen.reply_links


async def test_reply_article_link_cap_is_not_eaten_by_a_quoted_digest(
    session, monkeypatch
):
    """The cap applies AFTER the already-known filter. A quoted digest carries
    ~10 of our own URLs; if they filled TIPS_MAX_LINKS the one link the reviewer
    actually typed would be starved — this bug's own failure mode, re-entering
    by the back door."""
    monkeypatch.setattr(config, "TIPS_MAX_LINKS", 3)
    wanted = "https://example.org/the-essay-they-asked-for"

    async def fake_meta(u):
        assert u == wanted, f"only the unknown URL should be fetched, got {u}"
        return "The Essay", "Body."

    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    # Five URLs we already have, quoted back ahead of the real request.
    for i in range(5):
        session.add(Item(url=f"https://example.org/quoted-{i}", title=f"Q{i}",
                         status=ItemStatus.SCORED, relevance_score=60,
                         categories={}, fetched_at=datetime.now(timezone.utc)))
    await session.flush()

    issue, _ = await _assembled_issue(session, 2)
    quoted = "\n".join(f"> https://example.org/quoted-{i}" for i in range(5))
    c = ReviewComment(issue_id=issue.id, body=f"{quoted}\n\nalso please add {wanted}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])

    item = (await session.execute(
        select(Item).where(Item.url == wanted)
    )).scalars().one()
    # The wanted link was created and announced — the cap could not starve it.
    announced = {rl["item_id"] for rl in provider.seen.reply_links}
    assert str(item.id) in announced
    # ...and none of the quoted rows were mutated into today's pool.
    quoted_rows = (await session.execute(
        select(Item).where(Item.url.like("https://example.org/quoted-%"))
    )).scalars().all()
    assert all(it.relevance_score == 60 for it in quoted_rows)


async def test_note_warns_of_a_drop_only_when_a_story_was_dropped(session, monkeypatch):
    """The 'a story is missing' line is gated on a revise-stage drop. Saying it
    over a lone model failover is the same false claim, pointed the other way."""
    from ai_news.anomalies import drain_anomalies, note_anomaly

    drain_anomalies()
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc)
    issue.review_token = "tok-warn"  # the retro promise is gated on it
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    # (a bare "looks good" would skip the editor pass this test needs)
    c = ReviewComment(issue_id=issue.id, body="keep it as it is, thanks")
    session.add(c)
    await session.flush()

    class _FailoverOnly(StubProvider):
        async def revise(self, data, *, toolkit=None):
            note_anomaly("editorial-model", "primary refused; failed over")
            return await super().revise(data, toolkit=toolkit)

    fake = _FakeMailgun()
    await review.finalize_issue(
        session, issue, provider=_FailoverOnly(), client=fake, force=True
    )
    note = [m for m in fake.sent if "Editor's note" in m["subject"]][0]
    assert "What the pipeline recorded" in note["text"]   # still reported...
    assert "failed over" in note["text"]
    assert "NOT in today's edition" not in note["text"]   # ...but no false alarm
    assert "goes to the weekly retro" in note["text"]


async def test_reply_links_cost_one_scoring_call_and_one_shortener_pass(
    session, monkeypatch
):
    """A reply carrying an X link AND an article link — the 2026-09-03 shape —
    must not pay two Message-Batches round-trips, nor walk every shortener chain
    twice. Both are serial, both are on the morning critical path, and
    BATCH_MAX_WAIT_S is 2700s in prod."""
    from ai_news.sources.x import StatusContext

    x_url = "https://x.com/someone/status/9001"
    art_url = "https://example.org/an-essay"

    resolves: list[list[str]] = []

    async def fake_resolve(urls):
        resolves.append(list(urls))
        return {}

    async def fake_fetch(urls, *, max_tweets=10, include_threads=True):
        return {x_url: StatusContext(
            handle="someone", name="Some One", created_at=None,
            text="A quotable post.", thread_texts=[], metrics={},
        )}

    async def fake_meta(u):
        return "An Essay", "Body."

    monkeypatch.setattr(review.sources_base, "resolve_short_urls", fake_resolve)
    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)

    class _CountingScorer(_CaptureProvider):
        def __init__(self):
            super().__init__()
            self.score_calls = 0

        async def score_items(self, items, *, use_batch=None):
            self.score_calls += 1
            return await super().score_items(items, use_batch=use_batch)

    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id,
                      body=f"quote {x_url} and run {art_url}")
    session.add(c)
    await session.flush()

    provider = _CountingScorer()
    await review.apply_feedback(session, issue, provider, [c])

    assert len(resolves) == 1, f"shorteners resolved {len(resolves)}x"
    assert provider.score_calls == 1, f"{provider.score_calls} batch round-trips"
    # ...and both links still reached the editor, each under its own kind.
    kinds = {rl["kind"] for rl in provider.seen.reply_links}
    assert kinds == {"x", "article"}


async def test_reply_x_posts_linked_piece_becomes_an_addressable_candidate(
    session, monkeypatch
):
    """Retro 2026-09-25: a shared post's linked paper, blog or long write-up
    is a story candidate in its own right. The piece a
    reply's X post links OUT to (t.co expanded by the lookup) rides the
    article path with a real id, announced with the post it came from — after
    the reply's own links, and never twice when the reviewer also typed it."""
    from ai_news.sources.x import StatusContext

    post = "https://x.com/researcher/status/777"
    paper = "https://arxiv.org/abs/2609.77777"
    typed = "https://example.org/typed-essay"

    async def fake_fetch(urls, *, max_tweets=10, include_threads=True):
        return {post: StatusContext(
            handle="researcher", name=None, created_at=None,
            text="Our new paper: https://t.co/abc", thread_texts=[], metrics={},
            links=[paper, typed],
        )}

    fetched: list[str] = []

    async def fake_meta(u):
        fetched.append(u)
        return f"Title of {u}", ""

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"quote this: {post} and add {typed}")
    session.add(c)
    await session.flush()

    provider = _CaptureProvider()
    await review.apply_feedback(session, issue, provider, [c])

    paper_item = (await session.execute(
        select(Item).where(Item.url == paper)
    )).scalars().one()
    assert paper_item.quick_take is not True  # a story candidate, not a card
    typed_item = (await session.execute(
        select(Item).where(Item.url == typed)
    )).scalars().one()
    links = {rl["url"]: rl for rl in provider.seen.reply_links}
    assert links[paper] == {"url": paper, "item_id": str(paper_item.id),
                            "kind": "article", "via": post}
    # The reviewer typed this one too: it is theirs, not the post's.
    assert links[typed] == {"url": typed, "item_id": str(typed_item.id),
                            "kind": "article"}
    assert fetched.index(typed) < fetched.index(paper)


async def test_reply_x_posts_quoted_post_becomes_an_addressable_candidate(
    session, monkeypatch
):
    """Retro 2026-10-02: behind a linked post the editor met "X pages can't
    be fetched" (09-29, 10-02). The post a reply's X post QUOTES (the lookup's
    expansion) is materialised as its own X row — verbatim text, quotable —
    and announced with the post that quoted it and its words, so it is
    placeable even scored out of every pool. No reply floor (never typed):
    the scorer's verdict stands. A post the reviewer linked itself is never
    also listed as quoted."""
    from ai_news.llm.provider import ScoreResult
    from ai_news.sources.x import StatusContext

    def post(handle, tid, text, quoted=None):
        return StatusContext(
            handle=handle, name=None, created_at=None, text=text,
            thread_texts=[], metrics={},
            url=f"https://x.com/{handle}/status/{tid}", quoted=quoted,
        )

    q_good = post("somelab", 401, "Introducing Model Z, open weights.")
    q_meh = post("someone", 402, "lol")
    a = post("commentator", 501, "This is the big one.", quoted=q_good)
    b = post("other", 502, "ha", quoted=q_meh)
    c = post("third", 503, "Agreed with this", quoted=a)  # quotes a typed post

    async def fake_fetch(urls, *, max_tweets=10, include_threads=True):
        return {ctx.url: ctx for ctx in (a, b, c) if ctx.url in urls}

    class _Scorer(_CaptureProvider):
        async def score_items(self, items, *, use_batch=None):
            return [
                ScoreResult(it.item_id, 10 if it.url == q_meh.url else 45, "r", {})
                for it in items
            ]

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    issue, _ = await _assembled_issue(session, 2)
    cm = ReviewComment(issue_id=issue.id, body=f"quote {a.url} {b.url} {c.url}")
    session.add(cm)
    await session.flush()

    provider = _Scorer()
    await review.apply_feedback(session, issue, provider, [cm])

    async def row(url):
        return (await session.execute(select(Item).where(Item.url == url))).scalars().one()

    good, meh, typed = await row(q_good.url), await row(q_meh.url), await row(a.url)
    assert good.summary == "Introducing Model Z, open weights."
    assert good.author == "@somelab"
    assert (good.status, good.relevance_score, good.quick_take) == (
        ItemStatus.SCORED, 45, True
    )
    assert (meh.status, meh.relevance_score) == (ItemStatus.DROPPED, 10)
    assert typed.relevance_score >= review._REPLY_LINK_SCORE  # typed: floored
    links = {rl["url"]: rl for rl in provider.seen.reply_links}
    assert links[q_good.url] == {
        "url": q_good.url, "item_id": str(good.id), "kind": "x",
        "via": a.url, "text": "Introducing Model Z, open weights.",
    }
    assert links[q_meh.url]["via"] == b.url  # scored out, still announced
    assert "via" not in links[a.url]  # typed by the reviewer, not c's quote
    assert len(provider.seen.reply_links) == 5


async def test_reply_unfloored_rows_retry_when_their_scoring_call_fails(
    session, monkeypatch
):
    """#744 review: get_or_create_item creates rows SCORED, so a quoted post or
    a post's linked piece whose scoring call failed sat SCORED with no score —
    in no pool, never retried (the linked-piece comment claimed a retry it
    never had). Both now go NEW for the ordinary scoring pass, while staying
    announced by id for this morning's editor."""
    from ai_news.sources.x import StatusContext

    quoted = StatusContext(handle="lab", name=None, created_at=None,
                           text="Model Z is out.", thread_texts=[], metrics={},
                           url="https://x.com/lab/status/41")
    post = StatusContext(handle="c", name=None, created_at=None, text="Big.",
                         thread_texts=[], metrics={},
                         url="https://x.com/c/status/51", quoted=quoted,
                         links=["https://lab.example/model-z"])

    async def fake_fetch(urls, *, max_tweets=10, include_threads=True):
        return {post.url: post} if post.url in urls else {}

    async def fake_meta(u):
        return "Model Z", ""

    class _Failing(_CaptureProvider):
        async def score_items(self, items, *, use_batch=None):
            raise RuntimeError("scoring outage")

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    issue, _ = await _assembled_issue(session, 2)
    cm = ReviewComment(issue_id=issue.id, body=f"quote {post.url}")
    session.add(cm)
    await session.flush()

    provider = _Failing()
    await review.apply_feedback(session, issue, provider, [cm])

    async def row(url):
        return (await session.execute(select(Item).where(Item.url == url))).scalars().one()

    for url in (quoted.url, "https://lab.example/model-z"):
        it = await row(url)
        assert (it.status, it.relevance_score) == (ItemStatus.NEW, None), url
    links = {rl["url"] for rl in provider.seen.reply_links}
    assert {quoted.url, "https://lab.example/model-z"} <= links  # still placeable


async def test_reply_x_posts_linked_pieces_keep_the_scorers_verdict(
    session, monkeypatch
):
    """#707 review: a post's linked piece was never typed by the maintainer,
    so it gets no reply floor — a shared post's sign-up page would otherwise
    sit in tomorrow's pool and the raw feed as above-threshold news. The
    scorer's verdict stands (the paper SCORED, the sign-up DROPPED), both
    stay announced by id, and the typed link keeps its floor. The paper lives
    only in the self-thread (X down-ranks links in the root), so the reply
    path must fetch the thread for its links — while the card quote stays the
    root post alone."""
    from ai_news.llm.provider import ScoreResult
    from ai_news.sources.x import StatusContext

    post = "https://x.com/researcher/status/888"
    paper = "https://arxiv.org/abs/2609.88888"
    signup = "https://events.example/signup"
    typed = "https://example.org/typed-essay"

    async def fake_fetch(urls, *, max_tweets=10, include_threads=True):
        # links come root + thread; only a thread fetch sees the paper
        links = [signup, paper] if include_threads else [signup]
        return {post: StatusContext(
            handle="researcher", name=None, created_at=None,
            text="Big result, thread below", thread_texts=["Paper: https://t.co/p"],
            metrics={}, links=links,
        )}

    async def fake_meta(u):
        return f"Title of {u}", ""

    class _Scorer(_CaptureProvider):
        async def score_items(self, items, *, use_batch=None):
            return [
                ScoreResult(it.item_id, 10 if it.url == signup else 70, "r", {})
                for it in items
            ]

    monkeypatch.setattr(review.x_source, "fetch_statuses", fake_fetch)
    monkeypatch.setattr(review, "fetch_page_metadata", fake_meta)
    issue, _ = await _assembled_issue(session, 2)
    c = ReviewComment(issue_id=issue.id, body=f"quote this: {post} and add {typed}")
    session.add(c)
    await session.flush()

    provider = _Scorer()
    await review.apply_feedback(session, issue, provider, [c])

    async def row(url):
        return (await session.execute(select(Item).where(Item.url == url))).scalars().one()

    post_item, paper_item, signup_item, typed_item = (
        await row(post), await row(paper), await row(signup), await row(typed)
    )
    assert post_item.summary == "Big result, thread below"  # root only
    assert (paper_item.status, paper_item.relevance_score) == (ItemStatus.SCORED, 70)
    assert (signup_item.status, signup_item.relevance_score) == (ItemStatus.DROPPED, 10)
    assert typed_item.status == ItemStatus.SCORED
    assert typed_item.relevance_score >= review._REPLY_LINK_SCORE
    links = {rl["url"]: rl for rl in provider.seen.reply_links}
    assert links[paper]["via"] == post and links[signup]["via"] == post
    assert links[signup]["item_id"] == str(signup_item.id)  # still placeable


async def test_apply_feedback_card_excerpt_cuts_keeps_and_restores(session):
    """Retro 2026-10-09: the revise editor "can only change a card's framing
    note, not the quoted text", so a reviewer's "just show the first
    paragraph" could not be done. An entry's excerpt cuts the card; a later
    re-list that says nothing about it keeps the cut; "" restores the post."""
    first = "First paragraph makes the point, and makes it in full."
    post = first + "\n\nSecond paragraph goes on at length.\n\nThird."
    issue, _ = await _assembled_issue(session, 2)
    long_take = await _qt_item(session, url="http://qt/long", title="Long post",
                               summary=post)
    issue.quick_takes = [
        {"title": long_take.title, "url": long_take.url, "quote": post,
         "blurb": "Who they are.", "source_name": "Forum", "author": None,
         "affiliation": None},
    ]
    c = ReviewComment(issue_id=issue.id, body="just show the first paragraph")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, _QuickPatchProvider(
        {"items": [{"item_id": str(long_take.id), "blurb": None, "excerpt": first}]}
    ), [c])
    assert issue.quick_takes[0]["quote"] == first + "…"
    assert issue.quick_takes[0]["blurb"] == "Who they are."

    await review.apply_feedback(session, issue, _QuickPatchProvider(
        {"items": [{"item_id": str(long_take.id), "blurb": "New note."}]}
    ), [c])
    assert issue.quick_takes[0]["quote"] == first + "…"

    await review.apply_feedback(session, issue, _QuickPatchProvider(
        {"items": [{"item_id": str(long_take.id), "blurb": None, "excerpt": ""}]}
    ), [c])
    assert issue.quick_takes[0]["quote"] == post


async def test_apply_feedback_card_excerpt_takes_a_closing_passage_and_keeps_it(session):
    """Retro 2026-10-23: "maybe we could use Neel Nanda's last paragraph" — a
    passage that is not the opening cuts the card ("…" before it), and a later
    re-list without an excerpt keeps that cut even though the quote no longer
    ends in "…"."""
    last = "Third paragraph carries the core idea, stated once and plainly."
    post = "Opening goes on at length.\n\nSecond paragraph too.\n\n" + last
    issue, _ = await _assembled_issue(session, 2)
    long_take = await _qt_item(session, url="http://qt/long-last", title="Long post",
                               summary=post)
    issue.quick_takes = [
        {"title": long_take.title, "url": long_take.url, "quote": post,
         "blurb": "Who they are.", "source_name": "Forum", "author": None,
         "affiliation": None},
    ]
    c = ReviewComment(issue_id=issue.id, body="just use the last paragraph")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, _QuickPatchProvider(
        {"items": [{"item_id": str(long_take.id), "blurb": None, "excerpt": last}]}
    ), [c])
    assert issue.quick_takes[0]["quote"] == "…" + last

    await review.apply_feedback(session, issue, _QuickPatchProvider(
        {"items": [{"item_id": str(long_take.id), "blurb": "New note."}]}
    ), [c])
    assert issue.quick_takes[0]["quote"] == "…" + last


async def test_send_preview_refused_by_the_live_edition_index_emails_nothing(session, monkeypatch):
    """ISSUE-9: send_preview checks the day, then writes IN_REVIEW and flushes
    BEFORE the email (no SAVEPOINT: see the cross-cutting rules). When the day
    already has a live edition the write is refused, the reviewer gets no preview carrying a token the DB doesn't
    hold, and the issue stays ASSEMBLED with no token or anchor."""
    from ai_news.digest import DuplicateEditionError

    monkeypatch.setattr(config, "REVIEW_EMAIL", "editor@example.com")
    issue, _ = await _assembled_issue(session, 2)
    issue.run_date = date(2026, 10, 1)  # on/after the index's floor
    live = Issue(run_date=issue.run_date, status=IssueStatus.SENT, subject="shipped",
                 item_count=1, sent_at=datetime.now(timezone.utc))
    session.add(live)
    await session.flush()

    fake = _FakeMailgun()
    with pytest.raises(DuplicateEditionError) as exc:
        await review.send_preview(session, issue, client=fake)
    assert "already live" in str(exc.value)
    assert fake.sent == []
    assert issue.status == IssueStatus.ASSEMBLED
    assert issue.review_token is None and issue.review_sent_at is None


async def test_send_preview_race_past_the_check_meets_the_index(session, monkeypatch):
    """A concurrent preview that passed the check meets the index at the
    flush, which runs before the email — so it still emails nothing."""
    from ai_news import digest
    from ai_news.digest import DuplicateEditionError

    async def _no_check(*a, **kw):
        return None

    monkeypatch.setattr(digest, "refuse_if_day_is_live", _no_check)
    monkeypatch.setattr(config, "REVIEW_EMAIL", "editor@example.com")
    issue, _ = await _assembled_issue(session, 2)
    issue.run_date = date(2026, 10, 1)
    session.add(Issue(run_date=issue.run_date, status=IssueStatus.IN_REVIEW,
                      subject="the other preview", item_count=1))
    await session.flush()
    fake = _FakeMailgun()
    with pytest.raises(DuplicateEditionError, match="already live"):
        await review.send_preview(session, issue, client=fake)
    assert fake.sent == []


async def _due_issue_with_same_day_husk(session):
    """A live review plus a test run's husk for the same day holding one
    above-threshold candidate (what a panel run in the review window leaves)."""
    issue, _ = await _due_issue_with_subscriber(session, 2)
    issue.run_date = date(2026, 10, 1)
    husk = Issue(run_date=issue.run_date, status=IssueStatus.ASSEMBLED,
                 subject="a test run", item_count=1)
    session.add(husk)
    await session.flush()
    held = Item(url="http://e/held", title="Held by the test run", blurb="b",
                relevance_score=95, status=ItemStatus.INCLUDED, issue_id=husk.id,
                position=0, categories={},
                fetched_at=datetime.now(timezone.utc) - timedelta(hours=3))
    session.add(held)
    await session.flush()
    return issue, husk, held


class _PoolSpy(StubProvider):
    def __init__(self):
        super().__init__()
        self.candidates: list[str] = []

    async def revise(self, data, *, toolkit=None):
        self.candidates = [c["url"] for c in data.candidates]
        return await super().revise(data, toolkit=toolkit)


async def test_revise_frees_a_same_day_test_runs_candidates_first(session):
    """ISSUE-3 (b): a panel or CLI test run in the review window parked the
    day's leftovers in its ASSEMBLED husk, out of the revise pool, until the
    next morning — so a reviewer asking for a story their preview's REJECTED
    STORIES listed got "not in the pool". The revise releases them first."""
    issue, husk, held = await _due_issue_with_same_day_husk(session)
    c = ReviewComment(issue_id=issue.id, body="Please add the held story.")
    session.add(c)
    await session.flush()
    husk_id = husk.id

    spy = _PoolSpy()
    await review.apply_feedback(session, issue, spy, [c])
    assert "http://e/held" in spy.candidates
    assert held.issue_id is None or held.issue_id == issue.id
    assert await session.get(Issue, husk_id) is None  # husk deleted, like the reclaim


async def test_revise_leaves_a_running_test_runs_issue_alone(session, monkeypatch):
    """A pipeline run still in progress is still writing to its issue: the
    revise leaves it (deleting it under the run is ISSUE-8 again) and says
    why in the ledger, so the ack can explain a missing story."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.pipeline import run

    async def _busy(session):
        return False

    monkeypatch.setattr(run, "try_lock_pipeline", _busy)
    issue, husk, held = await _due_issue_with_same_day_husk(session)
    c = ReviewComment(issue_id=issue.id, body="Looks good.")
    session.add(c)
    await session.flush()
    drain_anomalies()

    spy = _PoolSpy()
    await review.apply_feedback(session, issue, spy, [c])
    assert "http://e/held" not in spy.candidates
    assert held.issue_id == husk.id
    assert any("pipeline run was in progress" in (n.get("message") or "")
               for n in (issue.ops_notes or []))


async def test_a_reply_recorded_mid_revise_is_not_masked_by_the_hold(session, monkeypatch):
    """ISSUE-4: a follow-up reply that landed while a failing revise ran had
    its latch reset overwritten by the hold the failure then set, so every
    catch-up tick skipped the issue and the reply waited for the next 10:00
    primary. The hold is set only when no reply arrived mid-revise; the next
    tick retries with both replies."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)
    issue.review_token = "tok"
    session.add(ReviewComment(issue_id=issue.id, body="drop item 2"))
    await session.flush()

    class _FailsWhileTheReviewerReplies(_FailingReviseProvider):
        calls = 0

        async def revise(self, data, *, toolkit=None):
            type(self).calls += 1
            if type(self).calls == 1:  # the webhook lands mid-revise
                await review.record_reply(session, token="tok", sender="m@x.com",
                                          body="and keep item 1 as the lead")
            return await super().revise(data, toolkit=toolkit)

    prov = _FailsWhileTheReviewerReplies()
    f1 = _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=prov, client=f1, force=True) == -2
    assert len(f1.sent) == 1                   # alerted about the failure
    assert issue.revise_alert_sent_at is None  # ...but not held over the new reply
    assert prov.calls == 1                     # ...nor retried in-pass without it

    # The next catch-up tick after the new reply's grace retries instead of
    # skipping a "held" issue.
    later = datetime.now(timezone.utc) + timedelta(minutes=3)
    monkeypatch.setattr(review, "_utcnow", lambda: later)
    results = await review.finalize_due_reviews(
        session=session, provider=prov, client=_FakeMailgun(), catchup=True
    )
    # (three calls: the first pass's one, then this pass's attempt and its retry)
    assert prov.calls == 3 and results and results[0]["sent_to"] == -2
    assert issue.revise_alert_sent_at is not None  # no new reply this time: held


# --- the inbox preview line after a revise ------------------------------------


@pytest.mark.parametrize("editor_subject", [
    "Item 2 leads, Item 0 follows",  # the editor rewrote the line
    None,  # it kept the old line; the pipeline regenerates it (subject_stale)
])
async def test_revised_edition_preview_skips_the_new_subject_stories(
    session, editor_subject,
):
    """A reply that reorders the stories changes which two the subject names;
    the preview the subscriber gets is built from the revised edition at send,
    so it names neither of the new top two (2026-11-24: the preview repeated
    the subject's second story)."""
    import re

    class _Reorder(StubProvider):
        async def revise(self, data, *, toolkit=None):
            order = [2, 0, 1, 3]
            return ReviseResult(
                subject=editor_subject or data.subject,
                items=[RevisedItem(item_id=str(data.current_items[i]["item_id"]),
                                   blurb=data.current_items[i]["blurb"])
                       for i in order],
                note="Led with item 3.",
            )

    issue, _ = await _due_issue_with_subscriber(session, 4)
    issue.subject = "Digest: Item 0, Item 1"
    session.add(ReviewComment(issue_id=issue.id, body="Lead with item 3, please."))
    await session.flush()

    fake = _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=_Reorder(),
                                       client=fake, force=True)
    assert sent == 1 and issue.status == IssueStatus.SENT
    digest_mail = next(m for m in fake.sent if m["to"] == "a@x.com")
    assert "Item 2" in digest_mail["subject"] and "Item 0" in digest_mail["subject"]
    m = re.search(r'<div style="display:none[^"]*">(.*?)&#847;', digest_mail["html"])
    assert m and m.group(1) == "Also: Item 1 · Item 3"
