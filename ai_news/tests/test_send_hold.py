"""The send hold: the morning email waits, at most AUDIO_SEND_HOLD_MINUTES, for
its podcast episode (ai_news/audio/hold.py; docs/audio.md "The send hold").

The one outcome that must be impossible is an edition sent twice or not at
all, so the finalize tests end with the order of events shuffled: a second
finalize, the panel's send_all, a crash and the next tick, a reply, a clock
stepped back, the audio answering or not.
"""

from __future__ import annotations

import ast
import asyncio
import json
import random
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import select, update

from ai_news import config, db, digest
from ai_news.audio import alerts, build
from ai_news.audio import hold as send_hold
from ai_news.llm.provider import StubProvider
from ai_news.models import (
    AudioEpisode,
    AudioEpisodeStatus,
    Issue,
    IssueStatus,
    ReviewComment,
    Subscriber,
    SubscriberStatus,
)
from ai_news.pipeline import review
from tests.test_audio import _edition, _without_ffmpeg

LIMIT_S = 600


class _Clock:
    """Monotonic seconds and a wall clock that move only when the hold sleeps;
    ``on_sleep`` runs before each sleep returns."""

    def __init__(self, monkeypatch):
        self.mono = 0.0
        self.wall = datetime.now(timezone.utc)
        self.slept = 0.0
        self.on_sleep = None
        monkeypatch.setattr(send_hold, "_clock", lambda: self.mono)
        monkeypatch.setattr(send_hold, "_utcnow", lambda: self.wall)
        monkeypatch.setattr(send_hold, "_sleep", self.sleep)

    async def sleep(self, seconds):
        assert seconds > 0
        self.mono += seconds
        self.wall += timedelta(seconds=seconds)
        self.slept += seconds
        if self.on_sleep:
            await self.on_sleep()


@pytest.fixture
def held(tmp_path, monkeypatch):
    """The hold on (10 minutes), a public podcast, the tone backend, a temp
    AUDIO_DIR whose audio tick ran just now, and a clock the test moves."""
    monkeypatch.setattr(config, "AUDIO_SEND_HOLD_MINUTES", LIMIT_S // 60)
    monkeypatch.setattr(config, "AUDIO_PUBLIC", True)
    monkeypatch.setattr(config, "AUDIO_TTS_BACKEND", "tone")
    monkeypatch.setattr(config, "AUDIO_DIR", str(tmp_path / "audio"))
    # A reply makes the edition due at once (no 2-minute grace): the tests
    # are about what happens after the deadline.
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", -1)
    # Only today's edition holds: the tests' editions are dated 23 Nov.
    monkeypatch.setattr(config, "editorial_today", lambda: date(2026, 11, 23))
    tick = tmp_path / "audio" / send_hold.LAST_TICK
    tick.parent.mkdir(parents=True)
    tick.touch()
    return _Clock(monkeypatch)


# --- 1. the hold itself ----------------------------------------------------------


def test_the_send_path_imports_no_audio_code():
    """finalize imports audio/hold.py: it may import the standard library and
    config, nothing else of ours, so no audio code can run in a send."""
    tree = ast.parse(Path(send_hold.__file__).read_text())
    ours = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("ai_news"):
            ours |= {f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Import):
            ours |= {a.name for a in node.names if a.name.startswith("ai_news")}
    assert ours == {"ai_news.config"}
    # The tick's heartbeat, which the hold reads by path.
    assert send_hold.LAST_TICK == Path("alerts") / alerts.LAST_TICK


def test_the_audio_timer_ticks_often_enough_for_the_pick_up_wait():
    """A hold no tick has started on in PICKUP_S is given up: the timer must
    tick at least twice in that time through the send window."""
    timer = (Path(config.__file__).parent.parent / "deploy/systemd/ainews-audio.timer").read_text()
    assert "OnCalendar=*-*-* 07..10:00/1 Australia/Sydney" in timer
    assert send_hold.PICKUP_S >= 120 and send_hold.TICK_FRESH_S >= 120


def test_the_hold_ships_off():
    assert config.AUDIO_SEND_HOLD_MINUTES == 0


@pytest.mark.parametrize("raw, minutes", [("", 0), ("0", 0), ("10", 10), (" 10 ", 10), ("45", 30),
                                          ("-5", 0), ("10m", 0), ("10.5", 0), ("ten", 0)])
def test_a_malformed_setting_is_no_hold_never_a_failed_import(monkeypatch, raw, minutes):
    """Every send imports config: a typo in the line the maintainer edits by
    hand must be no hold, not a stopped morning."""
    monkeypatch.setenv("AINEWS_AUDIO_SEND_HOLD_MINUTES", raw)
    assert config._send_hold_minutes() == minutes


def test_zero_is_no_hold_and_no_file(held, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_SEND_HOLD_MINUTES", 0)
    assert send_hold.start(uuid.uuid4()) is None
    assert not send_hold.hold_dir().exists()


@pytest.mark.parametrize("change", ["not public", "no key", "tick stale", "tick never ran"])
def test_no_hold_when_the_audio_could_not_meet_it(held, monkeypatch, change):
    if change == "not public":
        monkeypatch.setattr(config, "AUDIO_PUBLIC", False)
    elif change == "no key":
        monkeypatch.setattr(config, "AUDIO_TTS_BACKEND", "elevenlabs")
        monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "")
    elif change == "tick stale":
        held.wall += timedelta(seconds=send_hold.TICK_FRESH_S + 5)
    else:
        (Path(config.AUDIO_DIR) / send_hold.LAST_TICK).unlink()
    assert send_hold.start(uuid.uuid4()) is None
    assert not send_hold.hold_dir().exists()


def test_only_the_pass_that_begins_a_hold_waits(held):
    """One waiter per edition: any later pass (a resume after a kill, a retry
    after a failed send, another finalize) finds the hold begun and sends at
    once, whatever the clock has done since."""
    issue_id = uuid.uuid4()
    first = send_hold.start(issue_id)
    assert (first.until - first.started).total_seconds() == LIMIT_S
    for step in (timedelta(seconds=1), timedelta(minutes=8), -timedelta(minutes=8),
                 -timedelta(hours=1), timedelta(hours=2)):
        held.wall = first.started + step
        assert send_hold.start(issue_id) is None


@pytest.mark.parametrize("content", ["", "{not json", '{"issue": "x"}',
                                     '{"issue": "%s", "started": "2026-11-23T08:00:00", '
                                     '"until": "2026-11-23T08:10:00"}'])
def test_a_hold_file_that_cannot_be_read_is_no_hold(held, content):
    issue_id = uuid.uuid4()
    send_hold.hold_dir().mkdir(parents=True)
    (send_hold.hold_dir() / f"{issue_id}.json").write_text(content.replace("%s", str(issue_id)))
    assert send_hold.start(issue_id) is None  # empty, broken, partial, or zone-less times


def test_a_hold_file_naming_another_edition_is_no_hold(held):
    issue_id = uuid.uuid4()
    other = send_hold.start(uuid.uuid4())
    (send_hold.hold_dir() / f"{issue_id}.json").write_text(json.dumps(
        {"issue": other.issue_id, "started": other.started.isoformat(), "until": other.until.isoformat()}))
    assert send_hold.start(issue_id) is None


def test_a_folder_that_cannot_be_written_is_no_hold(held):
    send_hold.hold_dir().write_text("a file where the folder should be")
    assert send_hold.start(uuid.uuid4()) is None


@pytest.mark.parametrize("answer, after, why", [
    (send_hold.READY, 0, "ready"), (send_hold.FAILED, 0, "failed"),
    (send_hold.SKIPPED, 0, "skipped"), ("garbage", 0, "unreadable"),
    (None, send_hold.PICKUP_S, "not picked up"), (send_hold.STARTED, LIMIT_S, "limit"),
])
async def test_what_ends_a_wait(held, answer, after, why):
    hold = send_hold.start(uuid.uuid4())
    if answer == "garbage":
        send_hold.hold_dir().joinpath(f"{hold.issue_id}.audio.json").write_text("{")
    elif answer:
        send_hold.mark(hold.issue_id, answer)
    assert await send_hold.wait(hold) == why
    assert held.slept == after


async def test_the_wait_is_measured_on_the_monotonic_clock(held):
    """A wall clock stepped back an hour mid-wait doesn't lengthen it."""
    hold = send_hold.start(uuid.uuid4())
    send_hold.mark(hold.issue_id, send_hold.STARTED)

    async def step_back():
        held.wall -= timedelta(hours=1)

    held.on_sleep = step_back
    assert await send_hold.wait(hold) == "limit" and held.slept == LIMIT_S


async def test_a_wait_that_faults_sends_now(held, monkeypatch):
    hold = send_hold.start(uuid.uuid4())

    def broken(_):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(send_hold, "audio_state", broken)
    assert await send_hold.wait(hold) == "error" and held.slept == 0


def test_the_audio_sees_each_hold_once_and_old_files_go(held):
    a, b = send_hold.start(uuid.uuid4()), None
    held.wall += timedelta(seconds=30)
    b = send_hold.start(uuid.uuid4())
    assert [h.issue_id for h in send_hold.waiting()] == [a.issue_id, b.issue_id]
    send_hold.mark(a.issue_id, send_hold.STARTED)
    assert [h.issue_id for h in send_hold.waiting()] == [b.issue_id]
    held.wall += timedelta(seconds=LIMIT_S)
    assert send_hold.waiting() == []  # its time is up: the send has gone
    import os

    for p in send_hold.hold_dir().iterdir():
        os.utime(p, (0, 0))
    assert send_hold.prune() == 3 and not any(send_hold.hold_dir().iterdir())


# --- 2. finalize with the hold ----------------------------------------------------


class _Mail:
    def __init__(self, fail=False, clock=None):
        self.sent: list[dict] = []
        self.fail = fail
        self.clock = clock
        self.first_reader_at = None  # the email's delay, on the hold's own clock
        self.who = None  # the shuffled test's stack of who is running
        self.first_sender = None

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        if self.fail:
            raise RuntimeError("Mailgun down")
        if to in READERS and self.first_reader_at is None and self.clock:
            self.first_reader_at = self.clock.mono
            self.first_sender = self.who[-1] if self.who else None
        self.sent.append({"to": to, "subject": subject, "text": text})
        return {"id": "fake"}

    def digests(self, issue) -> list[str]:
        return sorted(m["to"] for m in self.sent
                      if m["to"] in READERS and m["subject"] == issue.subject)


READERS = ("a@x.com", "b@x.com")


async def _in_review(*, reply: str | None = None, run_date=date(2026, 11, 23), items=True):
    async with db.session_scope() as s:
        issue = await _edition(s, run_date=run_date, status=IssueStatus.IN_REVIEW, sent_at=None,
                               review_sent_at=datetime.now(timezone.utc) - timedelta(hours=2))
        if not items:
            issue.item_count = 0
            issue.quick_takes = []
        if reply:
            s.add(ReviewComment(issue_id=issue.id, body=reply))
        for a in READERS:
            if not (await s.execute(select(Subscriber).where(Subscriber.email == a))).scalar():
                s.add(Subscriber(email=a, email_normalized=a, status=SubscriberStatus.ACTIVE))
        return issue.id


async def _finalize(issue_id, mail, **kw) -> int:
    async with db.session_scope() as s:
        issue = await s.get(Issue, issue_id)
        return await review.finalize_issue(s, issue, provider=StubProvider(), client=mail, **kw)


async def _status(issue_id):
    async with db.session_scope() as s:
        return (await s.get(Issue, issue_id)).status


async def test_with_the_hold_off_the_send_is_todays(engine, held, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_SEND_HOLD_MINUTES", 0)
    issue_id = await _in_review()
    mail = _Mail()
    assert await _finalize(issue_id, mail) == len(READERS)
    assert held.slept == 0 and not send_hold.hold_dir().exists()


async def test_the_send_waits_for_the_audio_then_goes_once(engine, held, monkeypatch, caplog):
    caplog.set_level("INFO", logger="ai_news.pipeline.review")
    issue_id = await _in_review(reply="looks good")
    mail = _Mail()

    async with db.session_scope() as s:
        issue = await s.get(Issue, issue_id)

        async def audio_answers():
            if held.slept >= 60:  # the tick picks it up and builds for a minute
                send_hold.mark(issue_id, send_hold.READY)
            assert mail.sent == []  # nothing goes while it waits
            assert not s.in_transaction()  # and no transaction stays open

        held.on_sleep = audio_answers
        assert await review.finalize_issue(s, issue, provider=StubProvider(), client=mail) == len(READERS)
    assert held.slept == 60 and await _status(issue_id) == IssueStatus.SENT
    assert "Send hold for issue 2026-11-23 ended (ready); sending" in caplog.text


@pytest.mark.parametrize("how", ["force", "dry_run", "empty edition"])
async def test_never_a_hold_for_a_forced_send_a_dry_run_or_nothing_to_read(engine, held, how):
    issue_id = await _in_review(items=how != "empty edition")
    mail = _Mail()
    kw = {"force": True} if how == "force" else {"dry_run": True} if how == "dry_run" else {}
    await _finalize(issue_id, mail, **kw)
    assert held.slept == 0
    assert not (send_hold.hold_dir() / f"{issue_id}.json").exists()


async def test_a_send_that_failed_is_retried_without_a_second_wait(engine, held):
    issue_id = await _in_review()

    async def ready():
        send_hold.mark(issue_id, send_hold.READY)

    held.on_sleep = ready
    with pytest.raises(digest.DigestDeliveryError):
        await _finalize(issue_id, _Mail(fail=True))
    assert held.slept == send_hold.POLL_S and await _status(issue_id) == IssueStatus.IN_REVIEW
    held.on_sleep, held.slept = None, 0
    mail = _Mail()
    assert await _finalize(issue_id, mail) == len(READERS) and held.slept == 0


async def test_only_todays_edition_is_ever_held(engine, held, monkeypatch):
    """Two editions due in one pass (yesterday's still in review): yesterday's
    goes at once and today's holds, so a pass waits at most once."""
    older = await _in_review(run_date=date(2026, 11, 22))
    newest = await _in_review()
    mail = _Mail()
    out = await review.finalize_due_reviews(provider=StubProvider(), client=mail)
    assert [r["sent_to"] for r in out] == [len(READERS), len(READERS)]
    assert held.slept == send_hold.PICKUP_S  # today's only: nobody picked it up
    assert not (send_hold.hold_dir() / f"{older}.json").exists()
    assert (send_hold.hold_dir() / f"{newest}.json").exists()


async def test_an_older_edition_due_during_todays_hold_never_holds_again(engine, held, monkeypatch):
    """Yesterday's edition comes due while today's holds (the flock keeps the
    ticks out): it waits behind that hold, never for one of its own."""
    older = await _in_review(run_date=date(2026, 11, 22))
    async with db.session_scope() as s:  # its review window still open
        await s.execute(update(Issue).where(Issue.id == older).values(
            review_sent_at=datetime.now(timezone.utc) - timedelta(minutes=10)))
    await _in_review()
    mail = _Mail(clock=held)
    await review.finalize_due_reviews(provider=StubProvider(), client=mail)
    assert await _status(older) == IssueStatus.IN_REVIEW and held.slept == send_hold.PICKUP_S
    async with db.session_scope() as s:  # it came due during today's hold
        await s.execute(update(Issue).where(Issue.id == older).values(
            review_sent_at=datetime.now(timezone.utc) - timedelta(hours=2)))
    # The tick is alive on the hold's clock, so only the date rule can stop a
    # hold here (a positive control: without it this test passed for nothing).
    import os

    tick = Path(config.AUDIO_DIR) / send_hold.LAST_TICK
    os.utime(tick, (held.wall.timestamp(), held.wall.timestamp()))
    assert send_hold._why_not(held.wall) is None
    before = held.slept
    await review.finalize_due_reviews(provider=StubProvider(), client=mail)
    assert await _status(older) == IssueStatus.SENT and held.slept == before
    assert not (send_hold.hold_dir() / f"{older}.json").exists()


async def test_the_held_alert_says_when_a_waiting_send_may_go_first(engine, held, monkeypatch):
    """A newer reply landed during a failing revise, so the edition isn't
    latched and "retries by itself"; but if a send is already waiting, that
    one may go first without the replies, and the alert says so."""
    from tests.test_review import _FailingReviseProvider

    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue_id = await _in_review(reply="drop the lead")
    mail = _Mail()
    real = review._replied_since

    async def a_reply_landed(*a, **kw):
        return True

    monkeypatch.setattr(review, "_replied_since", a_reply_landed)
    send_hold.start(issue_id)  # a send is waiting for the episode
    await review.finalize_due_reviews(provider=_FailingReviseProvider(), client=mail, may_hold=False)
    (alert,) = [m for m in mail.sent if "HELD" in m["subject"]]
    assert "retries by itself" in alert["text"] and "may go out first" in alert["text"]
    monkeypatch.setattr(review, "_replied_since", real)


async def test_an_edition_held_by_another_pass_mid_wait_is_not_sent(engine, held, monkeypatch):
    """The timer's pass waits; mid-wait a reply comes and the panel's retry
    can't apply it, so the edition is HELD and the maintainer told so. The
    waiting pass must not then send it."""
    from tests.test_review import _FailingReviseProvider

    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue_id = await _in_review(reply="looks good")
    mail = _Mail()

    async def panel_fails():
        if held.slept == send_hold.POLL_S:
            async with db.session_scope() as s:
                s.add(ReviewComment(issue_id=issue_id, body="drop the lead"))
            await review.finalize_due_reviews(provider=_FailingReviseProvider(), client=mail,
                                              may_hold=False)
            send_hold.mark(issue_id, send_hold.READY)

    held.on_sleep = panel_fails
    assert await _finalize(issue_id, mail) == 0
    issue = await _issue(issue_id)
    assert issue.status == IssueStatus.IN_REVIEW and issue.revise_alert_sent_at is not None
    assert mail.digests(issue) == []


async def test_the_panels_finalize_never_holds(engine, held, monkeypatch):
    """The maintainer asking for the send now: no wait, and the panel (one run
    at a time) is never kept busy by one."""
    from server.admin import _finalize_now

    issue_id = await _in_review()
    mail = _Mail()
    monkeypatch.setattr("integuide.email.MailgunClient", lambda: mail)
    await _finalize_now()
    assert held.slept == 0 and await _status(issue_id) == IssueStatus.SENT
    assert mail.digests(await _issue(issue_id)) == sorted(READERS)


async def test_a_lock_taken_after_the_wait_leaves_the_send_to_the_next_tick(engine, held, monkeypatch):
    """SQLite always grants the send lock; on Postgres the waiting finalize can
    find it taken when it re-takes it. Then it sends nothing, and the next
    tick sends once, with no second wait."""
    issue_id = await _in_review(reply="looks good")
    grants = iter([True, False])  # the first take; the re-take after the wait
    monkeypatch.setattr(digest, "try_lock_issue_for_send", lambda s, i: _async(next(grants, True)))

    async def ready():
        send_hold.mark(issue_id, send_hold.READY)

    held.on_sleep = ready
    mail = _Mail()
    assert await _finalize(issue_id, mail) == 0
    assert mail.sent == [] and await _status(issue_id) == IssueStatus.IN_REVIEW
    held.slept = 0
    assert await _finalize(issue_id, mail) == len(READERS) and held.slept == 0
    assert mail.digests(await _issue(issue_id)) == sorted(READERS)


async def test_whoever_sends_acks_every_reply_applied_to_the_edition(engine, held, monkeypatch):
    """The timer's pass applies R1 and waits; mid-wait the reviewer sends R2
    and the panel's finalize (which never holds) applies it and sends. Its
    ack answers R1 too: the sender reads every applied reply under the send
    lock, so no reply is lost to who applied what."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    issue_id = await _in_review(reply="drop item 2")
    mail = _Mail(clock=held)

    async def panel_mid_wait():
        if held.slept == send_hold.POLL_S:
            async with db.session_scope() as s:
                s.add(ReviewComment(issue_id=issue_id, body="also retitle the lead"))
            assert await _finalize(issue_id, mail, may_hold=False) == len(READERS)

    held.on_sleep = panel_mid_wait
    assert await _finalize(issue_id, mail) == 0  # the panel sent it
    acks = [m for m in mail.sent if m["to"] == "rev@x.com" and "also retitle the lead" in (m["text"] or "")]
    assert len(acks) == 1 and "drop item 2" in acks[0]["text"]
    assert mail.digests(await _issue(issue_id)) == sorted(READERS)


async def test_a_revise_an_earlier_pass_applied_is_acked_with_this_one(engine, held, monkeypatch):
    """An earlier pass applied R0 and never sent (a 0/N, a kill); this pass
    applies R1 and sends both: its ack answers both (before 2026-11-23 a pass
    with replies of its own acked only those)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    monkeypatch.setattr(config, "AUDIO_SEND_HOLD_MINUTES", 0)
    issue_id = await _in_review(reply="also retitle the lead")
    async with db.session_scope() as s:
        s.add(ReviewComment(issue_id=issue_id, body="drop item 2", processed=True,
                            created_at=datetime.now(timezone.utc) - timedelta(minutes=30)))
    mail = _Mail()
    assert await _finalize(issue_id, mail) == len(READERS)
    (ack,) = [m for m in mail.sent if m["to"] == "rev@x.com" and "retitle" in (m["text"] or "")]
    assert "drop item 2" in ack["text"]


async def _async(value):
    return value


async def _issue(issue_id):
    async with db.session_scope() as s:
        return await s.get(Issue, issue_id)


# The table of cases (docs/state-machines.md "The send hold"), each an event
# that can happen while the first finalize waits, at a random point in it.
_EVENTS = ("audio started", "audio ready", "audio failed", "send_all", "another finalize",
           "crash", "clock back", "reply", "panel revise fails")


@pytest.mark.parametrize("seed", range(64))
async def test_shuffled_events_never_send_twice_or_not_at_all(engine, held, monkeypatch, seed):
    rng = random.Random(seed)
    events = rng.sample(_EVENTS, rng.randint(1, len(_EVENTS)))
    if "audio ready" in events and "audio failed" in events:
        events.remove(rng.choice(["audio ready", "audio failed"]))
    polls = LIMIT_S // send_hold.POLL_S
    # "audio started" early keeps the wait going past the pick-up time, so the
    # later events can land anywhere up to the limit.
    when = {e: (1 if e == "audio started" else rng.randint(1, polls)) for e in events}
    step = timedelta(minutes=rng.choice([1, 3, 6, 60]))
    issue_id = await _in_review(reply=rng.choice([None, "looks good", "drop item 2"]))
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    mail = _Mail(clock=held)
    # The panel's send_all builds its own client (send_issue's import).
    monkeypatch.setattr("integuide.email.MailgunClient", lambda: mail)
    who = ["first"]
    mail.who = who
    poll = [0]
    held_by_panel: list[str] = []

    class Crash(BaseException):  # a kill, not an error: nothing may catch it
        pass

    async def run(event):
        if event == "audio started":
            send_hold.mark(issue_id, send_hold.STARTED)
        elif event == "audio ready":
            send_hold.mark(issue_id, send_hold.READY)
        elif event == "audio failed":
            send_hold.mark(issue_id, send_hold.FAILED)
        elif event == "send_all":
            from server.admin import _send_latest

            who.append("send_all")
            try:
                await _send_latest(recipient_override=None, mark_sent=True, subject_prefix="")
            except RuntimeError:
                pass  # nothing to send: already SENT
            finally:
                who.pop()
        elif event == "another finalize":
            who.append("another")
            try:
                await _finalize(issue_id, mail)
            finally:
                who.pop()
        elif event == "clock back":
            held.wall -= step
        elif event == "reply":
            async with db.session_scope() as s:
                s.add(ReviewComment(issue_id=issue_id, body="also drop item 1"))
        elif event == "panel revise fails":
            from tests.test_review import _FailingReviseProvider

            async with db.session_scope() as s:
                s.add(ReviewComment(issue_id=issue_id, body="drop the lead"))
            who.append("another")
            try:
                await review.finalize_due_reviews(provider=_FailingReviseProvider(), client=mail,
                                                  may_hold=False)
            finally:
                who.pop()
            if (await _issue(issue_id)).revise_alert_sent_at is not None:
                held_by_panel.append(who[0])  # held while "first" waited, or "later"

    pending = sorted(events, key=lambda e: when[e])

    async def on_sleep():
        if who[-1] != "first":
            return
        poll[0] += 1
        while pending and when[pending[0]] <= poll[0]:
            event = pending.pop(0)
            if event == "crash":
                raise Crash()
            await run(event)

    held.on_sleep = on_sleep
    try:
        await _finalize(issue_id, mail)
    except Crash:
        pass
    # What was still to happen happens before the next tick; then the next
    # ticks run as the timer's would (finalize_due_reviews, a catch-up).
    who[0] = "later"
    for event in pending:
        if event != "crash":
            await run(event)
    for _ in range(2):
        await review.finalize_due_reviews(provider=StubProvider(), client=mail, catchup=True)

    async with db.session_scope() as s:
        issue = await s.get(Issue, issue_id)
    if "first" in held_by_panel:
        # Held while the first pass waited (a reply the panel's revise couldn't
        # apply; the maintainer told so): the waiting pass never sends it. A
        # later explicit release (send_all, a by-hand finalize) may.
        assert mail.first_sender != "first", events
    if issue.status == IssueStatus.IN_REVIEW:
        assert held_by_panel and issue.revise_alert_sent_at, events  # held, and only so
        assert mail.digests(issue) == [], events
        return
    assert issue.status == IssueStatus.SENT, events
    assert mail.digests(issue) == sorted(READERS), events  # each reader once
    # The email's real delay: when the first reader's email went, on the
    # hold's own clock. At most the limit, whatever the order or the clock did.
    assert mail.first_reader_at <= LIMIT_S, (events, when, mail.first_reader_at)


def test_the_send_time_reaches_no_script_chapter_or_show_note(held):
    """The script key leaves out Digest.published (the send time, empty before
    the send) so an episode staged before the send matches the sent edition.
    That is only sound while nothing spoken or noted reads it: pin that."""
    from ai_news.audio import assemble
    from ai_news.audio.models import Digest
    from ai_news.llm import prompts

    base = {"id": "i", "date": "2026-11-23", "published": "", "title": "T",
            "archive_url": "https://n.example/archive/i", "stories": []}
    before, after = Digest(**base), Digest(**{**base, "published": "2026-11-22T21:09:56+00:00"})
    assert prompts.format_audio_script_user_prompt(before) == prompts.format_audio_script_user_prompt(after)
    assert assemble.show_notes(before, []) == assemble.show_notes(after, [])
    assert build._script_key(before) == build._script_key(after)


# --- 3. the audio side ------------------------------------------------------------


async def _sent(issue_id):
    async with db.session_scope() as s:
        await s.execute(update(Issue).where(Issue.id == issue_id).values(
            status=IssueStatus.SENT, sent_at=datetime.now(timezone.utc)))


def _count_renders(monkeypatch) -> list:
    calls = []
    real = build._render_and_assemble

    async def counting(*a, **kw):
        calls.append(1)
        return await real(*a, **kw)

    monkeypatch.setattr(build, "_render_and_assemble", counting)
    return calls


async def test_a_held_edition_is_built_staged_and_published_with_its_send(engine, held, monkeypatch):
    _without_ffmpeg(monkeypatch)
    renders = _count_renders(monkeypatch)
    issue_id = await _in_review()
    hold = send_hold.start(issue_id)
    seen = {}

    async def finalize_sends():
        # While the tick waits for the send: staged, said ready, and nowhere public.
        seen["state"] = send_hold.audio_state(hold.issue_id)
        async with db.session_scope() as s:
            seen["rows"] = (await s.execute(select(AudioEpisode))).scalars().all()
        seen["served"] = list(build.episodes_dir().glob("*.mp3")) if build.episodes_dir().exists() else []
        seen["staged"] = sorted(p.name for p in build._staged_dir().iterdir())
        await _sent(issue_id)

    held.on_sleep = finalize_sends
    result = await build.run_tick()
    assert seen["state"] == send_hold.READY and seen["rows"] == [] and seen["served"] == []
    assert seen["staged"] == [f"{issue_id}.json", f"{issue_id}.mp3"]
    assert result.built == ["2026-11-23"] and len(renders) == 1  # one render: the held one
    async with db.session_scope() as s:
        ep = (await s.execute(select(AudioEpisode).where(AudioEpisode.issue_id == issue_id))).scalar_one()
    assert (ep.status, ep.audio_file, ep.builds) == (AudioEpisodeStatus.READY, "2026-11-23.mp3", 1)
    assert ep.chapters == [] and ep.duration_s == 12.0 and ep.notes_html
    assert not any(build._staged_dir().iterdir())
    assert not (Path(config.AUDIO_DIR) / "scripts" / f"{issue_id}.json").exists()


async def test_the_published_line_says_what_the_staged_build_bought(engine, held, monkeypatch, caplog):
    """The speech is bought by the build a held send waits for and published by a
    later step that buys nothing. The "published" line is the journal's one
    figure for an episode's speech, so it carries the staging build's spend
    (check-logs 2026-12-04: nine held mornings in a row read "speech $0.00")."""
    _without_ffmpeg(monkeypatch)

    async def bought(rendered, settings, engine_name):
        return 1.5

    monkeypatch.setattr(build, "_ledger_speech", bought)
    caplog.set_level("INFO", logger="ai_news.audio.build")
    issue_id = await _in_review()
    send_hold.start(issue_id)

    async def finalize_sends():
        assert json.loads((build._staged_dir() / f"{issue_id}.json").read_text())["spent"] == 1.5
        await _sent(issue_id)

    held.on_sleep = finalize_sends
    result = await build.run_tick()
    assert result.built == ["2026-11-23"]
    published = [r.getMessage() for r in caplog.records if "published 2026-11-23.mp3" in r.getMessage()]
    assert len(published) == 1 and published[0].endswith("speech $1.50)")


@pytest.mark.parametrize("stored", ["absent", None, "not a number", float("nan"), float("inf"), -1.5])
async def test_a_staged_episode_without_a_readable_spend_is_still_published(
        engine, held, monkeypatch, caplog, stored):
    """A file staged by the code before 2026-12-04 has no ``spent``; the figure is
    for the log, so its absence (or junk in it) never costs a second render, and
    a value that is no amount (``json`` writes and reads NaN and Infinity) is
    logged as $0.00, never as "speech $nan"."""
    _without_ffmpeg(monkeypatch)
    renders = _count_renders(monkeypatch)
    caplog.set_level("INFO", logger="ai_news.audio.build")
    issue_id = await _in_review()
    send_hold.start(issue_id)

    async def finalize_sends():
        path = build._staged_dir() / f"{issue_id}.json"
        meta = json.loads(path.read_text())
        if stored == "absent":
            meta.pop("spent")
        else:
            meta["spent"] = stored
        path.write_text(json.dumps(meta))
        await _sent(issue_id)

    held.on_sleep = finalize_sends
    result = await build.run_tick()
    assert result.built == ["2026-11-23"] and len(renders) == 1
    published = [r.getMessage() for r in caplog.records if "published 2026-11-23.mp3" in r.getMessage()]
    assert len(published) == 1 and published[0].endswith("speech $0.00)")


async def test_a_staged_episode_of_other_words_is_never_published(engine, held, monkeypatch):
    _without_ffmpeg(monkeypatch)
    renders = _count_renders(monkeypatch)
    issue_id = await _in_review()
    send_hold.start(issue_id)
    held.on_sleep = None
    monkeypatch.setattr(build, "_await_send", _no_wait)
    await build.run_tick()  # staged, not sent
    assert len(renders) == 1 and (build._staged_dir() / f"{issue_id}.mp3").exists()
    # A finalize elsewhere changed the words before the send went.
    from ai_news.models import Item

    async with db.session_scope() as s:
        await s.execute(update(Item).where(Item.issue_id == issue_id, Item.position == 1)
                        .values(blurb="A second blurb, rewritten by the revise."))
    await _sent(issue_id)
    await build.run_tick()
    assert len(renders) == 2  # built again from the words that went out
    assert not any(build._staged_dir().iterdir())


async def _no_wait(issue_id, held):
    return False


async def test_a_held_edition_is_built_once_even_after_a_crash(engine, held, monkeypatch):
    _without_ffmpeg(monkeypatch)
    renders = _count_renders(monkeypatch)
    issue_id = await _in_review()
    send_hold.start(issue_id)
    send_hold.mark(issue_id, send_hold.STARTED)  # a tick that died mid-build
    await build.run_tick()
    assert renders == [] and send_hold.audio_state(issue_id) == send_hold.STARTED


async def test_a_build_that_fails_tells_the_held_send_at_once(engine, held, monkeypatch, caplog):
    _without_ffmpeg(monkeypatch)
    issue_id = await _in_review()
    hold = send_hold.start(issue_id)

    async def refused(*a, **kw):
        from ai_news.audio import tts

        raise tts.TTSRefused("ElevenLabs refused the words")

    monkeypatch.setattr(build, "_render_and_assemble", refused)
    await build.run_tick()
    assert send_hold.audio_state(issue_id) == send_hold.FAILED
    assert await send_hold.wait(hold) == "failed" and held.slept == 0
    assert "the episode for a held send failed" in caplog.text
    # Refused words: the saved script goes, so the build after the send writes another.
    assert not (Path(config.AUDIO_DIR) / "scripts" / f"{issue_id}.json").exists()


async def test_a_hold_for_an_edition_already_sent_is_skipped(engine, held, monkeypatch):
    _without_ffmpeg(monkeypatch)
    renders = _count_renders(monkeypatch)
    issue_id = await _in_review()
    send_hold.start(issue_id)
    await _sent(issue_id)  # sent by force, or the panel, before the tick came
    await build.run_tick()
    assert send_hold.audio_state(issue_id) == send_hold.SKIPPED
    assert len(renders) == 1  # the ordinary build after the send, no staged one
