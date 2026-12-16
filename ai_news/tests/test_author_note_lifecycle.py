"""Author-note lifecycle fixes from the 2026-11-07 state-machine audit.

The approval reply gates cold email to third parties, so every fix here
prefers losing a note to sending one twice. SUB-4: a crash or failed commit
between Mailgun accepting a note and its SENT commit left it PENDING, and the
next "send all" mailed the author again. SUB-11: the expiry sweep and the
approval loop both read-modify-wrote the same rows.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update
from sqlalchemy.dialects import sqlite

from ai_news import config
from ai_news.models import AuthorNote, AuthorNoteStatus
from ai_news.pipeline import author_notes
from tests.test_author_notes import _FakeMailgun, _enable, _pending_batch, _sent_issue

REV = "rev@example.com"


class _Crash(BaseException):
    """A process death: not an Exception, so nothing in the loop catches it."""


async def _status(session, note_id) -> str:
    return (
        await session.execute(select(AuthorNote.status).where(AuthorNote.id == note_id))
    ).scalar_one()


async def _apply(session, notes, body, notes_client, ack_client=None):
    return await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender=REV, body=body,
        notes_client=notes_client, ack_client=ack_client or _FakeMailgun(),
    )


# --- SUB-4 ---------------------------------------------------------------------


async def test_the_claim_is_committed_before_the_send(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 1)
    from ai_news import db

    seen = []

    class _Peek(_FakeMailgun):
        async def send(self, to, **kw):
            # Another connection's view: committed, not just flushed.
            async with db.get_session_factory()() as other:
                seen.append(await _status(other, notes[0].id))
            return await super().send(to, **kw)

    out = await _apply(session, notes, "send all", _Peek())
    assert out == {"sent": 1, "declined": 0, "failed": 0}
    assert seen == [AuthorNoteStatus.SENDING]
    assert notes[0].status == AuthorNoteStatus.SENT and notes[0].sent_at is not None


async def test_a_crash_after_mailgun_accepted_never_sends_twice(session, monkeypatch):
    """The SUB-4 sequence: Mailgun accepts, the process dies before the SENT
    commit, the maintainer (no ack) replies "send all" again."""
    notes = await _pending_batch(session, monkeypatch, 2)
    mailed: list[str] = []

    class _AcceptThenDie(_FakeMailgun):
        async def send(self, to, **kw):
            mailed.append(to)
            raise _Crash  # Mailgun has it; the stamp never commits

    try:
        await _apply(session, notes, "send all", _AcceptThenDie())
    except _Crash:
        await session.rollback()  # the dead process's uncommitted work
    assert mailed == ["a0@example.org"]

    again, ack = _FakeMailgun(), _FakeMailgun()
    out = await _apply(session, notes, "send them all please", again, ack)
    # Note 1 was claimed: never re-sent. Note 2 was never claimed: sent now.
    assert [m["to"] for m in again.sent] == ["a1@example.org"]
    assert out["sent"] == 1
    assert await _status(session, notes[0].id) == AuthorNoteStatus.SENDING
    text = ack.sent[0]["text"]
    assert "NEVER CONFIRMED" in text and "#1 to a0@example.org" in text


async def test_a_failed_sent_commit_still_acks_and_never_resends(session, monkeypatch):
    """A commit that fails after Mailgun accepted: the session is rolled back
    (it used to flush on a dead transaction and raise, so no ack went out),
    the claim stands, and the maintainer is told."""
    notes = await _pending_batch(session, monkeypatch, 2)
    ids, token = [n.id for n in notes], notes[0].approval_token  # rows expire on rollback
    real_commit = session.commit
    commits = {"n": 0}

    async def flaky_commit():
        commits["n"] += 1
        if commits["n"] == 3:  # 1: decisions, 2: note 1's claim, 3: its SENT stamp
            raise RuntimeError("connection reset")
        await real_commit()

    session.commit = flaky_commit
    sender, ack = _FakeMailgun(), _FakeMailgun()
    out = await _apply(session, notes, "send all", sender, ack)
    session.commit = real_commit
    assert [m["to"] for m in sender.sent] == ["a0@example.org"]
    assert out["sent"] == 0 and out["unconfirmed"] == 1 and out["untried"] == 1
    text = ack.sent[0]["text"]
    assert "NOT CONFIRMED" in text and "#1 to a0@example.org" in text
    assert "Not attempted" in text and "#2 to a1@example.org" in text
    assert await _status(session, ids[0]) == AuthorNoteStatus.SENDING
    assert await _status(session, ids[1]) == AuthorNoteStatus.PENDING
    # A fresh reply sends only the untried note.
    again = _FakeMailgun()
    await author_notes.apply_author_note_approval(
        session, token=token, sender=REV, body="send all of them",
        notes_client=again, ack_client=_FakeMailgun(),
    )
    assert [m["to"] for m in again.sent] == ["a1@example.org"]


async def test_a_refused_send_releases_its_claim(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 1)
    out = await _apply(session, notes, "send all", _FakeMailgun(fail=True))
    assert out == {"sent": 0, "declined": 0, "failed": 1}
    assert await _status(session, notes[0].id) == AuthorNoteStatus.PENDING
    assert notes[0].decided_at is None


class _RaisingMailgun(_FakeMailgun):
    def __init__(self, exc):
        super().__init__()
        self._exc = exc

    async def send(self, **kwargs):
        raise self._exc


async def test_a_lost_mailgun_answer_keeps_the_claim(session, monkeypatch):
    """A read timeout can follow an accepted send: the note stays SENDING and
    is never offered again, so a "send it" retry can't cold-email the author
    twice (review of SUB-4)."""
    import httpx

    notes = await _pending_batch(session, monkeypatch, 1)
    token, nid = notes[0].approval_token, notes[0].id
    ack = _FakeMailgun()
    out = await _apply(session, notes, "send all",
                       _RaisingMailgun(httpx.ReadTimeout("no answer")), ack)
    assert out["sent"] == 0 and out["failed"] == 0 and out["unconfirmed"] == 1
    assert await _status(session, nid) == AuthorNoteStatus.SENDING
    assert "no answer from Mailgun" in ack.sent[0]["text"]
    again = _FakeMailgun()
    await author_notes.apply_author_note_approval(
        session, token=token, sender=REV, body="send it again",
        notes_client=again, ack_client=_FakeMailgun(),
    )
    assert again.sent == []


async def test_a_connect_error_releases_the_claim(session, monkeypatch):
    """A connection that never opened proves nothing went out: the note goes
    back to PENDING for a fresh reply."""
    import httpx

    notes = await _pending_batch(session, monkeypatch, 1)
    out = await _apply(session, notes, "send all",
                       _RaisingMailgun(httpx.ConnectError("refused")))
    assert out == {"sent": 0, "declined": 0, "failed": 1}
    assert await _status(session, notes[0].id) == AuthorNoteStatus.PENDING


async def test_a_failed_claim_commit_lists_the_note_as_untried(session, monkeypatch):
    """The claim's commit failing rolls the note back to PENDING: the ack must
    list it as not attempted, not say "Nothing was pending"."""
    notes = await _pending_batch(session, monkeypatch, 1)
    nid = notes[0].id
    real_commit = session.commit
    commits = {"n": 0}

    async def flaky_commit():
        commits["n"] += 1
        if commits["n"] == 2:  # 1: decisions, 2: the claim
            raise RuntimeError("connection reset")
        await real_commit()

    session.commit = flaky_commit
    sender, ack = _FakeMailgun(), _FakeMailgun()
    out = await _apply(session, notes, "send all", sender, ack)
    session.commit = real_commit
    assert sender.sent == []
    assert out.get("untried") == 1
    assert "Not attempted" in ack.sent[0]["text"]
    assert await _status(session, nid) == AuthorNoteStatus.PENDING


async def test_a_claimed_note_counts_for_the_cooldown(session, monkeypatch):
    """It may have reached the author, so they aren't thanked again inside
    the window."""
    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 1)
    session.add(AuthorNote(
        item_id=items[0].id, position=1, recipient_email="jo@example.org",
        author_name="Jo Bloggs", subject="s", body="b",
        status=AuthorNoteStatus.SENDING, approval_token="t",
        created_at=datetime.now(timezone.utc),
    ))
    await session.flush()
    emails, people = await author_notes._recently_noted(session)
    assert "jo@example.org" in emails and "jo bloggs" in people


# --- SUB-11 --------------------------------------------------------------------


async def test_a_note_expired_mid_apply_is_not_sent(session, monkeypatch):
    """The batch was fresh when the reply was read; the finalize-side sweep
    expires note 2 while note 1 is sending. The claim's compare-and-set loses
    and note 2 stays EXPIRED, unsent; before, the loop sent it and then wrote
    SENT over EXPIRED (or the sweep wrote EXPIRED over SENT)."""
    notes = await _pending_batch(session, monkeypatch, 2)
    second = notes[1].id

    class _SweepDuringFirstSend(_FakeMailgun):
        async def send(self, to, **kw):
            if not self.sent:
                await session.execute(
                    update(AuthorNote).where(AuthorNote.id == second)
                    .values(status=AuthorNoteStatus.EXPIRED)
                    .execution_options(synchronize_session=False)
                )
            return await super().send(to, **kw)

    sender, ack = _SweepDuringFirstSend(), _FakeMailgun()
    out = await _apply(session, notes, "send all", sender, ack)
    assert [m["to"] for m in sender.sent] == ["a0@example.org"]
    assert out["sent"] == 1 and out["lapsed"] == 1
    assert notes[1].status == AuthorNoteStatus.EXPIRED and notes[1].sent_at is None
    assert "Expired before they could be sent: #2 to a1@example.org" in ack.sent[0]["text"]


async def test_the_expiry_is_one_compare_and_set_update(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 3)
    old = datetime.now(timezone.utc) - timedelta(
        hours=config.AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS + 1
    )
    for n, status in zip(notes, (AuthorNoteStatus.PENDING, AuthorNoteStatus.SENDING,
                                 AuthorNoteStatus.SENT)):
        n.created_at, n.status = old, status
    await session.flush()

    seen = []
    real = session.execute

    async def spy(stmt, *a, **kw):
        seen.append(str(stmt.compile(dialect=sqlite.dialect())))
        return await real(stmt, *a, **kw)

    session.execute = spy
    assert await author_notes._expire_stale_pending(session) == 1
    session.execute = real
    writes = [q for q in seen if q.startswith("UPDATE")]
    assert len(writes) == 1 and "status = ?" in writes[0].split("WHERE")[1]
    assert [n.status for n in notes] == [
        AuthorNoteStatus.EXPIRED, AuthorNoteStatus.SENDING, AuthorNoteStatus.SENT,
    ]


# --- SUB-5 ---------------------------------------------------------------------


async def test_a_different_reply_during_an_apply_waits_and_gets_its_own_ack(
    session, monkeypatch
):
    """Reply 2 lands while reply 1 is still sending. It used to be dropped:
    no ack, not stamped, not kept. Now it waits for reply 1's turn, then runs
    against what is left, with its own ack; a replay of reply 1 is ignored."""
    from ai_news import db

    notes = await _pending_batch(session, monkeypatch, 2)
    token, ids = notes[0].approval_token, [n.id for n in notes]
    await session.commit()
    entered, release = asyncio.Event(), asyncio.Event()

    class _Slow(_FakeMailgun):
        async def send(self, to, **kw):
            entered.set()
            await release.wait()
            if to == "a1@example.org":
                return None  # Mailgun refused note 2: back to PENDING
            return await super().send(to, **kw)

    async def apply(s, body, client, ack):
        return await author_notes.apply_author_note_approval(
            s, token=token, sender=REV, body=body, notes_client=client, ack_client=ack,
        )

    factory = db.get_session_factory()
    ack1, ack2 = _FakeMailgun(), _FakeMailgun()
    first = asyncio.create_task(apply(session, "send all", _Slow(), ack1))
    await entered.wait()
    async with factory() as s2, factory() as s3:
        second_client = _FakeMailgun()
        second = asyncio.create_task(apply(s2, "and please do 2", second_client, ack2))
        replay = await apply(s3, "send all", _FakeMailgun(), _FakeMailgun())
        assert replay == {"sent": 0, "declined": 0, "in_progress": True}
        await asyncio.sleep(0.05)
        assert not second.done()  # waiting on the token's lock, not dropped
        release.set()
        out1, out2 = await first, await second
    assert out1 == {"sent": 1, "declined": 0, "failed": 1}
    assert out2 == {"sent": 1, "declined": 0, "failed": 0}
    assert [m["to"] for m in second_client.sent] == ["a1@example.org"]
    assert ack1.sent and ack2.sent and "#2 to a1@example.org" in ack2.sent[0]["text"]
    async with factory() as s4:
        rows = (await s4.execute(select(AuthorNote).where(AuthorNote.id.in_(ids)))).scalars().all()
        assert all("and please do 2" in (r.approval_reply or "") for r in rows)
    assert token not in author_notes._IN_FLIGHT and token not in author_notes._TOKEN_LOCKS


# --- SUB-13 --------------------------------------------------------------------


async def _sent_note(session, item, email, *, days_ago: float) -> AuthorNote:
    note = AuthorNote(
        item_id=item.id, position=1, recipient_email=email, subject="s", body="b",
        status=AuthorNoteStatus.SENT, approval_token=f"t{days_ago}",
        sent_at=datetime.now(timezone.utc) - timedelta(days=days_ago),
    )
    session.add(note)
    await session.flush()
    return note


async def test_a_bounce_stamps_only_the_latest_recent_note(session, monkeypatch):
    from server.review_routes import _apply_delivery_event

    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 2)
    old = await _sent_note(session, items[0], "jane@example.org", days_ago=40)
    new = await _sent_note(session, items[1], "jane@example.org", days_ago=1)
    await _apply_delivery_event(
        session, event="failed", severity="permanent",
        recipient="jane@example.org", reason="no such user",
    )
    assert new.delivery_note == "bounced: no such user"
    assert old.delivery_note is None  # weeks old: not what this bounce is about


async def test_an_expired_note_is_stamped_expired_not_bounced(session, monkeypatch):
    """Mailgun's retries ran out on the note (reason "old", code 602): it did
    not arrive, but no server refused the address, and the stamp is what the
    discovery step reads as a dead address."""
    from server.review_routes import _apply_delivery_event

    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 1)
    note = await _sent_note(session, items[0], "jane@example.org", days_ago=1)
    await _apply_delivery_event(
        session, event="failed", severity="permanent",
        recipient="jane@example.org", reason="old", smtp_status={"code": 602},
    )
    assert note.delivery_note == "expired: old"


async def test_a_digest_bounce_never_stamps_a_note(session, monkeypatch):
    """An author who also subscribes: the digest's bounce names the main
    sending domain, so it isn't about the note."""
    from server.review_routes import _apply_delivery_event

    _enable(monkeypatch, AUTHOR_NOTES_MAILGUN_DOMAIN="Stories.Example.org")
    issue, items = await _sent_issue(session, 1)
    note = await _sent_note(session, items[0], "jane@example.org", days_ago=0.1)
    await _apply_delivery_event(
        session, event="complained", recipient="jane@example.org",
        sending_domain="ma.example.org",
    )
    assert note.delivery_note is None
    await _apply_delivery_event(
        session, event="complained", recipient="jane@example.org",
        sending_domain="stories.example.org",
    )
    assert note.delivery_note == "complained"


def test_the_events_webhook_reads_the_sending_domain_and_time(client, monkeypatch):
    import time as _time

    from tests.test_routes import _mg_signature

    seen = {}

    async def spy(session, **kw):
        seen.update(kw)

    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr("server.review_routes._apply_delivery_event", spy)
    ts = _time.time() - 3600
    r = client.post("/webhooks/mailgun/events", json={
        "signature": _mg_signature(),
        "event-data": {
            "event": "complained", "recipient": "a@b.org", "timestamp": ts,
            "envelope": {"sender": "editor@brand.example"},
            "message": {"headers": {"message-id": "<1.2@Stories.Example.org>"}},
        },
    })
    assert r.status_code == 200
    assert seen["sending_domain"] == "stories.example.org"
    assert abs(seen["event_at"].timestamp() - ts) < 1


def test_event_sending_domain_fallbacks():
    from server.review_routes import _event_sending_domain

    assert _event_sending_domain(
        {"message": {"headers": {"message-id": "<2026.1.ABC@mg.Example.org>"}}}
    ) == "mg.example.org"
    # The Message-Id wins over an envelope sender on another domain (an
    # AUTHOR_NOTES_FROM outside the sending domain must not skip every stamp).
    assert _event_sending_domain({
        "envelope": {"sender": "notes@brand.example"},
        "message": {"headers": {"message-id": "<x@mg.example.org>"}},
    }) == "mg.example.org"
    assert _event_sending_domain({"domain": " Legacy.example "}) == "legacy.example"
    assert _event_sending_domain({"envelope": "junk", "message": []}) is None
