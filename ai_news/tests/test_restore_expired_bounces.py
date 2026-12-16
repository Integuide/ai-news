"""scripts/restore_expired_bounces.py: readers the events webhook removed for
a message Mailgun stopped retrying (reason "old", code 602) are put back.

The webhook no longer removes them (#951), so each test builds the state the
old handler left: an unsubscribed row and its `bounced` event.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update

from ai_news import reconfirm
from ai_news.models import (
    Subscriber,
    SubscriberEvent,
    SubscriberEventType,
    SubscriberList,
    SubscriberStatus,
)
from server.review_routes import _apply_delivery_event

REMOVED = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(days=2)
SIGNED_UP = REMOVED - timedelta(days=95)
EXPIRED = {"reason": "old", "severity": "permanent", "code": 602}


def _load_script():
    from scripts import restore_expired_bounces

    return restore_expired_bounces


class _FakeMailgun:
    def __init__(self, ok=True):
        self.ok = ok
        self.cleared = []

    async def delete_suppressions(self, address, *, kinds=("bounces", "complaints")):
        self.cleared.append(address)
        self.kinds = kinds
        return self.ok


async def _removed(session, email, *, meta=EXPIRED, at=REMOVED, list_key=SubscriberList.DIGEST,
                   token=None, sent_at=None, signup_meta=None):
    """A reader as the old handler left them: unsubscribed, with the bounce."""
    sub = Subscriber(
        email=email, email_normalized=email.lower(), status=SubscriberStatus.UNSUBSCRIBED,
        list_key=list_key, confirmed_at=SIGNED_UP, created_at=SIGNED_UP,
        unsubscribed_at=at, confirm_token=token, confirm_sent_at=sent_at,
    )
    session.add(sub)
    await session.flush()
    session.add_all([
        SubscriberEvent(subscriber_id=sub.id, event=SubscriberEventType.SUBSCRIBED,
                        source="web", meta=signup_meta or {}, created_at=SIGNED_UP),
        SubscriberEvent(subscriber_id=sub.id, event=SubscriberEventType.BOUNCED, source="mailgun",
                        meta={**meta, "lists": [str(list_key)]}, created_at=at),
    ])
    await session.flush()
    return sub


async def _events(session, sub_id):
    """By id: a restore that changes nothing rolls back, which expires ``sub``."""
    return (await session.execute(
        select(SubscriberEvent).where(SubscriberEvent.subscriber_id == sub_id)
        .order_by(SubscriberEvent.created_at)
    )).scalars().all()


async def test_survey_lists_only_expiries_that_are_still_the_last_word(session):
    script = _load_script()
    by_code = await _removed(session, "a@hotmail.com", meta={"severity": "permanent", "code": 602})
    by_reason = await _removed(session, "b@x.com", meta={"severity": "permanent", "reason": "old"})
    await _removed(session, "refused@x.com", meta={"reason": "generic", "code": 550})
    await _removed(session, "run@x.com", meta={**EXPIRED, "expired_days": 5})
    # Came back by themselves through the confirm link.
    back = await _removed(session, "back@x.com")
    back.status = SubscriberStatus.ACTIVE
    session.add(SubscriberEvent(subscriber_id=back.id, event=SubscriberEventType.RESUBSCRIBED,
                                source="email-confirm", created_at=REMOVED + timedelta(hours=1)))
    # Came back, then left by themselves: unsubscribed again, but by choice.
    left = await _removed(session, "left@x.com")
    session.add_all([
        SubscriberEvent(subscriber_id=left.id, event=SubscriberEventType.RESUBSCRIBED,
                        source="email-confirm", created_at=REMOVED + timedelta(hours=1)),
        SubscriberEvent(subscriber_id=left.id, event=SubscriberEventType.UNSUBSCRIBED,
                        source="web", created_at=REMOVED + timedelta(hours=2)),
    ])
    # An expiry long ago, then a real refusal: the newest bounce decides.
    refused_later = await _removed(session, "later@x.com", at=REMOVED - timedelta(days=30))
    session.add(SubscriberEvent(subscriber_id=refused_later.id, event=SubscriberEventType.BOUNCED,
                                source="mailgun", meta={"code": 550}, created_at=REMOVED))
    await session.flush()

    rows = await script.survey(session)
    assert {r.email_normalized: r.state for r in rows} == {
        "a@hotmail.com": script.TO_RESTORE, "b@x.com": script.TO_RESTORE,
        "back@x.com": script.ACTIVE_AGAIN, "left@x.com": script.CHANGED,
    }
    assert [r.sub_ids for r in rows if r.state == script.TO_RESTORE] == [[by_code.id], [by_reason.id]]

    text = script.report(rows)
    assert "@" not in text and "x.com" not in text  # ids and domain buckets only
    assert "hotmail.com" in text and "95d" in text
    assert "2 to restore, 1 active again, 1 changed since, 0 reconfirmation lapsed" in text

    assert await script.survey(session, since=REMOVED + timedelta(days=1)) == []


async def test_restore_reactivates_keeps_tenure_and_records_one_event(session, monkeypatch):
    script = _load_script()
    fake = _FakeMailgun()
    monkeypatch.setattr(script, "_mailgun", lambda: fake)
    sub = await _removed(
        session, "Reader@Hotmail.com",
        signup_meta={"utm": {"utm_source": "linkedin"}, "referrer": "https://news.integuide.com/"},
    )
    sub_id = sub.id
    await session.commit()

    [row] = await script.survey(session)
    assert await script.restore(session, row) == (True, True)

    await session.refresh(sub)
    assert sub.status == SubscriberStatus.ACTIVE and sub.unsubscribed_at is None
    assert sub.confirmed_at.replace(tzinfo=timezone.utc) == SIGNED_UP  # tenure is theirs
    assert fake.cleared == ["Reader@Hotmail.com"]
    # A complaint filed after the removal left no event; it is never lifted.
    assert fake.kinds == ("bounces",)
    events = await _events(session, sub_id)
    assert [e.event for e in events] == ["subscribed", "bounced", "resubscribed"]
    restored = events[-1]
    assert restored.source == script.RESTORE_SOURCE
    assert restored.meta["restored_bounce"] == str(events[1].id)
    assert restored.meta["lists"] == ["digest"]
    # The churn report reads attribution from the newest signup event.
    assert restored.meta["utm"] == {"utm_source": "linkedin"}
    assert restored.meta["referrer"] == "https://news.integuide.com/"

    # The same command afterwards is the check, and a second run changes nothing.
    [again] = await script.survey(session)
    assert again.state == script.ACTIVE_AGAIN
    assert await script.restore(session, again) == (False, True)
    assert len(await _events(session, sub_id)) == 3


async def test_a_restored_reader_starts_a_fresh_expiry_count(session, monkeypatch):
    """The webhook counts expired days back to the address's last other event,
    so the restore is where the count restarts: the next expiry keeps them."""
    script = _load_script()
    monkeypatch.setattr(script, "_mailgun", _FakeMailgun)
    sub = await _removed(session, "a@x.com")
    await session.commit()
    [row] = await script.survey(session)
    await script.restore(session, row)

    await _apply_delivery_event(session, event="failed", severity="permanent", reason="old",
                                recipient="a@x.com", smtp_status={"code": 602})
    await session.commit()
    await session.refresh(sub)
    assert sub.status == SubscriberStatus.ACTIVE
    assert [e.event for e in await _events(session, sub.id)][-1] == "delivery_expired"


async def test_restore_covers_the_lists_the_bounce_removed_and_no_other(session, monkeypatch):
    script = _load_script()
    monkeypatch.setattr(script, "_mailgun", _FakeMailgun)
    digest = await _removed(session, "a@x.com")
    bounce = (await _events(session, digest.id))[1]
    bounce.meta = {**EXPIRED, "lists": ["digest", "raw"]}
    raw = Subscriber(email="a@x.com", email_normalized="a@x.com", list_key=SubscriberList.RAW,
                     status=SubscriberStatus.UNSUBSCRIBED, unsubscribed_at=REMOVED,
                     confirmed_at=SIGNED_UP, created_at=SIGNED_UP)
    # Another address: on the raw list too, but it had left before its bounce.
    other = await _removed(session, "b@x.com")
    gone = Subscriber(email="b@x.com", email_normalized="b@x.com", list_key=SubscriberList.RAW,
                      status=SubscriberStatus.UNSUBSCRIBED, confirmed_at=SIGNED_UP,
                      unsubscribed_at=REMOVED - timedelta(days=10), created_at=SIGNED_UP)
    session.add_all([raw, gone])
    await session.commit()

    rows = await script.survey(session)
    assert [r.lists for r in rows] == [["digest", "raw"], ["digest"]]
    for row in rows:
        assert (await script.restore(session, row))[0]

    for s in (digest, raw, other, gone):
        await session.refresh(s)
    assert [s.status for s in (digest, raw, other)] == [SubscriberStatus.ACTIVE] * 3
    assert gone.status == SubscriberStatus.UNSUBSCRIBED
    # One event per address, as the webhook counted one departure.
    resubscribed = (await session.execute(select(SubscriberEvent).where(
        SubscriberEvent.event == SubscriberEventType.RESUBSCRIBED))).scalars().all()
    assert sorted(e.subscriber_id for e in resubscribed) == sorted([digest.id, other.id])


async def test_restore_keeps_a_pending_reconfirmation_and_spends_a_return_link(session, monkeypatch):
    script = _load_script()
    monkeypatch.setattr(script, "_mailgun", _FakeMailgun)
    asked = REMOVED - timedelta(days=2)
    # Asked to reconfirm two days before the removal: still to answer.
    pending = await _removed(session, "a@x.com", token="reconfirm", sent_at=asked)
    # Asked to come back after it (a confirm-to-return link, not yet clicked).
    returning = await _removed(session, "b@x.com", token="return",
                               sent_at=REMOVED + timedelta(hours=3))
    await session.commit()

    rows = await script.survey(session)
    assert rows[0].reconfirm_lapses == reconfirm.deadline(asked)
    assert "reconfirmation pending, lapses" in script.report(rows)
    for row in rows:
        assert (await script.restore(session, row))[0]

    await session.refresh(pending)
    await session.refresh(returning)
    assert reconfirm.is_pending(pending) and pending.confirm_token == "reconfirm"
    assert pending.confirm_sent_at.replace(tzinfo=timezone.utc) == asked  # its deadline stands
    # Left in place it would read as a reconfirmation and the sweep would
    # unsubscribe a reader who had asked to return.
    assert returning.status == SubscriberStatus.ACTIVE
    assert returning.confirm_token is None and returning.confirm_sent_at is None


async def test_restore_leaves_a_reader_who_came_back_since_the_survey(session, monkeypatch):
    script = _load_script()
    fake = _FakeMailgun()
    monkeypatch.setattr(script, "_mailgun", lambda: fake)
    sub = await _removed(session, "a@x.com")
    sub_id = sub.id
    await session.commit()
    [row] = await script.survey(session)

    sub.status = SubscriberStatus.ACTIVE
    session.add(SubscriberEvent(subscriber_id=sub.id, event=SubscriberEventType.RESUBSCRIBED,
                                source="email-confirm", created_at=REMOVED + timedelta(hours=1)))
    await session.commit()

    assert await script.restore(session, row) == (False, True)
    assert [e.source for e in await _events(session, sub_id)][-1] == "email-confirm"
    assert fake.cleared == []


async def test_restore_rechecks_the_row_itself_not_the_surveys_copy(session, monkeypatch):
    """A status that changed with no event (written past the survey's loaded
    objects) is read fresh under the lock, and the reader is left alone."""
    script = _load_script()
    monkeypatch.setattr(script, "_mailgun", _FakeMailgun)
    sub = await _removed(session, "a@x.com")
    sub_id = sub.id
    await session.commit()
    [row] = await script.survey(session)

    await session.execute(
        update(Subscriber).where(Subscriber.id == sub_id)
        .values(status=SubscriberStatus.ACTIVE)
        .execution_options(synchronize_session=False)
    )
    assert sub.status == SubscriberStatus.UNSUBSCRIBED  # the loaded copy is stale

    assert await script.restore(session, row) == (False, True)
    assert len(await _events(session, sub_id)) == 2


async def test_a_reconfirmation_that_lapsed_while_removed_is_not_restored(session, monkeypatch):
    """Restored, the next sweep would unsubscribe them again for not clicking."""
    script = _load_script()
    monkeypatch.setattr(script, "_mailgun", _FakeMailgun)
    asked = REMOVED - timedelta(days=30)
    await _removed(session, "a@x.com", token="reconfirm", sent_at=asked)
    await session.commit()

    [row] = await script.survey(session)
    assert row.state == script.LAPSED
    text = script.report([row])
    assert "reconfirmation lapsed (" in text
    assert "0 to restore, 0 active again, 0 changed since, 1 reconfirmation lapsed" in text
    # The same row surveyed before its deadline was one to restore.
    [early] = await script.survey(session, now=reconfirm.deadline(asked) - timedelta(seconds=1))
    assert early.state == script.TO_RESTORE


async def test_a_failed_mailgun_clear_still_restores_and_is_reported(session, monkeypatch):
    script = _load_script()
    monkeypatch.setattr(script, "_mailgun", lambda: _FakeMailgun(ok=False))
    sub = await _removed(session, "a@x.com")
    await session.commit()
    [row] = await script.survey(session)

    assert await script.restore(session, row) == (True, False)
    await session.refresh(sub)
    assert sub.status == SubscriberStatus.ACTIVE


def test_apply_needs_the_count_the_report_showed():
    script = _load_script()
    assert "--expect" in script.apply_refusal(3, None)
    assert "does not match" in script.apply_refusal(3, 2)
    assert script.apply_refusal(3, 3) is None
