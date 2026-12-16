"""Inbound-mail lifecycle fixes from the 2026-11-07 state-machine audit.

ISSUE-10 (a Mailgun redelivery stored a review reply twice) and the ISSUE-5
residual (a reply whose webhook read IN_REVIEW, then committed after finalize
committed SENT and ran its late count, was swallowed). The webhook now keys a
redelivery on the mail's Message-Id and runs the late-reply check after its
own commit, as a BackgroundTask. All offline: SQLite + a captured Mailgun.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import time
from datetime import date

import pytest
from sqlalchemy.exc import IntegrityError

from ai_news import config
from ai_news.models import Issue, IssueStatus, ReviewComment
from ai_news.pipeline import review


def _signed() -> dict:
    ts, tok = str(int(time.time())), "abc"
    sig = hmac.new(b"secret", f"{ts}{tok}".encode(), hashlib.sha256).hexdigest()
    return {"timestamp": ts, "token": tok, "signature": sig}


def _db(client) -> str:
    from ai_news import db

    return db.get_engine().url.database


def _insert_issue(client, status: str, token: str = "tok-live") -> None:
    # 32-hex: how SQLAlchemy's Uuid type stores an id on SQLite, so the
    # comment's issue_id joins back to this row.
    con = sqlite3.connect(_db(client))
    con.execute(
        "INSERT INTO issues (id, run_date, status, subject, item_count, "
        "recipient_count, review_token, created_at) VALUES "
        f"('{'4' * 32}', '2026-09-10', '{status}', 'S', 1, "
        f"0, '{token}', '2026-09-10 00:00:00')"
    )
    con.commit()
    con.close()


def _rows(client, sql: str):
    con = sqlite3.connect(_db(client))
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _capture_mailgun(monkeypatch) -> list[dict]:
    from integuide.email import MailgunClient

    sent: list[dict] = []

    async def fake_send(self, to, subject, text, html=None, reply_to=None, headers=None):
        sent.append({"to": to, "subject": subject, "text": text})
        return {"id": "fake"}

    monkeypatch.setattr(MailgunClient, "send", fake_send)
    return sent


def _reply(message_id: str | None = "<abc123@mail.example.test>", body="drop item 2") -> dict:
    headers = [["X-Mailgun-Spf", "Pass"]]
    if message_id is not None:
        headers.append(["Message-Id", message_id])
    return {
        **_signed(),
        "subject": "Re: [AI News review] preview [ai-news#tok-live]",
        "sender": "rev@example.test",
        "body-plain": body,
        "message-headers": json.dumps(headers),
    }


@pytest.fixture
def mailgun_on(monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    return _capture_mailgun(monkeypatch)


# --- ISSUE-10: a redelivery is a no-op ----------------------------------------


def test_redelivered_reply_is_stored_once(client, mailgun_on):
    """The same mail posted twice (Mailgun retries after a timeout) leaves one
    comment, so finalize's grace isn't re-anchored on the copy."""
    _insert_issue(client, "in_review")
    for _ in range(2):
        r = client.post("/webhooks/inbound", data=_reply())
        assert r.status_code == 200 and r.json() == {"ok": True}
    rows = _rows(client, "SELECT message_id, body FROM review_comments")
    assert rows == [("<abc123@mail.example.test>", "drop item 2")]
    assert _rows(client, "SELECT count(*) FROM contact_messages") == [(0,)]


def test_redelivered_late_reply_sends_one_notice(client, mailgun_on):
    """A redelivered reply to a SENT issue: one comment, one "NOT applied"."""
    _insert_issue(client, "sent")
    for _ in range(2):
        assert client.post("/webhooks/inbound", data=_reply()).status_code == 200
    assert _rows(client, "SELECT count(*) FROM review_comments") == [(1,)]
    notices = [m for m in mailgun_on if "NOT applied" in m["subject"]]
    assert len(notices) == 1 and notices[0]["to"] == "rev@example.test"


def test_reply_without_a_message_id_is_still_recorded(client, mailgun_on):
    """No Message-Id: stored with NULL, as before (and so not deduplicated)."""
    _insert_issue(client, "in_review")
    assert client.post("/webhooks/inbound", data=_reply(message_id=None)).status_code == 200
    assert _rows(client, "SELECT message_id FROM review_comments") == [(None,)]


def test_retro_redelivery_is_stored_once(client, mailgun_on):
    _insert_issue(client, "sent", token="tok-retro")
    data = {**_reply(), "subject": "Re: Editor's note [ai-retro#tok-retro]"}
    for _ in range(2):
        assert client.post("/webhooks/inbound", data=data).status_code == 200
    assert _rows(client, "SELECT kind, processed FROM review_comments") == [("retro", 1)]
    assert not [m for m in mailgun_on if "NOT applied" in m["subject"]]


def test_message_id_parsing():
    from server.review_routes import _message_id

    assert _message_id({"message-headers": json.dumps([["message-ID", " <a@b> "]])}) == "<a@b>"
    # The per-header form field is the fallback when the JSON lacks it.
    assert _message_id({"Message-Id": "<c@d>"}) == "<c@d>"
    assert _message_id({"message-headers": "not json"}) is None
    assert _message_id({}) is None
    assert len(_message_id({"Message-Id": "x" * 2000})) == 998  # the column


async def test_the_unique_index_backstops_two_copies_in_flight(session):
    """Two copies racing past the route's check: the second's write fails
    (a 500, which Mailgun redelivers into the check), never a second row."""
    issue = Issue(run_date=date(2026, 9, 10), status=IssueStatus.IN_REVIEW,
                  subject="S", review_token="tok")
    session.add(issue)
    await session.flush()
    first = await review.record_reply(
        session, token="tok", sender=None, body="x", message_id="<m@x>"
    )
    assert first.message_id == "<m@x>"
    with pytest.raises(IntegrityError):
        await review.record_reply(
            session, token="tok", sender=None, body="x", message_id="<m@x>"
        )


# --- ISSUE-5 residual: the reply that races the send is told ------------------


def test_reply_that_commits_after_the_send_gets_the_late_notice(client, mailgun_on, monkeypatch):
    """The swallowed window: the webhook reads the issue IN_REVIEW, finalize
    commits SENT and runs its post-send count (which can't see the reply yet),
    then the webhook commits. Modelled by turning the issue SENT inside the
    webhook's own transaction after record_reply read it. The post-commit
    check sees SENT and tells the reviewer; before, nothing did."""
    _insert_issue(client, "in_review")
    real = review.record_reply

    async def racing(session, **kw):
        comment = await real(session, **kw)
        issue = await session.get(Issue, comment.issue_id)
        issue.status = IssueStatus.SENT  # finalize won the race
        return comment

    monkeypatch.setattr("server.review_routes.record_reply", racing)
    assert client.post("/webhooks/inbound", data=_reply()).status_code == 200
    assert [m for m in mailgun_on if "NOT applied" in m["subject"]]


def test_reply_to_an_issue_still_in_review_gets_no_notice(client, mailgun_on):
    _insert_issue(client, "in_review")
    assert client.post("/webhooks/inbound", data=_reply()).status_code == 200
    assert not [m for m in mailgun_on if "NOT applied" in m["subject"]]


async def test_post_commit_check_skips_an_applied_reply(session):
    """A reply finalize already applied (processed) is never "NOT applied"."""
    issue = Issue(run_date=date(2026, 9, 10), status=IssueStatus.SENT, subject="S")
    session.add(issue)
    await session.flush()
    c = ReviewComment(issue_id=issue.id, body="x", processed=True)
    session.add(c)
    await session.flush()
    assert not await review.notify_if_reply_unapplied(session, c.id)
    assert not await review.notify_if_reply_unapplied(session, None)


# --- SUB-10: refused mail on our own channels is never silent ------------------


def _refusals(sent) -> list[dict]:
    return [m for m in sent if "NOT acted on" in m["subject"] or "NOT acted on" in m["text"]]


def test_contact_form_cannot_store_a_webhook_kind(client):
    from tests.test_contact_antispam import aged_token

    for kind in ("tip", "reply", "source_suggestion", "whatever"):
        r = client.post("/contact", json={"body": f"hi {kind}", "kind": kind,
                                          "form_ts": aged_token()})
        assert r.json()["ok"] is True
    kinds = dict(_rows(client, "SELECT body, kind FROM contact_messages"))
    assert kinds == {"hi tip": "contact", "hi reply": "contact",
                     "hi source_suggestion": "source_suggestion", "hi whatever": "contact"}


def test_a_spf_refused_review_reply_from_the_reviewer_is_reported(client, mailgun_on):
    _insert_issue(client, "in_review")
    data = {**_reply(), "subject": "Re: preview (subject mangled, no tag)",
            "message-headers": json.dumps([["X-Mailgun-Spf", "Fail"]])}
    assert client.post("/webhooks/inbound", data=data).status_code == 200
    assert _rows(client, "SELECT count(*) FROM review_comments") == [(0,)]
    (notice,) = _refusals(mailgun_on)
    assert notice["to"] == "rev@example.test" and "SPF check was 'fail'" in notice["text"]


def test_stranger_mail_kept_as_contact_sends_no_notice(client, mailgun_on):
    data = {**_reply(), "sender": "someone@else.example", "subject": "hello"}
    assert client.post("/webhooks/inbound", data=data).status_code == 200
    assert _rows(client, "SELECT count(*) FROM contact_messages") == [(1,)]
    assert _refusals(mailgun_on) == []


def test_a_retro_reply_with_an_unknown_tag_is_reported(client, mailgun_on):
    data = {**_reply(), "subject": "Re: Editor's note [ai-retro#nope]"}
    assert client.post("/webhooks/inbound", data=data).status_code == 200
    (notice,) = _refusals(mailgun_on)
    assert "weekly retro" in notice["text"]


def test_a_spf_refused_approval_reply_is_acked(client, mailgun_on):
    data = {**_reply(), "subject": "Re: notes [ai-notes#tok-n]",
            "message-headers": json.dumps([["X-Mailgun-Spf", "SoftFail"]])}
    assert client.post("/webhooks/inbound", data=data).status_code == 200
    (ack,) = _refusals(mailgun_on)
    assert ack["to"] == "rev@example.test" and "SPF check was 'softfail'" in ack["text"]
    assert "Author thank-you notes" in ack["subject"]  # threads with the outcome acks


async def test_approval_refusals_are_acked(session, monkeypatch):
    from tests.test_author_notes import _FakeMailgun, _pending_batch

    from ai_news.pipeline import author_notes

    notes = await _pending_batch(session, monkeypatch, 1)
    for token, sender, why in (
        (notes[0].approval_token, "stranger@evil.example", "an address other than this one"),
        ("no-such-batch", "rev@example.com", "matches no batch"),
    ):
        ack = _FakeMailgun()
        out = await author_notes.apply_author_note_approval(
            session, token=token, sender=sender, body="send all",
            notes_client=_FakeMailgun(), ack_client=ack,
        )
        assert out is None  # still kept as a contact message by the caller
        assert len(ack.sent) == 1 and why in ack.sent[0]["text"]
        assert "NOT acted on" in ack.sent[0]["text"]
    # A stranger with a token that is none of ours gets no notice: random mail
    # carrying the marker can't make us email the maintainer at will.
    ack = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token="made-up", sender="stranger@evil.example", body="send all",
        notes_client=_FakeMailgun(), ack_client=ack,
    )
    assert out is None and ack.sent == []


def _tip(sender: str, spf: str) -> dict:
    return {**_signed(), "subject": "Fwd: a link", "sender": sender, "from": sender,
            "body-plain": "https://example.org/post",
            "message-headers": json.dumps([["X-Mailgun-Spf", spf]])}


def test_a_refused_tip_from_the_maintainer_is_reported(client, mailgun_on, monkeypatch):
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.test"])
    assert client.post("/webhooks/tips", data=_tip("hunter@example.test", "SoftFail")).status_code == 200
    (notice,) = _refusals(mailgun_on)
    assert "tips" in notice["subject"] and "softfail" in notice["text"]
    assert _rows(client, "SELECT kind FROM contact_messages") == [("tip",)]
    # A stranger's mail to the tips address is kept with no notice.
    mailgun_on.clear()
    assert client.post("/webhooks/tips", data=_tip("spam@else.example", "Pass")).status_code == 200
    assert _refusals(mailgun_on) == []


# --- the refusal notices are capped: a spoofed From can't flood the reviewer ---


def test_spoofed_reviewer_mail_gets_a_capped_number_of_notices(client, mailgun_on, monkeypatch, caplog):
    """The notice is sent on the From address, and anyone can write the
    reviewer's (Mailgun signs the spoofed mail like any other): each channel
    announces three refusals an hour and keeps the rest quietly. One channel's
    flood doesn't use up another's notices (review of #939)."""
    from server import review_routes

    spoofed = {**_reply(), "subject": "hello (no tag)",
               "message-headers": json.dumps([["X-Mailgun-Spf", "Fail"]])}
    with caplog.at_level("WARNING", logger="server.review_routes"):
        for _ in range(5):
            assert client.post("/webhooks/inbound", data=spoofed).status_code == 200
    notices = _refusals(mailgun_on)
    assert len(notices) == review_routes._REFUSAL_NOTICE_MAX_PER_HOUR == 3
    assert all("At most 3 of these notices" in n["text"] for n in notices)
    assert _rows(client, "SELECT count(*) FROM contact_messages") == [(5,)]  # every mail is kept
    assert sum("notice to the reviewer withheld" in r.getMessage() for r in caplog.records) == 2

    # The other channels still announce theirs.
    mailgun_on.clear()
    retro = {**_reply(), "subject": "Re: Editor's note [ai-retro#nope]"}
    assert client.post("/webhooks/inbound", data=retro).status_code == 200
    monkeypatch.setattr(config, "TIPS_ALLOWED_SENDERS", ["hunter@example.test"])
    assert client.post("/webhooks/tips", data=_tip("hunter@example.test", "Fail")).status_code == 200
    assert len(_refusals(mailgun_on)) == 2

    # An hour later the review channel announces again.
    mailgun_on.clear()
    review_routes._refusal_notice_limiter._hits["review"].clear()
    assert client.post("/webhooks/inbound", data=spoofed).status_code == 200
    assert len(_refusals(mailgun_on)) == 1


def test_spoofed_approval_replies_get_a_capped_number_of_acks(client, mailgun_on):
    """A spoofed approval reply needs no real token to reach the SPF refusal,
    so its ack is capped the same way."""
    data = {**_reply(), "subject": "Re: notes [ai-notes#made-up]",
            "message-headers": json.dumps([["X-Mailgun-Spf", "SoftFail"]])}
    for _ in range(5):
        assert client.post("/webhooks/inbound", data=data).status_code == 200
    assert len(_refusals(mailgun_on)) == 3
    assert _rows(client, "SELECT count(*) FROM contact_messages") == [(5,)]


def test_a_refusal_with_no_review_email_uses_none_of_the_hours_notices(client, mailgun_on, monkeypatch):
    from server import review_routes

    monkeypatch.setattr(config, "REVIEW_EMAIL", None)
    import asyncio

    asyncio.run(review_routes._notify_refused_reply("review", "why", "retry"))
    assert "review" not in review_routes._refusal_notice_limiter._hits
