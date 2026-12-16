"""Tests for the author thank-you notes (approval-gated outreach).

Covers the note template, the propose step's recipient guards (published
address only, role-inbox blocklist, cooldown, per-item uniqueness, daily cap),
the approval-reply parser, the approval flow (send / decline / expire /
unparseable → nothing), the inbound-webhook routing by the ai-notes token, the
finalize hook, and the delivery-event stamping. All sends go through fake
Mailgun clients so the suite stays offline.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time

import pytest
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

from sqlalchemy import select

from ai_news import config
from ai_news.llm.provider import AuthorContact, StubProvider
from ai_news.models import (
    AuthorNote,
    AuthorNoteStatus,
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    Subscriber,
    SubscriberList,
    SubscriberStatus,
)
from ai_news.pipeline import author_notes


class _FakeMailgun:
    def __init__(self, fail: bool = False):
        self.sent: list[dict] = []
        self.fail = fail

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        if self.fail:
            return None  # MailgunClient's refusal signal (revoked key, 4xx/5xx)
        self.sent.append({"to": to, "subject": subject, "text": text,
                          "html": html, "reply_to": reply_to})
        return {"id": "fake"}


class _Discovery(StubProvider):
    """A provider whose contact discovery returns a preset list."""

    def __init__(self, contacts):
        self.contacts = contacts
        self.calls: list[list[dict]] = []

    async def discover_author_contacts(self, items):
        self.calls.append(items)
        return self.contacts


def _enable(monkeypatch, **overrides):
    monkeypatch.setattr(config, "AUTHOR_NOTES_ENABLED", True)
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.com")
    for k, v in overrides.items():
        monkeypatch.setattr(config, k, v)


async def _sent_issue(session, n=2, *, authors=None, status=IssueStatus.SENT):
    issue = Issue(run_date=date(2026, 8, 22), status=status,
                  subject="Digest: test", item_count=n)
    session.add(issue)
    await session.flush()
    items = []
    for i in range(n):
        it = Item(
            url=f"http://e/{i}", title=f"Story {i}", blurb=f"Why it matters {i}.",
            author=(authors[i] if authors else f"Author {i}"),
            relevance_score=90, status=ItemStatus.INCLUDED,
            issue_id=issue.id, position=i, categories={},
        )
        session.add(it)
        items.append(it)
    await session.flush()
    return issue, items


# --- the note template --------------------------------------------------------


async def test_build_note_template(session):
    issue, items = await _sent_issue(session, 1, authors=["Jane Doe"])
    subject, body, html = author_notes.build_note(items[0], issue, "Jane")
    assert "Story 0" in subject and "Integuide AI News" in subject
    assert body.startswith("Hi Jane,")
    assert f"/archive/{issue.id}" in body
    # 2026-08-24 reviewer ask: the author's own article is linked directly.
    assert "http://e/0" in body
    assert '"Why it matters 0."' in body  # the blurb, quoted back
    assert "automated note" in body  # honest about what it is
    assert "won't hear from us again" in body
    # ...and the HTML part carries both links as real hyperlinks.
    assert '<a href="http://e/0"' in html
    assert f'<a href="{config.APP_BASE_URL}/archive/{issue.id}"' in html
    assert "Why it matters 0." in html and "automated note" in html


async def test_build_note_without_name_or_blurb(session):
    issue, items = await _sent_issue(session, 1)
    items[0].blurb = None
    subject, body, html = author_notes.build_note(items[0], issue, "")
    assert body.startswith("Hi,")
    assert "introduced with this blurb" not in body
    assert "introduced with this blurb" not in html


async def test_build_note_html_escapes_and_allowlists(session):
    """Title/blurb are third-party text and the article URL is stored
    unvalidated: the HTML part escapes them and never hrefs a non-http(s)
    scheme (the text part still prints the URL verbatim — no href there)."""
    issue, items = await _sent_issue(session, 1)
    items[0].title = 'Bold <b>claim</b> & "quotes"'
    items[0].url = "javascript:alert(1)"
    items[0].blurb = "A <script> in the blurb"
    _, body, html = author_notes.build_note(items[0], issue, "<Jane>")
    assert "<b>" not in html and "&lt;b&gt;claim&lt;/b&gt;" in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "Hi &lt;Jane&gt;," in html
    assert 'href="javascript:' not in html
    assert "javascript:alert(1)" in body  # text part: honest, not a link
    # The edition link is ours and still present.
    assert f"/archive/{issue.id}" in html


# --- recipient guards ---------------------------------------------------------


def test_reject_reason_role_and_invalid():
    assert author_notes._reject_reason("press@example.com")
    assert author_notes._reject_reason("noreply@example.com")
    assert author_notes._reject_reason("not-an-email")
    assert author_notes._reject_reason("jane.doe@example.org") is None


# --- propose step -------------------------------------------------------------


async def test_propose_disabled_is_noop(session, monkeypatch):
    monkeypatch.setattr(config, "AUTHOR_NOTES_ENABLED", False)
    issue, _ = await _sent_issue(session)
    out = await author_notes.propose_author_notes(
        session, issue, _Discovery([]), client=_FakeMailgun()
    )
    assert out == {"drafted": 0, "skipped": []}


async def test_propose_drafts_and_emails_approval(session, monkeypatch):
    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 3, authors=["Jane Doe", "Bob", None])
    provider = _Discovery([
        AuthorContact(item_id=str(items[0].id), email="Jane@Example.org",
                      author_name="Jane", found_at="listed on the arXiv PDF"),
        AuthorContact(item_id=str(items[1].id), email="press@corp.com",
                      author_name="Bob", found_at="newsroom page"),
    ])
    fake = _FakeMailgun()
    out = await author_notes.propose_author_notes(session, issue, provider, client=fake)
    assert out["drafted"] == 1
    # Only bylined items go to discovery (item 3 has no author) — one call
    # PER STORY (2026-08-25), so each call carries exactly one item.
    assert [[i["item_id"] for i in call] for call in provider.calls] == [
        [str(items[0].id)], [str(items[1].id)]
    ]

    notes = (await session.execute(select(AuthorNote))).scalars().all()
    assert len(notes) == 1
    note = notes[0]
    assert note.status == AuthorNoteStatus.PENDING
    assert note.recipient_email == "jane@example.org"  # stored lowercased
    assert note.position == 1

    assert len(fake.sent) == 1
    mail = fake.sent[0]
    assert mail["to"] == "rev@example.com"
    assert f"ai-notes#{note.approval_token}" in mail["subject"]
    assert "jane@example.org" in mail["text"]
    assert "listed on the arXiv PDF" in mail["text"]
    assert "nothing sends without your approval" in mail["text"].lower()
    # The role-inbox skip is explained to the reviewer.
    assert "shared/role inbox" in mail["text"]


async def test_propose_respects_cooldown_cap_and_uniqueness(session, monkeypatch):
    _enable(monkeypatch, AUTHOR_NOTES_MAX_PER_DAY=1)
    issue, items = await _sent_issue(session, 3)
    # Item 0's author was thanked recently → cooldown skip.
    session.add(AuthorNote(
        item_id=items[0].id, position=1, recipient_email="a0@example.org",
        subject="s", body="b", status=AuthorNoteStatus.SENT, approval_token="old",
        created_at=datetime.now(timezone.utc) - timedelta(days=2),
    ))
    await session.flush()
    provider = _Discovery([
        AuthorContact(item_id=str(items[0].id), email="a0@example.org"),
        AuthorContact(item_id=str(items[1].id), email="a1@example.org"),
        AuthorContact(item_id=str(items[2].id), email="a2@example.org"),
    ])
    fake = _FakeMailgun()
    out = await author_notes.propose_author_notes(session, issue, provider, client=fake)
    # Item 0 skipped: it already HAS a note row (unique per item) — it never
    # even reaches discovery-result handling.
    assert [[i["item_id"] for i in call] for call in provider.calls] == [
        [str(items[1].id)], [str(items[2].id)]
    ]
    # Cap of 1: item 1 drafted, item 2 skipped over the cap.
    assert out["drafted"] == 1
    assert any("cap" in r for r in out["skipped"])


async def test_propose_one_note_per_coauthor(session, monkeypatch):
    """2026-08-24 reviewer ask: every co-author with a published address gets
    their own note — capped per story, each guarded like a lone recipient."""
    _enable(monkeypatch, AUTHOR_NOTES_MAX_PER_ITEM=2)
    issue, items = await _sent_issue(session, 2, authors=["A, B, C et al.", "Solo"])
    iid = str(items[0].id)
    provider = _Discovery([
        AuthorContact(item_id=iid, email="a@ex.org", author_name="A"),
        AuthorContact(item_id=iid, email="a@ex.org", author_name="A again"),  # dup
        AuthorContact(item_id=iid, email="press@ex.org", author_name="Desk"),
        AuthorContact(item_id=iid, email="b@ex.org", author_name="B"),
        AuthorContact(item_id=iid, email="c@ex.org", author_name="C"),  # over cap
        AuthorContact(item_id=str(items[1].id), email="s@ex.org", author_name="S"),
    ])
    fake = _FakeMailgun()
    out = await author_notes.propose_author_notes(session, issue, provider, client=fake)
    assert out["drafted"] == 3
    notes = (
        await session.execute(select(AuthorNote).order_by(AuthorNote.position))
    ).scalars().all()
    assert [(n.recipient_email, n.author_name, n.position) for n in notes] == [
        ("a@ex.org", "A", 1), ("b@ex.org", "B", 2), ("s@ex.org", "S", 3),
    ]
    assert all(n.approval_token == notes[0].approval_token for n in notes)
    # Each co-author's note addresses THEM but links the same article.
    assert notes[0].body.startswith("Hi A,") and notes[1].body.startswith("Hi B,")
    assert "http://e/0" in notes[0].body and "http://e/0" in notes[1].body
    # Skips are explained per address in the approval email.
    text = fake.sent[0]["text"]
    assert "press@ex.org" in text and "shared/role inbox" in text
    assert "c@ex.org" in text and "per-story co-author cap" in text
    assert "hyperlinks" in text  # the reviewer is told about the HTML part


async def test_propose_never_redrafts_an_item_with_any_note(session, monkeypatch):
    """A re-proposed item (finalize retry) is skipped wholesale even when a
    co-author was skipped last time — never re-thank the ones already sent."""
    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 1)
    session.add(AuthorNote(
        item_id=items[0].id, position=1, recipient_email="a@ex.org",
        subject="s", body="b", status=AuthorNoteStatus.SENT, approval_token="old",
    ))
    await session.flush()
    provider = _Discovery([
        AuthorContact(item_id=str(items[0].id), email="b@ex.org", author_name="B"),
    ])
    out = await author_notes.propose_author_notes(
        session, issue, provider, client=_FakeMailgun()
    )
    assert out["drafted"] == 0 and provider.calls == []


async def test_propose_cooldown_blocks_same_recipient(session, monkeypatch):
    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 1)
    other = Item(url="http://e/old", title="Old", status=ItemStatus.INCLUDED,
                 categories={})
    session.add(other)
    await session.flush()
    session.add(AuthorNote(
        item_id=other.id, position=1, recipient_email="jane@example.org",
        subject="s", body="b", status=AuthorNoteStatus.SENT, approval_token="old",
        created_at=datetime.now(timezone.utc) - timedelta(days=2),
    ))
    await session.flush()
    provider = _Discovery([
        AuthorContact(item_id=str(items[0].id), email="jane@example.org"),
    ])
    out = await author_notes.propose_author_notes(
        session, issue, provider, client=_FakeMailgun()
    )
    assert out["drafted"] == 0
    assert any("already thanked" in r for r in out["skipped"])


async def test_propose_cooldown_keys_on_the_person_too(session, monkeypatch):
    """Retro 2026-09-25 / 10-03: the 09-25 batch thanked an author noted on
    09-11, at a second address from the same personal site. The cooldown keys
    on the folded author name as well as the address — and so does the
    in-batch guard; an old note outside the window, or another person, is
    unaffected."""
    _enable(monkeypatch, AUTHOR_NOTES_MAX_PER_ITEM=5)
    issue, items = await _sent_issue(session, 2)
    other = Item(url="http://e/old", title="Old", status=ItemStatus.INCLUDED,
                 categories={})
    session.add(other)
    await session.flush()
    now = datetime.now(timezone.utc)
    for email, name, age in (
        ("jane@uni.edu", "Dr. Jane Q. Doe", 14),  # inside the 30-day window
        ("old@ex.org", "Old Timer", 45),          # outside it
    ):
        session.add(AuthorNote(
            item_id=other.id, position=1, recipient_email=email,
            author_name=name, subject="s", body="b",
            status=AuthorNoteStatus.SENT, approval_token="old",
            created_at=now - timedelta(days=age),
        ))
    await session.flush()
    i0, i1 = str(items[0].id), str(items[1].id)
    provider = _Discovery([
        AuthorContact(item_id=i0, email="jane@janedoe.net", author_name="Jane Doe"),
        AuthorContact(item_id=i0, email="old.timer@ex.org", author_name="Old Timer"),
        AuthorContact(item_id=i0, email="raj@ex.org", author_name="Raj Patel"),
        # The same person again on the second story, at another address.
        AuthorContact(item_id=i1, email="r.patel@lab.org", author_name="Raj  Patel"),
    ])
    out = await author_notes.propose_author_notes(
        session, issue, provider, client=_FakeMailgun()
    )
    sent_to = sorted(
        n.recipient_email for n in (
            await session.execute(
                select(AuthorNote).where(AuthorNote.approval_token != "old")
            )
        ).scalars()
    )
    assert sent_to == ["old.timer@ex.org", "raj@ex.org"]
    assert out["drafted"] == 2
    assert any(
        "already thanked" in r and "another address" in r for r in out["skipped"]
    )
    assert any(
        "already gets a note in this batch (at another address)" in r
        for r in out["skipped"]
    )


def test_author_key_folds_one_person_to_one_key():
    k = author_notes.author_key
    assert k("Dr. Jane Q. Doe") == k("jane doe") == k("JANE DOE") == "jane doe"
    assert k("José Hernández-Orallo") == k("Jose Hernandez Orallo")
    assert k("Jane Doe") != k("John Doe")
    # A spacing vowel sign stays inside its word (#744 review: a \w split
    # broke Devanagari names into fragments).
    assert k("राहुल शर्मा") == k("Dr. राहुल शर्मा")
    assert len(k("राहुल शर्मा").split()) == 2
    assert k("") == k(None) == k(" . ") == ""


# --- the approval parser ------------------------------------------------------


def test_parse_approval_matrix():
    p = author_notes.parse_approval
    three = {1, 2, 3}
    assert p("send all", three) == {1, 2, 3}
    assert p("Yes please!", three) == {1, 2, 3}
    assert p("looks good", {1, 2}) == {1, 2}
    assert p("1 and 3", three) == {1, 3}
    assert p("all except 2", three) == {1, 3}
    assert p("don't send 2", three) == {1, 3}
    assert p("send 1 and 3, skip 2", three) == {1, 3}
    assert p("no", three) == set()
    assert p("don't send them", three) == set()
    assert p("hold off for now", three) == set()
    assert p("hmm, interesting batch", three) is None
    assert p("", three) is None
    # Out-of-range numbers are ignored, not misread.
    assert p("send 7", three) is None


def test_parse_approval_reads_the_maintainers_own_wording():
    """The fallback reads the approvals the maintainer actually sends (retros
    2026-09-11 / 10-02: the 09-05 "Sounds good, let's send!" read as no
    decision and both notes expired) — and a phone's typographic apostrophe
    never turns a refusal into a send ("don’t send them" used to match only
    "send them", i.e. approve-all)."""
    p = author_notes.parse_approval
    three = {1, 2, 3}
    for reply in (
        "Sounds good, let's send!", "Sounds good, let’s send it!",
        "Good to send!", "Thanks Claude, let's send them!", "Sounds good!",
    ):
        assert p(reply, three) == three, reply
    assert p("Sounds good, send 1 and 3", three) == {1, 3}
    assert p("sounds good but don’t send 2", three) == {1, 3}
    for refusal in (
        "don’t send them", "Let’s not send them", "won’t send these, thanks",
        "Let's not send these.",
        # #744 review: the same hole, other verbs.
        "can't send them yet", "cannot send these", "wouldn’t send them",
        "never send these",
    ):
        assert p(refusal, three) == set(), refusal
    assert p("I shouldn't send 2 — send the rest", three) == {1, 3}
    assert p("let’s not send 2, the others are fine", three) == {1, 3}


def test_parse_approval_decline_beats_bare_numbers():
    """PR #558 review finding 1: a decline word next to an incidental number
    must never read as an approval of that number — it is ambiguous, so the
    safe answer is no-decision (nothing sends, the ack asks again)."""
    p = author_notes.parse_approval
    three = {1, 2, 3}
    assert p("no, 2 of these aren't the real authors", three) is None
    assert p("the blurb on 2 is wrong, don't send that one", three) is None
    # ...but an explicit approval verb still wins over a decline elsewhere.
    assert p("yes to 1, no to 2", three) == {1}


def test_parse_approval_ignores_quoted_approval_email():
    """PR #558 review finding 1b: a client that quotes the approval email
    without ">"-prefixing leaves our own numbered draft list in the parsed
    body — everything from the email's own first line on must be ignored, or
    a bare "no" reads as "send all"."""
    p = author_notes.parse_approval
    quoted = (
        "no\n\n"
        "AUTHOR THANK-YOU NOTES — nothing sends without your approval.\n"
        "2 draft note(s) ... below.\n"
        "1. To: a@example.org\n"
        "2. To: b@example.org\n"
    )
    assert p(quoted, {1, 2}) == set()
    # Same body with an approval before the quote still approves.
    assert p("send 1\n\nAUTHOR THANK-YOU NOTES ...\n2. To: b@x.org", {1, 2}) == {1}


def test_parse_approval_resolves_against_actual_positions():
    """PR #558 review finding 2: after a partial send failure the remaining
    batch may be {2} alone — "send all" and "send 2" must both resolve to it,
    not to a re-based 1..n."""
    p = author_notes.parse_approval
    assert p("send all", {2}) == {2}
    assert p("send 2", {2}) == {2}
    assert p("2", {2}) == {2}
    assert p("send 1", {2}) is None  # names a note that no longer pends


# --- the approval flow --------------------------------------------------------


async def _pending_batch(session, monkeypatch, n=2):
    _enable(monkeypatch)
    issue, items = await _sent_issue(session, n)
    provider = _Discovery([
        AuthorContact(item_id=str(items[i].id), email=f"a{i}@example.org",
                      author_name=f"A{i}")
        for i in range(n)
    ])
    await author_notes.propose_author_notes(
        session, issue, provider, client=_FakeMailgun()
    )
    notes = (
        await session.execute(select(AuthorNote).order_by(AuthorNote.position))
    ).scalars().all()
    assert len(notes) == n
    return notes


async def test_approval_sends_subset_and_declines_rest(session, monkeypatch):
    monkeypatch.setattr(config, "AUTHOR_NOTES_REPLY_TO", "editor@example.com")
    notes = await _pending_batch(session, monkeypatch, 2)
    notes_client, ack_client = _FakeMailgun(), _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send 1", notes_client=notes_client, ack_client=ack_client,
    )
    assert out == {"sent": 1, "declined": 1, "failed": 0}
    assert notes[0].status == AuthorNoteStatus.SENT and notes[0].sent_at is not None
    assert notes[1].status == AuthorNoteStatus.DECLINED
    assert len(notes_client.sent) == 1
    mail = notes_client.sent[0]
    assert mail["to"] == "a0@example.org"
    assert mail["reply_to"] == "editor@example.com"
    assert "was featured" in mail["subject"]
    # Multipart: the stored HTML part rides along with the text.
    assert mail["html"] == notes[0].body_html and "<a href=" in mail["html"]
    # The maintainer's reply is kept on EVERY note of the batch (sent or
    # declined) — the weekly retro's feedback channel.
    assert notes[0].approval_reply == "send 1" and notes[1].approval_reply == "send 1"
    # The outcome ack closes the loop with the maintainer.
    assert ack_client.sent and "#1 to a0@example.org" in ack_client.sent[0]["text"]


async def test_approval_reply_is_kept_even_when_unparsed(session, monkeypatch):
    """The reply text is stamped before parsing and cut at the quoted
    approval email, so the retro sees the maintainer's words regardless of
    whether a verdict could be read."""
    notes = await _pending_batch(session, monkeypatch, 1)
    body = (
        "Hmm, next time link the article too.\n\nOn Mon wrote:\n"
        "AUTHOR THANK-YOU NOTES — nothing sends without your approval.\n1. To: x"
    )
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body=body, notes_client=_FakeMailgun(), ack_client=_FakeMailgun(),
    )
    assert out["unparsed"] is True
    # The attribution line above the quote is the client's, not the
    # maintainer's — it is cut along with the quoted email.
    assert notes[0].approval_reply == "Hmm, next time link the article too."
    # The follow-up verdict APPENDS — the feedback must survive it (the
    # designed-for sequence: comment → "reply again" ack → "send all").
    await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send all", notes_client=_FakeMailgun(), ack_client=_FakeMailgun(),
    )
    assert notes[0].status == AuthorNoteStatus.SENT
    assert notes[0].approval_reply.startswith("Hmm, next time link the article too.")
    assert notes[0].approval_reply.endswith("\n\n---\nsend all")
    # ...and a late reply to the decided batch is kept too.
    await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="Also: sign them from the editor.", notes_client=_FakeMailgun(),
        ack_client=_FakeMailgun(),
    )
    assert notes[0].approval_reply.endswith("---\nAlso: sign them from the editor.")


async def test_build_note_titleless_item_keeps_anchor_text(session):
    issue, items = await _sent_issue(session, 1)
    items[0].title = ""
    _, _, html = author_notes.build_note(items[0], issue, "J")
    assert '<a href="http://e/0" style="color:#0b57a4">your article</a>' in html


async def test_pre_0027_note_sends_text_only(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 1)
    notes[0].body_html = None
    await session.flush()
    notes_client = _FakeMailgun()
    await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send all", notes_client=notes_client, ack_client=_FakeMailgun(),
    )
    assert notes_client.sent[0]["html"] is None


async def test_unparseable_reply_sends_nothing(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 2)
    notes_client, ack_client = _FakeMailgun(), _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="thanks, nice work today!", notes_client=notes_client,
        ack_client=ack_client,
    )
    assert out["sent"] == 0 and out.get("unparsed")
    assert all(n.status == AuthorNoteStatus.PENDING for n in notes)
    assert notes_client.sent == []
    assert "couldn't read a clear decision" in ack_client.sent[0]["text"].lower()


async def test_expired_batch_never_sends(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 2)
    for n in notes:
        n.created_at = datetime.now(timezone.utc) - timedelta(
            hours=config.AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS + 1
        )
    await session.flush()
    notes_client, ack_client = _FakeMailgun(), _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send all", notes_client=notes_client, ack_client=ack_client,
    )
    assert out["expired"] == 2 and out["sent"] == 0
    assert all(n.status == AuthorNoteStatus.EXPIRED for n in notes)
    assert notes_client.sent == []


async def test_unknown_token_returns_none(session, monkeypatch):
    _enable(monkeypatch)
    out = await author_notes.apply_author_note_approval(
        session, token="nope", sender="rev@example.com", body="send all",
        notes_client=_FakeMailgun(), ack_client=_FakeMailgun(),
    )
    assert out is None


async def test_send_failure_keeps_note_pending(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 1)
    ack_client = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send all", notes_client=_FakeMailgun(fail=True),
        ack_client=ack_client,
    )
    assert out == {"sent": 0, "declined": 0, "failed": 1}
    assert notes[0].status == AuthorNoteStatus.PENDING  # a fresh reply retries
    assert "FAILED" in ack_client.sent[0]["text"]


async def test_retry_after_send_failure_at_higher_position(session, monkeypatch):
    """PR #558 review finding 2 end-to-end: 'send 2' fails at the wire → note
    2 stays PENDING while note 1 is declined; a follow-up 'send all' must
    retry exactly note 2 (the old count-based parse re-based it to 1 and the
    position check then silently DECLINED it)."""
    notes = await _pending_batch(session, monkeypatch, 2)
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send 2", notes_client=_FakeMailgun(fail=True),
        ack_client=_FakeMailgun(),
    )
    assert out == {"sent": 0, "declined": 1, "failed": 1}
    assert notes[0].status == AuthorNoteStatus.DECLINED
    assert notes[1].status == AuthorNoteStatus.PENDING
    notes_client = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send all", notes_client=notes_client, ack_client=_FakeMailgun(),
    )
    assert out == {"sent": 1, "declined": 0, "failed": 0}
    assert notes[1].status == AuthorNoteStatus.SENT
    assert notes_client.sent[0]["to"] == "a1@example.org"


async def test_wrong_sender_is_refused_even_with_token(session, monkeypatch):
    """Stricter than the review reply on purpose (PR #558 review): this
    channel mails third parties, so token AND reviewer From are required —
    a mismatched sender acts like an unmatched token (contact message)."""
    notes = await _pending_batch(session, monkeypatch, 1)
    notes_client = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="stranger@evil.com",
        body="send all", notes_client=notes_client, ack_client=_FakeMailgun(),
    )
    assert out is None
    assert notes[0].status == AuthorNoteStatus.PENDING
    assert notes_client.sent == []


async def test_reply_to_already_decided_batch_gets_ack(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 1)
    await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="no", notes_client=_FakeMailgun(), ack_client=_FakeMailgun(),
    )
    assert notes[0].status == AuthorNoteStatus.DECLINED
    ack_client = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send all", notes_client=_FakeMailgun(), ack_client=ack_client,
    )
    assert out == {"sent": 0, "declined": 0, "already_decided": True}
    assert notes[0].status == AuthorNoteStatus.DECLINED  # nothing un-decides
    assert "already been handled" in ack_client.sent[0]["text"]


async def test_zero_cap_skips_discovery_entirely(session, monkeypatch):
    """PR #558 review: AUTHOR_NOTES_MAX_PER_DAY=0 must be an honest off
    switch — no discovery spend for a guaranteed zero drafts."""
    _enable(monkeypatch, AUTHOR_NOTES_MAX_PER_DAY=0)
    issue, items = await _sent_issue(session, 1)
    provider = _Discovery([
        AuthorContact(item_id=str(items[0].id), email="jane@example.org"),
    ])
    out = await author_notes.propose_author_notes(
        session, issue, provider, client=_FakeMailgun()
    )
    assert out == {"drafted": 0, "skipped": []}
    assert provider.calls == []


async def test_propose_expires_previous_days_pending(session, monkeypatch):
    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 1)
    stale = AuthorNote(
        item_id=items[0].id, position=1, recipient_email="old@example.org",
        subject="s", body="b", status=AuthorNoteStatus.PENDING,
        approval_token="stale",
        created_at=datetime.now(timezone.utc) - timedelta(
            hours=config.AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS + 1
        ),
    )
    session.add(stale)
    await session.flush()
    await author_notes.propose_author_notes(
        session, issue, _Discovery([]), client=_FakeMailgun()
    )
    assert stale.status == AuthorNoteStatus.EXPIRED


# --- webhook routing ----------------------------------------------------------


def _signed(ts: str, tok: str = "abc", key: bytes = b"secret") -> dict:
    sig = hmac.new(key, f"{ts}{tok}".encode(), hashlib.sha256).hexdigest()
    return {"timestamp": ts, "token": tok, "signature": sig}


def test_webhook_routes_notes_token_to_approval(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = []

    async def _spy(session, *, token, sender, body, **kw):
        calls.append({"token": token, "sender": sender, "body": body})
        return {"sent": 1}

    monkeypatch.setattr(
        "ai_news.pipeline.author_notes.apply_author_note_approval", _spy
    )
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: [AI News] notes [ai-notes#tok9]",
        "from": "Rev <rev@x.com>",
        "body-plain": "send all",
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert calls == [{"token": "tok9", "sender": "Rev <rev@x.com>", "body": "send all"}]


def test_webhook_notes_spf_fail_is_contact_only(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = []

    async def _spy(session, **kw):
        calls.append(kw)
        return {"sent": 1}

    monkeypatch.setattr(
        "ai_news.pipeline.author_notes.apply_author_note_approval", _spy
    )
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: [AI News] notes [ai-notes#tok9]",
        "from": "Rev <rev@x.com>",
        "body-plain": "send all",
        "message-headers": json.dumps([["X-Mailgun-Spf", "Fail"]]),
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert calls == []  # SPF fail → contact message only, never acted on


def test_webhook_notes_spf_pass_reaches_approval(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = []

    async def _spy(session, *, token, sender, body, **kw):
        calls.append(token)
        return {"sent": 1}

    monkeypatch.setattr(
        "ai_news.pipeline.author_notes.apply_author_note_approval", _spy
    )
    payload = _signed(str(int(time.time())))
    payload.update({
        "subject": "Re: [AI News] notes [ai-notes#tok9]",
        "from": "Rev <rev@x.com>",
        "body-plain": "send all",
        "message-headers": json.dumps([["X-Mailgun-Spf", "Pass"]]),
    })
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert calls == ["tok9"]


def test_webhook_review_token_does_not_hit_notes_path(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    calls = []

    async def _spy(session, **kw):
        calls.append(kw)
        return {"sent": 0}

    monkeypatch.setattr(
        "ai_news.pipeline.author_notes.apply_author_note_approval", _spy
    )
    payload = _signed(str(int(time.time())))
    payload.update({"subject": "Re: digest [ai-news#tok123]", "body-plain": "hi"})
    r = client.post("/webhooks/inbound", data=payload)
    assert r.status_code == 200
    assert calls == []


def test_webhook_without_signing_key_never_approves(client, monkeypatch):
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "")
    calls = []

    async def _spy(session, **kw):
        calls.append(kw)
        return {"sent": 1}

    monkeypatch.setattr(
        "ai_news.pipeline.author_notes.apply_author_note_approval", _spy
    )
    r = client.post("/webhooks/inbound", data={
        "subject": "Re: [ai-notes#tok9]", "body-plain": "send all",
    })
    assert r.status_code == 200
    assert calls == []  # fail-closed: no key → contact message only


# --- finalize hook ------------------------------------------------------------


async def test_finalize_proposes_notes_after_real_send(session, monkeypatch):
    _enable(monkeypatch)
    from ai_news.pipeline import review

    issue, items = await _sent_issue(session, 1, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(hours=2)
    session.add(Subscriber(
        email="sub@example.com", email_normalized="sub@example.com",
        status=SubscriberStatus.ACTIVE, list_key=SubscriberList.DIGEST,
    ))
    await session.flush()
    provider = _Discovery([
        AuthorContact(item_id=str(items[0].id), email="jane@example.org"),
    ])
    fake = _FakeMailgun()
    sent = await review.finalize_issue(
        session, issue, provider=provider, client=fake, force=True
    )
    assert sent == 1
    assert provider.calls  # discovery ran post-send
    notes = (await session.execute(select(AuthorNote))).scalars().all()
    assert len(notes) == 1 and notes[0].status == AuthorNoteStatus.PENDING
    # The approval email went out alongside the digest.
    assert any("ai-notes#" in m["subject"] for m in fake.sent)


async def test_finalize_dry_run_never_proposes(session, monkeypatch):
    _enable(monkeypatch)
    from ai_news.pipeline import review

    issue, items = await _sent_issue(session, 1, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(hours=2)
    await session.flush()
    provider = _Discovery([
        AuthorContact(item_id=str(items[0].id), email="jane@example.org"),
    ])
    await review.finalize_issue(
        session, issue, provider=provider, client=_FakeMailgun(),
        force=True, dry_run=True,
    )
    assert provider.calls == []
    assert (await session.execute(select(AuthorNote))).scalars().all() == []


# --- delivery-event stamping --------------------------------------------------


async def test_bounce_event_stamps_sent_note(session):
    from server.review_routes import _apply_delivery_event

    issue, items = await _sent_issue(session, 1)
    note = AuthorNote(
        item_id=items[0].id, position=1, recipient_email="jane@example.org",
        subject="s", body="b", status=AuthorNoteStatus.SENT, approval_token="t",
        sent_at=datetime.now(timezone.utc),
    )
    session.add(note)
    await session.flush()
    await _apply_delivery_event(
        session, event="failed", recipient="Jane@Example.org",
        severity="permanent", reason="mailbox does not exist",
    )
    assert note.delivery_note == "bounced: mailbox does not exist"


# --- provider parsing ---------------------------------------------------------


async def test_provider_discover_parses_and_filters(monkeypatch):
    from ai_news.llm.provider import ClaudeProvider

    p = ClaudeProvider(api_key="test-key")
    payload = (
        '[{"item_id": "id-1", "email": " Jane@ex.org ", "author_name": "Jane",'
        ' "found_at": "arXiv PDF"},'
        ' {"item_id": "unknown", "email": "x@y.org"},'
        ' {"item_id": "id-1", "email": ""},'
        ' {"item_id": "id-1", "email": "jane@EX.org", "author_name": "dup"},'
        ' {"item_id": "id-1", "email": "co@ex.org", "author_name": "Co"},'
        ' {"item_id": "id-1", "email": "third@ex.org", "author_name": "3"}]'
    )
    monkeypatch.setattr(config, "AUTHOR_NOTES_MAX_PER_ITEM", 2)

    async def fake_create(**kwargs):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=payload)]
        )

    monkeypatch.setattr(p, "_create_checked", fake_create)
    out = await p.discover_author_contacts(
        [{"item_id": "id-1", "title": "T", "url": "http://e/1", "author": "Jane"}]
    )
    # Several co-authors per item are expected (capped in code too); the
    # same address twice is not.
    assert [(c.email, c.author_name) for c in out] == [
        ("Jane@ex.org", "Jane"), ("co@ex.org", "Co"),
    ]
    assert out[0].found_at == "arXiv PDF"


async def test_provider_discover_failure_returns_empty(monkeypatch):
    from ai_news.llm.provider import ClaudeProvider

    p = ClaudeProvider(api_key="test-key")

    async def boom(**kwargs):
        raise RuntimeError("api down")

    monkeypatch.setattr(p, "_create_checked", boom)
    assert await p.discover_author_contacts(
        [{"item_id": "id-1", "title": "T", "url": "http://e/1", "author": "A"}]
    ) == []


# --- config -------------------------------------------------------------------


def test_author_notes_enabled_requires_review_email(monkeypatch):
    monkeypatch.setattr(config, "AUTHOR_NOTES_ENABLED", True)
    monkeypatch.setattr(config, "REVIEW_EMAIL", "")
    assert config.author_notes_enabled() is False
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.com")
    assert config.author_notes_enabled() is True


# --- 2026-08-25 review of PR #572 (every-researcher caps) --------------------


def test_parse_approval_three_digit_positions():
    """Positions >= 100 are reachable at the 200/day cap. The two-digit,
    unbounded-tail patterns read "except 100" as "except 10" — withholding 10
    and SENDING 100, the one the maintainer excluded."""
    p = author_notes.parse_approval
    big = set(range(1, 121))
    assert p("all except 100", big) == big - {100}
    assert p("send 100", big) == {100}
    assert p("100", big) == {100}
    assert p("send 12 and 105, skip 110", big) == {12, 105}
    assert 10 in p("all except 100", big)  # note 10 must NOT be withheld


async def test_propose_discovery_is_per_story_and_failure_isolated(session, monkeypatch):
    """One discovery call per story: a failing call (or a stray item_id in a
    call's result) costs that story only — the other stories still draft."""
    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 3, authors=["A", "B", "C"])
    ids = [str(it.id) for it in items]

    class _Flaky(StubProvider):
        def __init__(self):
            self.calls = []

        async def discover_author_contacts(self, its):
            self.calls.append([i["item_id"] for i in its])
            (iid,) = [i["item_id"] for i in its]
            if iid == ids[0]:
                raise RuntimeError("search tier down")
            if iid == ids[1]:
                # A correct contact plus one the model mis-filed under story A.
                return [
                    AuthorContact(item_id=iid, email="b@ex.org", author_name="B"),
                    AuthorContact(item_id=ids[0], email="stray@ex.org", author_name="A?"),
                ]
            return [AuthorContact(item_id=iid, email="c@ex.org", author_name="C")]

    provider = _Flaky()
    fake = _FakeMailgun()
    out = await author_notes.propose_author_notes(session, issue, provider, client=fake)
    assert sorted(provider.calls) == sorted([[i] for i in ids])
    assert out["drafted"] == 2
    notes = (await session.execute(select(AuthorNote))).scalars().all()
    assert {n.recipient_email for n in notes} == {"b@ex.org", "c@ex.org"}
    # Story A: its own call failed AND the stray contact was filtered out.
    assert any("no published individual address" in r for r in out["skipped"])


async def test_apply_ignores_a_replayed_reply_while_sending(session, monkeypatch):
    """A Mailgun redelivery mid-send must not start a second send loop."""
    _enable(monkeypatch)
    issue, items = await _sent_issue(session, 1)
    session.add(AuthorNote(
        item_id=items[0].id, issue_id=issue.id, position=1,
        recipient_email="a@ex.org", subject="s", body="b",
        status=AuthorNoteStatus.PENDING, approval_token="tokX",
        created_at=datetime.now(timezone.utc),
    ))
    await session.flush()
    # The same reply text is already being applied on this token.
    author_notes._IN_FLIGHT["tokX"] = {hashlib.sha256(b"send all").hexdigest()}
    try:
        out = await author_notes.apply_author_note_approval(
            session, token="tokX", sender="rev@example.com", body="send all",
            notes_client=_FakeMailgun(), ack_client=_FakeMailgun(),
        )
    finally:
        author_notes._IN_FLIGHT.pop("tokX", None)
    assert out == {"sent": 0, "declined": 0, "in_progress": True}
    note = (await session.execute(select(AuthorNote))).scalar_one()
    assert note.status == AuthorNoteStatus.PENDING
    # And the guard clears itself after a normal apply.
    await author_notes.apply_author_note_approval(
        session, token="tokX", sender="rev@example.com", body="no",
        notes_client=_FakeMailgun(), ack_client=_FakeMailgun(),
    )
    assert "tokX" not in author_notes._IN_FLIGHT


def test_discovery_prompt_carries_the_full_byline():
    """The prompt fence used to cut the byline at 300 chars (~15 names),
    silently defeating the every-co-author cap."""
    from ai_news.llm import prompts
    byline = ", ".join(f"Author{i} Surname" for i in range(60))
    out = prompts.format_author_contact_user_prompt([
        {"item_id": "x", "title": "t", "url": "http://e/p", "author": byline}
    ])
    assert "Author59 Surname" in out


# --- 2026-09-02 improvement sweep: the quote header above an un-prefixed quote


def test_parse_approval_ignores_dangling_quote_header():
    """The route's quote-strip drops the attribution line only when a
    ">"-quoted line follows it. A client that quotes the approval email
    WITHOUT ">" (the case the sentinel exists for) leaves the header above
    the sentinel, and its date/time digits are in-range note numbers: "send
    all" over a 40-note batch used to parse as {7, 15, 25} — three notes sent,
    the other 37 DECLINED."""
    p = author_notes.parse_approval
    big = set(range(1, 41))
    gmail = (
        "send all\n\n"
        "On Tue, Aug 25, 2026 at 7:15 AM Integuide AI News <\n"
        "news@news.integuide.com> wrote:\n"
        "AUTHOR THANK-YOU NOTES — nothing sends without your approval.\n"
        "1. To: a@example.org\n"
    )
    assert p(gmail, big) == big
    outlook = (
        "Send all\n\n"
        "________________________________\n"
        "From: Integuide AI News <news@news.integuide.com>\n"
        "Sent: Tuesday, August 25, 2026 7:15 AM\n"
        "To: Reviewer <rev@example.com>\n"
        "Subject: [AI News] Author thank-you notes for approval — 2026-08-25 "
        "[ai-notes#abc]\n\n"
        "AUTHOR THANK-YOU NOTES — nothing sends without your approval.\n"
    )
    assert p(outlook, big) == big
    # A decline over the same header stays a decline, not "ambiguous".
    assert p("no" + gmail[len("send all"):], big) == set()
    # The maintainer's own numbers still win over the header's.
    assert p("1 and 3" + gmail[len("send all"):], big) == {1, 3}
    # A line that merely ends "wrote:" with no "On …" opener is the
    # maintainer's own words — it must survive (the talon over-strip trap).
    assert p("send 2 — that is what she wrote:", {1, 2, 3}) == {2}
    # The stored reply is the maintainer's words alone.
    assert author_notes._reply_own_text(gmail) == "send all"
    assert author_notes._reply_own_text(outlook) == "Send all"


# --- 2026-09-02: times/dates/decimals are not note numbers; ranges are read --


def test_parse_approval_ignores_times_dates_money_and_long_digit_runs():
    p = author_notes.parse_approval
    big = set(range(1, 41))
    assert p("meeting at 10:30, send all", big) == big
    assert p("send all — sent on 25/08", big) == big
    assert p("send all (2026-08-25)", big) == big
    assert p("on 08-25, send all", big) == big
    assert p("1.5 hours late, sorry — send all", big) == big
    assert p("1,000 thanks, send all", big) == big
    assert p("the $5 one is fine, send all", big) == big
    assert p("20% of these look odd but send all", big) == big
    assert p("ref 20260825, send all", big) == big
    assert p("call me on 0491570156, send all", big) == big
    # …and a blanked run doesn't leave a decline looking ambiguous.
    assert p("no, it's 10:30 and I haven't read them", big) == set()
    # A time beside a real number: the real number still counts.
    assert p("at 10:30 I said send 3", big) == {3}
    assert p("v2.1 of the blurb on 3 reads better — send 3", big) == {3}


def test_parse_approval_reads_inclusive_ranges():
    p = author_notes.parse_approval
    five = {1, 2, 3, 4, 5}
    assert p("1-3", five) == {1, 2, 3}
    assert p("1–3", five) == {1, 2, 3}  # en dash
    assert p("1 - 3", five) == {1, 2, 3}
    assert p("1 to 3", five) == {1, 2, 3}
    assert p("send 1 through 3", five) == {1, 2, 3}
    assert p("2 thru 4 please", five) == {2, 3, 4}
    assert p("all except 2-3", five) == {1, 4, 5}
    assert p("skip 2 to 4", five) == {1, 5}
    assert p("1-3 and 5", five) == {1, 2, 3, 5}
    assert p("send 1-2, skip 5", five) == {1, 2}
    # A range past the pending positions, or backwards, is a garbled reading
    # → no decision (the ack asks again), never a silent clamp.
    assert p("1-9", five) is None
    assert p("send 1-9", five) is None
    assert p("3-1", five) is None
    assert p("send 9-11", {1, 2, 3}) is None  # attached to a verb → still strict
    # Decline beside a range is ambiguous, like decline beside bare numbers.
    assert p("no, 1-3 are wrong", five) is None
    # A BARE hyphenated pair that starts past every pending position is
    # incidental prose, not a garbled range — it must not void an otherwise
    # unambiguous decision (2026-09-02 review).
    assert p("the GPT-4-5 note is fine, send all", {1, 2, 3}) == {1, 2, 3}
    assert p("9-11 was the odd one, send all", {1, 2, 3}) == {1, 2, 3}
    assert p("9-11 was the odd one", {1, 2, 3}) is None  # no decision, not a send
    assert p("no, the 9-11 one", {1, 2, 3}) == set()  # plain decline stays a decline
    # The keep-list: lists (spaced or not) and the older shapes.
    assert p("1 and 3", five) == {1, 3}
    assert p("1, 3", five) == {1, 3}
    assert p("1,3", five) == {1, 3}
    assert p("all except 2", five) == {1, 3, 4, 5}
    assert p("send all", five) == five
    assert p("no", five) == set()


def test_parse_approval_all_n_over_n_pending_is_approve_all():
    """'send all 40' over 40 pending notes approves all 40 — not note 40 only;
    over a different count the number is still a position."""
    from ai_news.pipeline.author_notes import parse_approval

    forty = set(range(1, 41))
    assert parse_approval("send all 40", forty) == forty
    assert parse_approval("yes, all 3 look good", {1, 2, 3}) == {1, 2, 3}
    assert parse_approval("send all 40", {1, 2, 3}) == {1, 2, 3}  # "send all" over an off-count
    assert parse_approval("send all 40 except 2", forty) == forty - {2}
    assert parse_approval("send 3", forty) == {3}
    # The count is dropped BEFORE the decline branch runs: with "40" still
    # read as an approved position, a decline word ("don't send 12", a bare
    # "no") returned {40} — one note sent, the other 39 permanently DECLINED
    # (2026-09-02 review).
    assert parse_approval("send all 40 but dont send 12", forty) == forty - {12}
    assert parse_approval("send all 40 but don't send 12", forty) == forty - {12}
    # A bare "no" beside a bare number is ambiguous → ask again (never {40}).
    assert parse_approval("send all 40, no need for 12", forty) is None
    assert parse_approval("all 3 look good, skip 2", {1, 2, 3}) == {1, 3}
    assert parse_approval("no, not all 40", forty) == set()  # a decline stays a decline


# --- 2026-09-05: an LLM reads the approval reply ------------------------------
#
# The word-list parser abstained on a plain "Sounds good!" and the batch sat
# unsent while the maintainer was told twice that no approval had arrived.
# ``interpret_note_approval`` reads the reply as written, and may rewrite the
# drafts the reply asks it to change.


class _Reader(StubProvider):
    """A provider whose approval reading is preset (or raises)."""

    def __init__(self, reading=None, *, boom=False):
        self.reading = reading
        self.boom = boom
        self.calls: list[tuple[str, list[dict]]] = []

    async def interpret_note_approval(self, reply, notes):
        self.calls.append((reply, notes))
        if self.boom:
            raise RuntimeError("api down")
        return self.reading


def _use_reader(monkeypatch, reader):
    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "get_provider", lambda: reader)
    return reader


def test_reconcile_readings_matrix():
    """The precedence rule, straight through the pure function both the
    approval path and the walkthrough call."""
    from ai_news.llm.provider import NoteApprovalReading, NoteEdit

    r = author_notes.reconcile_readings
    send = NoteApprovalReading("send", [1, 2], [], "both")
    one = NoteApprovalReading("send", [1], [NoteEdit(1, "b")], "just 1, revised")
    decline = NoteApprovalReading("decline", [], [], "none")
    unclear = NoteApprovalReading("unclear", [], [], "can't tell")

    # No reading at all → the parser's answer rides through untouched.
    for parser in (None, set(), {1}, {1, 2}):
        assert r(parser, None) == (parser, [], "")
        assert r(parser, unclear) == (parser, [], "can't tell")
    # The LLM leads wherever the parser abstained, and its edits come with it.
    assert r(None, send) == ({1, 2}, [], "both")
    assert r(None, one)[0] == {1}
    assert [e.position for e in r(None, one)[1]] == [1]
    # ...and it overrides a DIFFERENT parser reading (the point of having it).
    assert r({1, 2}, one)[0] == {1}
    # A decline reading declines when the parser did not read an approval.
    assert r(None, decline) == (set(), [], "none")
    assert r(set(), decline) == (set(), [], "none")

    # --- the four conflicts, each resolving to None (the recoverable outcome) --
    # 1. "send" over a reply carrying an explicit decline word.
    decision, edits, note = r(set(), send)
    assert decision is None and edits == [] and "decline word" in note
    # 2. "send" including a position the reply NAMED as an exclusion. Mailing
    #    someone the maintainer ruled out is this module's worst failure.
    decision, _, note = r({1, 3}, NoteApprovalReading("send", [1, 2, 3]),
                          excluded={2})
    assert decision is None and "#2" in note
    #    ...but a reading that sends FEWER than the parser is the prose-exclusion
    #    case the LLM exists to catch, and must still work.
    assert r({1, 2}, one, excluded=set())[0] == {1}
    assert r({1, 2, 3}, NoteApprovalReading("send", [1, 3]), excluded={2})[0] == {1, 3}
    # 3. "decline" over a parser that read an approval — losing the notes forever
    #    on a hallucinated decline is not safe just because nothing goes out.
    decision, _, note = r({1, 2}, decline)
    assert decision is None and "throw the batch away" in note
    # 4. a change request the reading could not deliver. Without this the reply
    #    fell through to parse_approval, which cannot see edit requests at all.
    for reading in (
        NoteApprovalReading("unclear", [], [], "can't rewrite that",
                            edit_requested=True),
        NoteApprovalReading("send", [1, 2], [], "sending", edit_requested=True),
    ):
        decision, edits, note = r({1, 2}, reading)
        assert decision is None and edits == []
        assert "couldn't make" in note
    # ...and edit_requested with an actual edit still sends.
    assert r(None, NoteApprovalReading(
        "send", [1], [NoteEdit(1, "b")], "ok", edit_requested=True))[0] == {1}
    # 5. a "send" reading wider than the numbers a reply named, with no
    #    whole-batch word: "send 1 and 3" read as {1, 2, 3} mails note 2 to
    #    someone the maintainer never approved (#605 review).
    three = NoteApprovalReading("send", [1, 2, 3], [], "all three")
    decision, _, note = r({1, 3}, three, whole_batch=False)
    assert decision is None and "#1, #3" in note and "didn't name" in note
    #    "send them all, especially 1 and 3" parses as {1, 3} too, and there
    #    the wider reading is the right one.
    assert r({1, 3}, three, whole_batch=True)[0] == {1, 2, 3}
    #    Same set or narrower is never a superset: untouched either way.
    assert r({1, 3}, NoteApprovalReading("send", [1, 3]), whole_batch=False)[0] == {1, 3}
    assert r({1, 2, 3}, NoteApprovalReading("send", [1, 3]), whole_batch=False)[0] == {1, 3}
    #    A parser that abstained or declined has no list to be wider than.
    assert r(None, three, whole_batch=False)[0] == {1, 2, 3}


def test_approves_whole_batch():
    a = author_notes.approves_whole_batch
    assert a("send them all, especially 1 and 3")
    assert a("Both look good")
    assert a("everything's fine, ship it")
    assert not a("send 1 and 3")
    assert not a("yes to 1 and 3")
    assert not a("1 and 3 look good")
    # Only the reply's own words count, not a quoted copy of the approval
    # email (everything from its sentinel line on is OUR text).
    assert not a("send 1\n\nAUTHOR THANK-YOU NOTES\nReply 'send all' to approve them all")


async def test_llm_reads_a_casual_approval(session, monkeypatch):
    """The regression: "Sounds good!" read as no decision to the parser (the
    word list has it since 2026-10-03; the reading still covers whatever
    casual phrasing the list doesn't)."""
    from ai_news.llm.provider import NoteApprovalReading

    assert author_notes.parse_approval("Great, fire away!", {1, 2}) is None

    notes = await _pending_batch(session, monkeypatch, 2)
    reader = _use_reader(monkeypatch, _Reader(
        NoteApprovalReading(action="send", positions=[1, 2],
                            summary="Read as: send both.")
    ))
    notes_client, ack_client = _FakeMailgun(), _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="Great, fire away!", notes_client=notes_client, ack_client=ack_client,
    )
    assert out == {"sent": 2, "declined": 0, "failed": 0}
    assert len(notes_client.sent) == 2
    # The reading sees the maintainer's own text and the pending drafts.
    assert reader.calls[0][0] == "Great, fire away!"
    assert [n["position"] for n in reader.calls[0][1]] == [1, 2]
    # ...and the ack says how the reply was read.
    assert "Read as: send both." in ack_client.sent[0]["text"]


async def test_llm_exclusion_in_prose(session, monkeypatch):
    from ai_news.llm.provider import NoteApprovalReading

    notes = await _pending_batch(session, monkeypatch, 2)
    _use_reader(monkeypatch, _Reader(
        NoteApprovalReading(action="send", positions=[1], summary="All but A1.")
    ))
    notes_client = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="yep, though not the one to A1 — wrong person",
        notes_client=notes_client, ack_client=_FakeMailgun(),
    )
    assert out == {"sent": 1, "declined": 1, "failed": 0}
    assert notes_client.sent[0]["to"] == "a0@example.org"
    assert notes[1].status == AuthorNoteStatus.DECLINED


async def test_llm_decline(session, monkeypatch):
    from ai_news.llm.provider import NoteApprovalReading

    notes = await _pending_batch(session, monkeypatch, 2)
    _use_reader(monkeypatch, _Reader(
        NoteApprovalReading(action="decline", summary="Read as: send none.")
    ))
    notes_client = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="let's hold off on these for now",
        notes_client=notes_client, ack_client=_FakeMailgun(),
    )
    assert out == {"sent": 0, "declined": 2, "failed": 0}
    assert notes_client.sent == []
    assert all(n.status == AuthorNoteStatus.DECLINED for n in notes)


async def test_llm_send_cannot_override_an_explicit_decline(session, monkeypatch):
    """The one place the regex overrules the model. A decline word reads as
    reliably to a regex as to a model, and the conflict resolves to NO
    decision — recoverable — rather than to a send nobody asked for."""
    from ai_news.llm.provider import NoteApprovalReading

    notes = await _pending_batch(session, monkeypatch, 2)
    _use_reader(monkeypatch, _Reader(
        NoteApprovalReading(action="send", positions=[1, 2], summary="send all")
    ))
    notes_client, ack_client = _FakeMailgun(), _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="no, don't send these", notes_client=notes_client,
        ack_client=ack_client,
    )
    assert out["unparsed"] is True
    assert notes_client.sent == []
    # Nothing is decided — a fresh reply still works.
    assert all(n.status == AuthorNoteStatus.PENDING for n in notes)
    assert "carries a decline word" in ack_client.sent[0]["text"]


async def test_llm_failure_falls_back_to_the_parser(session, monkeypatch):
    """A model outage degrades to exactly the pre-LLM behaviour."""
    notes = await _pending_batch(session, monkeypatch, 2)
    _use_reader(monkeypatch, _Reader(boom=True))
    notes_client = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send all", notes_client=notes_client, ack_client=_FakeMailgun(),
    )
    assert out == {"sent": 2, "declined": 0, "failed": 0}


async def test_llm_abstention_falls_back_to_the_parser(session, monkeypatch):
    from ai_news.llm.provider import NoteApprovalReading

    notes = await _pending_batch(session, monkeypatch, 2)
    _use_reader(monkeypatch, _Reader(
        NoteApprovalReading(action="unclear", summary="I couldn't tell.")
    ))
    ack_client = _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="what happened to the third one?", notes_client=_FakeMailgun(),
        ack_client=ack_client,
    )
    assert out["unparsed"] is True
    assert "I couldn't tell." in ack_client.sent[0]["text"]


async def test_llm_disabled_uses_the_parser_alone(session, monkeypatch):
    notes = await _pending_batch(session, monkeypatch, 1)
    monkeypatch.setattr(config, "AUTHOR_NOTES_LLM_APPROVAL", False)
    reader = _use_reader(monkeypatch, _Reader(boom=True))
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="Great, fire away!", notes_client=_FakeMailgun(), ack_client=_FakeMailgun(),
    )
    assert out["unparsed"] is True  # the old behaviour, unchanged
    assert reader.calls == []


# --- edits the reply asks for -------------------------------------------------


async def test_llm_edit_is_applied_sent_and_quoted_back(session, monkeypatch):
    from ai_news.llm.provider import NoteApprovalReading, NoteEdit

    notes = await _pending_batch(session, monkeypatch, 2)
    original = notes[0].body
    revised = ("Hi A0,\n\nYour piece was in today's digest:\n  http://e/0\n\n"
               "Thanks! (An automated one-off note.)")
    _use_reader(monkeypatch, _Reader(NoteApprovalReading(
        action="send", positions=[1, 2],
        edits=[NoteEdit(position=1, body=revised, subject="You were featured")],
        summary="Read as: send both, note 1 shortened.",
    )))
    notes_client, ack_client = _FakeMailgun(), _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send them, but make the first one shorter",
        notes_client=notes_client, ack_client=ack_client,
    )
    assert out == {"sent": 2, "declined": 0, "failed": 0}
    # What sent is the revision, in BOTH parts, and the row matches the wire.
    assert notes_client.sent[0]["text"] == revised == notes[0].body
    assert notes_client.sent[0]["subject"] == "You were featured"
    assert notes_client.sent[0]["html"] == notes[0].body_html
    assert '<a href="http://e/0"' in notes[0].body_html
    assert original not in notes[0].body_html
    # The untouched note is untouched.
    assert notes_client.sent[1]["text"] == notes[1].body != revised
    # The maintainer approved wording they hadn't seen — the ack quotes it.
    ack = ack_client.sent[0]["text"]
    assert "subject + body revised" in ack and revised in ack
    assert "Read as: send both, note 1 shortened." in ack


async def test_refused_edit_holds_the_whole_batch(session, monkeypatch):
    """A rewrite that fails validation sends NOTHING — not the bad rewrite, and
    not the unedited draft the maintainer asked to change. The notes stay
    PENDING so a fresh reply still works."""
    from ai_news.llm.provider import NoteApprovalReading, NoteEdit

    notes = await _pending_batch(session, monkeypatch, 2)
    before = [(n.subject, n.body) for n in notes]
    _use_reader(monkeypatch, _Reader(NoteApprovalReading(
        action="send", positions=[1, 2],
        edits=[
            # Note 1's rewrite is VALID (keeps the automated disclosure, adds no
            # link) — the point is that a good edit is rolled back with the bad.
            NoteEdit(position=1, body="Hi A0,\n\nFine as is. This is an automated note."),
            # ...but note 2's rewrite smuggles in a link we never wrote.
            NoteEdit(position=2, body="Hi A1,\n\nSee https://evil.example/x"),
        ],
    )))
    notes_client, ack_client = _FakeMailgun(), _FakeMailgun()
    out = await author_notes.apply_author_note_approval(
        session, token=notes[0].approval_token, sender="rev@example.com",
        body="send them but add a link to my site",
        notes_client=notes_client, ack_client=ack_client,
    )
    assert out == {"sent": 0, "declined": 0, "edit_refused": True}
    assert notes_client.sent == []
    assert all(n.status == AuthorNoteStatus.PENDING for n in notes)
    # Note 1's valid rewrite is rolled back with note 2's bad one — the batch
    # is all-or-nothing, so nothing is left half-edited.
    assert [(n.subject, n.body) for n in notes] == before
    assert "didn't pass validation" in ack_client.sent[0]["text"]
    # The reply is still recorded for the retro.
    assert notes[0].approval_reply == "send them but add a link to my site"


def test_checked_edit_guards():
    """Every wall around a rewritten body."""
    note = SimpleNamespace(
        position=1, recipient_email="a@ex.org", subject="S",
        body="Hi,\n\nAn automated note. Read it at http://e/0 and http://e/1.\n",
    )
    ok = author_notes._checked_edit(
        note,
        SimpleNamespace(position=1, body="Hi,\n\nAutomated. Read http://e/0.", subject=None),
    )
    # Dropping one of the draft's links is fine.
    assert ok == ("S", "Hi,\n\nAutomated. Read http://e/0.")
    # The host is case-insensitive, the path is not: "HTTP://E/0" is the
    # draft's link; "/AbC" → "/abc" is a different page (#605 review).
    assert author_notes._checked_edit(
        note, SimpleNamespace(position=1, body="Automated. HTTP://E/0", subject=None),
    )[1] == "Automated. HTTP://E/0"
    cased = SimpleNamespace(
        position=1, recipient_email="a@ex.org", subject="S",
        body="An automated note: https://ex.org/AbC",
    )
    with pytest.raises(author_notes._EditRefused, match="adds a link"):
        author_notes._checked_edit(
            cased, SimpleNamespace(position=1, body="An automated note: https://ex.org/abc", subject=None),
        )

    def refused(body, subject=None):
        try:
            author_notes._checked_edit(
                note, SimpleNamespace(position=1, body=body, subject=subject))
        except author_notes._EditRefused as exc:
            return str(exc)
        return None

    assert "empty" in refused("   ")
    assert "max" in refused("x" * (config.AUTHOR_NOTES_EDIT_MAX_CHARS + 1))
    assert "markup" in refused("Hi <b>there</b>, automated")
    assert "markup" in refused('Hi, automated <a href="x">y</a>')
    assert "markup" in refused("Hi, automated\n```\ncode\n```")
    # ...but a real tag shape is required, so honest prose isn't refused as
    # markup (#604 review): a comparison passes the whole gate, and an
    # angle-bracketed address gets past the MARKUP check (it is then refused by
    # the link wall below, which is the correct reason).
    assert refused("Hi, automated. 5 < 9 and 9 > 5.") is None
    assert not author_notes._MARKUP_IN_TEXT_RE.search("Write to <ada@example.org>")
    # A link the draft never carried — including a one-character host change.
    assert "wasn't in the draft" in refused("Hi, automated, see https://evil.example/x")
    assert "wasn't in the draft" in refused("Hi, automated, read it at http://e0/0")
    # The wall is what a MAIL CLIENT linkifies, not what carries a scheme: a
    # schemeless host, a www. host and an address all autolink (#604 review).
    assert "wasn't in the draft" in refused("Hi, automated, see www.evil.example/x")
    assert "wasn't in the draft" in refused("Hi, automated, see evil.example/x")
    assert "wasn't in the draft" in refused("Hi, automated, write to me@evil.example")
    # Prose that merely contains a dot is not a link.
    assert refused("Hi, automated. Thanks again, i.e. genuinely.") is None
    # The one piece of the template a reply-edit may not strip.
    assert "no longer says the note is automated" in refused("Hi,\n\nNice piece!")
    assert author_notes._checked_edit(
        note, SimpleNamespace(position=1, body="Hi,\n\nAuto-generated note.", subject=None)
    ) == ("S", "Hi,\n\nAuto-generated note.")


def test_html_from_text_escapes_and_allowlists():
    html = author_notes._html_from_text(
        'Hi <Jane> & "co",\n  http://e/0\n\nBye at javascript:alert(1)'
    )
    assert "&lt;Jane&gt;" in html and "<Jane>" not in html
    assert '<a href="http://e/0"' in html
    assert 'href="javascript:' not in html  # printed, never linked
    assert html.count("<p ") == 2 and "<br>" in html
    # One URL being a PREFIX of another is the template's own shape (the
    # sign-off's site URL under the edition link) — each must link to itself.
    html = author_notes._html_from_text(
        "Edition: http://e.co/archive/9\nSite: http://e.co, see it."
    )
    assert '<a href="http://e.co/archive/9" style="color:#0b57a4">' \
           'http://e.co/archive/9</a>' in html
    assert '<a href="http://e.co" style="color:#0b57a4">http://e.co</a>, see it.' in html
    assert html.count("<a ") == 2 and "<a href=\"http://e.co\"/archive" not in html


# --- the provider's own parsing ----------------------------------------------


async def _read(monkeypatch, payload, notes=None):
    from ai_news.llm.provider import ClaudeProvider

    p = ClaudeProvider(api_key="test-key")

    async def fake_create(**kwargs):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=payload)])

    monkeypatch.setattr(p, "_create_checked", fake_create)
    return await p.interpret_note_approval(
        "sounds good",
        notes or [{"position": i, "recipient_email": f"a{i}@ex.org",
                   "author_name": f"A{i}", "subject": "S", "body": "B"}
                  for i in (1, 2)],
    )


async def test_provider_reading_parses_and_filters(monkeypatch):
    out = await _read(monkeypatch, json.dumps({
        "action": "SEND",
        # 7 is not in this batch; "2" as a string is still note 2.
        "positions": [1, "2", 7],
        "edits": [
            {"position": 1, "body": "revised", "subject": " New "},
            {"position": 7, "body": "for a note we don't hold"},
            {"position": 2, "body": "   "},          # empty → dropped
            {"position": 2},                          # no body → dropped
            "not an object",
        ],
        "summary": "  Read as:\n send both.  ",
    }))
    assert out.action == "send" and out.positions == [1, 2]
    assert [(e.position, e.body, e.subject) for e in out.edits] == [
        (1, "revised", "New")
    ]
    assert out.summary == "Read as: send both."


async def test_provider_reading_abstains_on_junk(monkeypatch):
    # Not JSON at all / not an object — nothing to preserve, the parser decides.
    assert await _read(monkeypatch, "I think you should send them") is None
    assert await _read(monkeypatch, "[1, 2]") is None
    # An action we don't know / a "send" naming no note we hold: the answer
    # parsed, so it abstains as an "unclear" reading that still carries the
    # edit flag — a bare None here let "send them but drop the quote" plus a
    # hallucinated position fall through to a parser that cannot see edit
    # requests and would have mailed the drafts unchanged (#605 review).
    for payload in (
        '{"action": "maybe"}',
        '{"action": "send", "positions": [9]}',
        '{"action": "send"}',
    ):
        out = await _read(monkeypatch, payload)
        assert (out.action, out.positions, out.edits, out.edit_requested) == (
            "unclear", [], [], False
        ), payload
    out = await _read(monkeypatch, json.dumps({
        "action": "send", "positions": [9], "edit_requested": True,
        "edits": [{"position": 9, "body": "x"}], "summary": "drop the quote",
    }))
    assert (out.action, out.edit_requested, out.summary) == ("unclear", True, "drop the quote")
    # A decline needs no positions.
    out = await _read(monkeypatch, '{"action": "decline", "summary": "no"}')
    assert out.action == "decline" and out.positions == []


async def test_provider_reading_skipped_without_a_reply_or_notes(monkeypatch):
    from ai_news.llm.provider import ClaudeProvider

    p = ClaudeProvider(api_key="test-key")

    async def boom(**kwargs):
        raise AssertionError("should not reach the API")

    monkeypatch.setattr(p, "_create_checked", boom)
    assert await p.interpret_note_approval("   ", [{"position": 1}]) is None
    assert await p.interpret_note_approval("send all", []) is None
