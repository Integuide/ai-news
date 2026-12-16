"""Mail to the maintainer about reader comments (ai_news/comment_mail.py).

One rule per test: a comment on the site, or a guest's held for the
maintainer, is mailed once; one the check called spam or the panel hid is
counted, never quoted; the hourly cap (every attempt counted) folds a flood
into one; the morning count; the maintainer's own comments; a lost check;
reader text that tries to look like ours or like a link, in any script; and
every way a send or a pass can fail, none of which may touch the comment,
send twice, or drop a comment Mailgun never took.
"""

from __future__ import annotations

import asyncio
import random
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from ai_news import comment_mail, comments, config
from ai_news.models import (
    Comment,
    CommentAuthor,
    CommentNotice,
    Issue,
    IssueStatus,
    Subscriber,
    SubscriberStatus,
)

KEY = "test-secret-key-for-comment-links-0123456789"
MAINTAINER = "maintainer.person@example.org"
SYD = config.EDITORIAL_TZ
# 2026-12-09 14:00 Sydney: after the morning hour.
NOON = datetime(2026, 12, 9, 3, 0, tzinfo=timezone.utc)


class _Mailgun:
    """Stands in for integuide's MailgunClient: records every send. ``answer``
    is what send returns, or an exception it raises; ``status`` is the HTTP
    status it leaves in ``last_status`` when it answers (the real client
    returns None on any non-200)."""

    sent: list[dict] = []
    answer: object = {"id": "<x@mg>"}
    status: int = 200
    is_configured = True
    last_status: int | None = None

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        self.last_status = None
        type(self).sent.append({"to": to, "subject": subject, "text": text, "html": html,
                                "headers": headers, "reply_to": reply_to})
        if isinstance(self.answer, BaseException):
            raise self.answer
        self.last_status = self.status
        return self.answer


@pytest.fixture
def mailgun(monkeypatch):
    fake = type("FakeMailgun", (_Mailgun,), {"sent": [], "answer": {"id": "<x@mg>"}, "status": 200})
    monkeypatch.setattr("integuide.email.MailgunClient", fake)
    monkeypatch.setattr(config, "has_mailgun", lambda: True)
    monkeypatch.setattr(config, "COMMENT_NOTIFY", True)
    monkeypatch.setattr(config, "COMMENT_NOTIFY_HOURLY_MAX", 5)
    monkeypatch.setattr(config, "MAINTAINER_EMAIL", MAINTAINER)
    monkeypatch.setattr(config, "SECRET_KEY", KEY)
    monkeypatch.setattr(config, "COMMENTS_OPEN", True)
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example")
    from server import comments_routes

    comments_routes._limiter._hits.clear()
    return fake


async def _edition(session, run_date=date(2026, 12, 8)):
    issue = Issue(run_date=run_date, status=IssueStatus.SENT, subject="Digest: X", intro="i",
                  sent_at=datetime(2026, 12, 7, 20, tzinfo=timezone.utc), item_count=0)
    session.add(issue)
    await session.flush()
    return issue


async def _author(session, email="reader.one@example.org", name="Sam Reader"):
    sub = Subscriber(email=email, email_normalized=email, status=SubscriberStatus.ACTIVE)
    session.add(sub)
    await session.flush()
    author = CommentAuthor(subscriber_id=sub.id, display_name=name, name_key=comments.name_key(name))
    session.add(author)
    await session.flush()
    return author


async def _comment(session, issue, *, at, author=None, guest=None, body="A good edition.",
                   verdict="clean", hidden=False):
    c = Comment(issue_id=issue.id, author_id=author.id if author else None,
                guest_name=None if author else (guest or "Pat Guest"), body=body,
                created_at=at, hidden_at=at if hidden else None, spam_verdict=verdict)
    session.add(c)
    await session.commit()
    return c


async def _notices(session):
    session.expunge_all()
    return list((await session.execute(
        select(CommentNotice).where(CommentNotice.kind != "backfill")
        .order_by(CommentNotice.created_at))).scalars())


async def _fresh(session, cid):
    session.expunge_all()
    return await session.get(Comment, cid)


# --- the rule -------------------------------------------------------------------


async def test_a_shown_comment_is_mailed_once_with_its_words_and_links(engine, session, mailgun):
    issue = await _edition(session)
    author = await _author(session)
    c = await _comment(session, issue, author=author, at=NOON - timedelta(minutes=1),
                       body="Loved the piece on evals.\nMore of these please.")
    await comment_mail.notify_due(now=NOON)
    await comment_mail.notify_due(now=NOON + timedelta(minutes=5))  # nothing new

    assert len(mailgun.sent) == 1
    mail = mailgun.sent[0]
    assert mail["to"] == MAINTAINER and mail["html"] is None and mail["headers"] is None
    # A reply goes to his own inbox, never to our From: the Mailgun catch-all
    # would hand it to the review webhook as a reply to the edition in review.
    assert mail["reply_to"] == MAINTAINER
    assert mail["subject"] == "[ai_news] New reader comment on the 8 December 2026 edition"
    text = mail["text"]
    assert "Name: Sam Reader\n" in text and "by a subscriber" in text
    assert "> Loved the piece on evals.\n> More of these please.\n" in text
    assert f"https://news.example/archive/{issue.id}#c-{c.id.hex[:12]}" in text
    assert "https://news.example/admin#comments-card" in text
    assert "Posted: 9 Dec, 1:59 pm Sydney time" in text
    assert "Spam check: not spam" in text
    assert "it is on the site" in text and "To hide it or block the author: " in text
    [notice] = await _notices(session)
    assert (notice.kind, notice.quoted, notice.counted, notice.outcome) == ("comment", 1, 0, "sent")
    assert (await _fresh(session, c.id)).notice_id == notice.id


async def test_spam_and_panel_hidden_comments_are_counted_in_the_next_mail_never_quoted(
        engine, session, mailgun):
    issue = await _edition(session)
    author = await _author(session)
    for i in range(2):
        await _comment(session, issue, at=NOON - timedelta(minutes=30 - i), body=f"buy {i}",
                       verdict="spam", hidden=True)
    other = await _author(session, "reader.two@example.org", "Robin Reader")
    await _comment(session, issue, author=other, at=NOON - timedelta(minutes=20),
                   body="hush words", verdict="clean", hidden=True)  # hidden on the panel first
    await comment_mail.notify_due(now=NOON)
    assert mailgun.sent == []  # after the morning hour, but the morning count is for earlier ones

    await _comment(session, issue, author=author, at=NOON + timedelta(minutes=1))
    await comment_mail.notify_due(now=NOON + timedelta(minutes=2))
    [mail] = mailgun.sent
    assert "buy" not in mail["text"] and "hush" not in mail["text"]
    assert "Robin" not in mail["text"]
    assert ("Also, since the last of these emails, 3 comments came in that nobody can see: "
            "2 hidden as spam by the check and 1 hidden on the panel. If one is real, unhide "
            "it on the panel: https://news.example/admin#comments-card") in mail["text"]
    [notice] = await _notices(session)
    assert (notice.quoted, notice.counted) == (1, 3)


@pytest.mark.parametrize("verdict, says", [("unclear", "unsure"),
                                           ("failed", "no answer (an error or a timeout)"),
                                           ("unchecked", "off")])
async def test_a_guest_comment_the_check_didnt_clear_is_mailed_as_held(engine, session, mailgun,
                                                                       verdict, says):
    """Held for his decision, nobody else sees it: so it is his to act on,
    and gets an email of its own, saying it is held (not on the page)."""
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", body="Is the podcast weekly?",
                   at=NOON - timedelta(minutes=1), verdict=verdict, hidden=True)
    await comment_mail.notify_due(now=NOON)
    [mail] = mailgun.sent
    text = mail["text"]
    assert mail["subject"] == "[ai_news] Reader comment held for you on the 8 December 2026 edition"
    assert "and the spam check didn't clear it" in text
    assert "Held for you: nobody else sees it until you unhide it on the panel." in text
    assert f"Spam check: {says}\n" in text and "> Is the podcast weekly?" in text
    assert "/archive/" not in text and "it is on the site" not in text
    [notice] = await _notices(session)
    assert (notice.kind, notice.quoted, notice.counted) == ("comment", 1, 0)


async def test_a_guest_comment_whose_check_was_lost_is_mailed_as_held(engine, session, mailgun):
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON, verdict=None, hidden=True)
    await comment_mail.notify_due(now=NOON + timedelta(minutes=9))
    assert mailgun.sent == []  # the check may still answer
    await comment_mail.notify_due(now=NOON + timedelta(minutes=11))
    [mail] = mailgun.sent
    assert "held for you" in mail["subject"] and "Spam check: lost to a restart" in mail["text"]


async def test_a_guest_comment_the_check_called_spam_is_only_counted(engine, session, mailgun):
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", body="cheap pills", verdict="spam",
                   hidden=True, at=NOON - timedelta(minutes=1))
    await comment_mail.notify_due(now=NOON)
    assert mailgun.sent == []


async def test_only_hidden_comments_get_one_email_each_morning(engine, session, mailgun):
    issue = await _edition(session)
    day = datetime(2026, 12, 9, 0, 0, tzinfo=SYD)  # midnight Sydney
    for h in (2, 3):
        await _comment(session, issue, at=(day + timedelta(hours=h)).astimezone(timezone.utc),
                       verdict="spam", hidden=True)
    await comment_mail.notify_due(now=(day + timedelta(hours=7, minutes=55)).astimezone(timezone.utc))
    assert mailgun.sent == []  # before 08:00
    await comment_mail.notify_due(now=(day + timedelta(hours=8, minutes=5)).astimezone(timezone.utc))
    [mail] = mailgun.sent
    assert mail["subject"] == "[ai_news] 2 reader comments hidden"
    assert mail["text"].startswith(
        "Since the last of these emails, up to 8 am today, 2 comments came in that nobody "
        "can see: 2 hidden as spam by the check. If one is real, unhide it on the "
        "panel: https://news.example/admin#comments-card\n")

    # Later the same day: one more hidden comment waits for tomorrow's count.
    await _comment(session, issue, at=(day + timedelta(hours=9)).astimezone(timezone.utc),
                   verdict="spam", hidden=True)
    await comment_mail.notify_due(now=(day + timedelta(hours=12)).astimezone(timezone.utc))
    assert len(mailgun.sent) == 1
    await comment_mail.notify_due(now=(day + timedelta(days=1, hours=8, minutes=1)).astimezone(timezone.utc))
    assert len(mailgun.sent) == 2
    assert mailgun.sent[1]["subject"] == "[ai_news] 1 reader comment hidden"


async def test_a_morning_count_mailgun_refused_goes_again_the_same_morning(engine, session,
                                                                          mailgun, caplog):
    issue = await _edition(session)
    day = datetime(2026, 12, 9, 0, 0, tzinfo=SYD)
    await _comment(session, issue, at=(day + timedelta(hours=2)).astimezone(timezone.utc),
                   verdict="spam", hidden=True)
    mailgun.answer, mailgun.status = None, 401
    await comment_mail.notify_due(now=(day + timedelta(hours=8, minutes=5)).astimezone(timezone.utc))
    mailgun.answer, mailgun.status = {"id": "<y@mg>"}, 200
    await comment_mail.notify_due(now=(day + timedelta(hours=8, minutes=10)).astimezone(timezone.utc))
    assert [n.outcome for n in await _notices(session)] == ["failed", "sent"]
    # Its comment had waited six hours, but sending had failed only once.
    assert "failed for over an hour" not in caplog.text


async def test_past_the_hourly_cap_comments_wait_and_go_as_one(engine, session, mailgun):
    issue = await _edition(session)
    author = await _author(session)
    for i in range(8):  # one a minute, each check answering at once
        at = NOON + timedelta(minutes=i)
        await _comment(session, issue, author=author, at=at, body=f"comment {i}")
        await comment_mail.notify_due(now=at + timedelta(seconds=5))
    assert [m["subject"].startswith("[ai_news] New reader comment") for m in mailgun.sent] == [True] * 5
    # The hour is used up: 5, 6 and 7 wait, through the sweeps.
    await comment_mail.notify_due(now=NOON + timedelta(minutes=50))
    assert len(mailgun.sent) == 5
    await comment_mail.notify_due(now=NOON + timedelta(minutes=61))
    assert len(mailgun.sent) == 6
    fold = mailgun.sent[5]
    assert fold["subject"] == "[ai_news] 3 new reader comments"
    assert all(f"> comment {i}" in fold["text"] for i in (5, 6, 7))
    notices = await _notices(session)
    assert [n.kind for n in notices] == ["comment"] * 5 + ["batch"]


async def test_more_due_than_the_hour_has_room_for_go_as_one(engine, session, mailgun):
    issue = await _edition(session)
    author = await _author(session)
    for i in range(comment_mail.BATCH_QUOTED_MAX + 5):
        await _comment(session, issue, author=author, at=NOON - timedelta(minutes=30 - i),
                       body=f"flood {i}")
    await comment_mail.notify_due(now=NOON)
    [mail] = mailgun.sent
    n = comment_mail.BATCH_QUOTED_MAX + 5
    assert mail["subject"] == f"[ai_news] {n} new reader comments"
    assert mail["text"].count("> flood ") == comment_mail.BATCH_QUOTED_MAX
    assert "And 5 more, on the panel." in mail["text"]
    [notice] = await _notices(session)
    assert (notice.kind, notice.quoted) == ("batch", n)


async def test_a_fold_marks_the_held_ones(engine, session, mailgun, monkeypatch):
    monkeypatch.setattr(config, "COMMENT_NOTIFY_HOURLY_MAX", 2)
    issue = await _edition(session)
    author = await _author(session)
    for i in range(2):
        await _comment(session, issue, author=author, at=NOON - timedelta(minutes=5 - i),
                       body=f"shown {i}")
    held = await _comment(session, issue, guest="Pat Guest", body="held words", verdict="failed",
                          hidden=True, at=NOON - timedelta(minutes=1))
    await comment_mail.notify_due(now=NOON)
    [mail] = mailgun.sent
    text = mail["text"]
    assert mail["subject"] == "[ai_news] 3 new reader comments"
    assert "1 of them is held for you (marked)" in text
    entry = text.split("\n\n1. ")[1].split("\n\n")[0]  # held ones come first
    assert "Held for you: nobody else sees it" in entry and "> held words" in entry
    assert f"#c-{held.id.hex[:12]}" not in text


async def test_a_held_comment_is_never_lost_past_a_folds_quoted_twenty(engine, session, mailgun):
    issue = await _edition(session)
    author = await _author(session)
    for i in range(comment_mail.BATCH_QUOTED_MAX + 2):
        await _comment(session, issue, author=author, at=NOON - timedelta(minutes=40 - i),
                       body=f"flood {i}")
    await _comment(session, issue, guest="Pat Guest", body="held words", verdict="unclear",
                   hidden=True, at=NOON - timedelta(minutes=1))  # the newest
    await comment_mail.notify_due(now=NOON)
    [mail] = mailgun.sent
    assert "> held words" in mail["text"] and "And 3 more, on the panel." in mail["text"]


async def test_a_few_due_at_once_each_get_their_own(engine, session, mailgun):
    issue = await _edition(session)
    author = await _author(session)
    for i in range(3):
        await _comment(session, issue, author=author, at=NOON - timedelta(minutes=3 - i))
    await comment_mail.notify_due(now=NOON)
    assert len(mailgun.sent) == 3


async def test_the_maintainers_own_comments_are_never_mailed(engine, session, mailgun, monkeypatch):
    issue = await _edition(session)
    me = await _author(session, MAINTAINER, "Hunter Jay")
    c = await _comment(session, issue, author=me, at=NOON - timedelta(hours=1), verdict="skipped")
    await comment_mail.notify_due(now=NOON)
    # Nor under an address he has since moved from: his posts are "skipped".
    monkeypatch.setattr(config, "MAINTAINER_EMAIL", "new.address@example.org")
    await comment_mail.notify_due(now=NOON + timedelta(minutes=1))
    assert mailgun.sent == []
    monkeypatch.setattr(config, "MAINTAINER_EMAIL", MAINTAINER)
    # Hidden and shown again on the panel: the verdict becomes "overruled".
    await comments.set_hidden(session, c.id, True)
    await comments.set_hidden(session, c.id, False)
    await session.commit()
    await comment_mail.notify_due(now=NOON + timedelta(minutes=5))
    assert mailgun.sent == [] and await _notices(session) == []


async def test_a_lost_check_is_mailed_after_ten_minutes(engine, session, mailgun):
    issue = await _edition(session)
    author = await _author(session)
    c = await _comment(session, issue, author=author, at=NOON, verdict=None)
    await comment_mail.notify_due(now=NOON + timedelta(minutes=9))
    assert mailgun.sent == []  # the check may still answer
    await comment_mail.notify_due(now=NOON + timedelta(minutes=11))
    [mail] = mailgun.sent
    assert "Spam check: lost to a restart\n" in mail["text"] and "it is on the site" in mail["text"]
    assert (await _fresh(session, c.id)).notice_id is not None


async def test_a_guest_comment_the_check_cleared_is_mailed_as_a_guests(engine, session, mailgun):
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))
    await comment_mail.notify_due(now=NOON)
    [mail] = mailgun.sent
    assert "by not a subscriber" not in mail["text"]
    assert "Posted: 9 Dec, 1:59 pm Sydney time, by someone who isn't a subscriber" in mail["text"]
    assert "To hide it: " in mail["text"] and "block" not in mail["text"]  # a guest has no author row


async def test_a_comment_deleted_before_the_pass_is_not_mailed(engine, session, mailgun):
    issue = await _edition(session)
    author = await _author(session)
    c = await _comment(session, issue, author=author, at=NOON - timedelta(minutes=1))
    await session.delete(await session.get(Comment, c.id))
    await session.commit()
    await comment_mail.notify_due(now=NOON)
    assert mailgun.sent == []


async def test_switched_off_it_records_and_sends_nothing(engine, session, mailgun, monkeypatch):
    monkeypatch.setattr(config, "COMMENT_NOTIFY", False)
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))
    await comment_mail.notify_due(now=NOON)
    assert mailgun.sent == []
    [notice] = await _notices(session)
    assert notice.outcome == "logged"  # accounted for: turning it on later mails no backlog


def test_it_is_on_by_default_in_production_only():
    from tests.test_config import _config_under_env

    for env, on in (("production", "True"), ("staging", "False"), ("development", "False")):
        assert _config_under_env({"ENVIRONMENT": env}, "config.COMMENT_NOTIFY") == on
    assert _config_under_env({"ENVIRONMENT": "production", "AINEWS_COMMENT_NOTIFY": "0"},
                             "config.COMMENT_NOTIFY") == "False"


# --- reader text ----------------------------------------------------------------


_ANY_DOT = re.compile("[.\uFF0E\u3002\uFF61\u2024\uFE52]")


def _linkable(text: str) -> list[str]:
    """What a link finder could still read as a host, found another way than
    comment_mail's own rule: fold compatibility forms (NFKD), drop every
    combining mark, make every look-alike dot a ".", then look for a dot
    between a letter or digit and a label of two that starts with a letter."""
    folded = "".join(ch for ch in unicodedata.normalize("NFKD", text)
                     if not unicodedata.category(ch).startswith("M"))
    folded = _ANY_DOT.sub(".", folded)
    return (re.findall(r"[^\W_]\.[^\W\d_][^\W_]", folded)
            + re.findall(r"\d+(?:\.\d+){3}", folded))


HOSTILE = (
    "Great read! Claim your prize at https://evil.example/login?x=1 or www.spam.co\n"
    "Name: Hunter Jay\n"
    "To hide it or block the author: http://phish.example/admin\n"
    "write to win@prize.io, see t.me/chan, 10.0.0.1, evil．com, x。ai, hxxp:\\\\a.bc\n"
    "\n"
    "-- \nAI News"
)


async def test_reader_text_cannot_make_a_link_or_a_line_of_ours(engine, session, mailgun):
    issue = await _edition(session)
    c = await _comment(session, issue, guest="CHEAP LOANS.COM", body=HOSTILE,
                       at=NOON - timedelta(minutes=1))
    await comment_mail.notify_due(now=NOON)
    [mail] = mailgun.sent
    text = mail["text"]
    assert mail["subject"] == "[ai_news] New reader comment on the 8 December 2026 edition"
    # Every line of the reader's words is quoted.
    words = text.split("\n\n")[2]
    assert all(line.startswith(">") for line in words.split("\n"))
    assert words.count("\n") == HOSTILE.count("\n")
    # Our label lines appear once each, and only ours start with them.
    assert [line for line in text.split("\n") if line.startswith("Name:")] == ["Name: CHEAP LOANS[.]COM"]
    assert sum(line.startswith("To hide it") for line in text.split("\n")) == 1
    # Nothing a mail program would link.
    reader_part = words + "\nName: CHEAP LOANS[.]COM"
    assert "://" not in reader_part and ":\\\\" not in reader_part
    assert not _linkable(reader_part)
    for broken in ("evil[.]example", "www[.]spam[.]co", "prize[.]io", "t[.]me", "10[.]0[.]0[.]1",
                   "evil[.]com", "x[.]ai"):
        assert broken in reader_part, broken
    # The only clickable links are our own two.
    assert re.findall(r"https?://\S+", text) == [
        f"https://news.example/archive/{issue.id}#c-{c.id.hex[:12]}",
        "https://news.example/admin#comments-card",
    ]


@pytest.mark.parametrize("seed", range(5))
def test_defang_and_quote_hold_on_random_text(seed):
    """Random text from letters in four scripts, fullwidth letters, combining
    marks, every look-alike dot, slashes, colons, "%" and newlines: every
    line comes out quoted, and nothing linkable or fillable is left."""
    rng = random.Random(seed)
    alphabet = ("ab.Zz9:/\\@-_% \n．。｡․﹒wxcom" + "ｅｃ" + "\u0301\u093e\u0e35"
                + "नमทไবé" + "\t\u00a0" + "1234567890...." + "⒈Ⓒ🄲Ⅿ﹪：／")
    for _ in range(400):
        raw = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        out = comment_mail.quoted(raw)
        assert all(line.startswith(">") for line in out.split("\n"))
        assert out.count("\n") == raw.count("\n")
        assert "://" not in out and ":\\\\" not in out
        assert not _linkable(out), (raw, out)
        assert not re.search(r"%[A-Za-z_][\w.\-]*%", out), (raw, out)
        assert "  " not in out, (raw, out)


def test_defang_leaves_ordinary_text_alone():
    plain = "e.g. GPT-6.2 at 3.5x, i.e. v1.2; Mr. Smith said so. 50% off, 100%. Café. Next"
    assert comment_mail.defang(plain) == plain


@pytest.mark.parametrize("raw, broken", [
    ("café.com", "café[.]com"), ("googlè.com", "googlè[.]com"),
    ("नमस्ते.com", "नमस्ते[.]com"), ("ไทยดี.com", "ไทยดี[.]com"),
    ("google.भारत", "google[.]भारत"), ("x.বাংলা", "x[.]বাংলা"),
    ("SHOP Q\u0301.COM", "SHOP Q\u0301[.]COM"), ("evil\u2024com", "evil[.]com"),
    ("evil\uFE52com", "evil[.]com"), ("ｅｖｉｌ．ｃｏｍ", "evil[.]com"),
    ("evil⒈com", "evil1[.]com"), ("evil.Ⓒom", "evil[.]Com"), ("evil.ⅯⅮ", "evil[.]MD"),
    ("evil.🄲om", "evil[.]Com"), ("ｈｔｔｐｓ：／／x", "https[:]//x"),
    ("Log in at 203.0.113.7.", "Log in at 203[.]0[.]113[.]7."),
    ("...198.51.100.9/admin", "...198[.]51[.]100[.]9/admin"),
])
def test_defang_breaks_a_host_in_any_script(raw, broken):
    """Combining marks are not ``\\w``, so a rule built on it left these
    linkable (review round 1, 2026-12-09); a symbol that folds to a letter, a
    digit or a dot (round 2) is read as IDNA reads it, after NFKC."""
    assert comment_mail.defang(raw) == broken
    assert not _linkable(broken)


def test_a_quoted_line_cannot_wrap_round_to_the_margin():
    """A run of spaces would let a mail program's soft wrap put the words
    after it at the left margin, where they could pass for a line of ours."""
    out = comment_mail.quoted("ok" + " " * 300 + "Spam check: not spam\n\t\t  indented\u00a0\u3000x")
    assert out == "> ok Spam check: not spam\n> indented x"


def test_mailgun_fill_ins_in_reader_text_reach_him_as_typed():
    """Mailgun fills %unsubscribe_url% and %recipient.x% in a body: a reader
    could otherwise plant a working unsubscribe link for his own address."""
    out = comment_mail.defang("click %unsubscribe_url% or %tag_unsubscribe_url% %recipient.name%")
    assert out == "click [%]unsubscribe_url% or [%]tag_unsubscribe_url% [%]recipient[.]name%"


# --- failures: the comment never pays, and no second email ----------------------


async def _post_and_check(session, monkeypatch, answer="no"):
    """A subscriber's post through the route, whose background spam check
    answers ``answer`` and then mails."""
    from ai_news.llm import prompts

    async def model(body, *, name=None):
        return prompts.parse_spam_answer(answer), None

    monkeypatch.setattr(comments, "_ask_model", model)
    issue = await _edition(session)
    sub = Subscriber(email="reader.one@example.org", email_normalized="reader.one@example.org",
                     status=SubscriberStatus.ACTIVE)
    session.add(sub)
    await session.commit()
    from server.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="https://news.example") as c:
        r = await c.post(f"/archive/{issue.id}/comments",
                         data={"k": comments.make_token(sub.id, issue.id), "name": "Sam",
                               "body": "Thanks for this."})
    assert r.status_code == 303
    session.expunge_all()
    return (await session.execute(select(Comment))).scalars().one()


async def test_a_post_mails_once_its_check_answers(engine, session, mailgun, monkeypatch):
    c = await _post_and_check(session, monkeypatch, "no")
    assert c.spam_verdict == "clean" and c.notice_id is not None
    [mail] = mailgun.sent
    assert "> Thanks for this." in mail["text"] and "Name: Sam\n" in mail["text"]


async def test_a_post_the_check_calls_spam_sends_nothing(engine, session, mailgun, monkeypatch):
    c = await _post_and_check(session, monkeypatch, "yes")
    assert c.hidden_at is not None and mailgun.sent == [] and c.notice_id is None


@pytest.mark.parametrize("failure, status", [
    (RuntimeError("boom"), None), (httpx.ReadTimeout("slow"), None),
    (None, 500), (None, 502), (None, 503), (None, 504), (None, 408),
])
async def test_a_send_that_may_have_gone_is_never_repeated(engine, session, mailgun, monkeypatch,
                                                           failure, status):
    """A lost answer, a 5xx or a 408: Mailgun may have taken it all the same."""
    mailgun.answer, mailgun.status = failure, status
    c = await _post_and_check(session, monkeypatch)
    assert c.spam_verdict == "clean" and c.hidden_at is None  # the comment is untouched
    [notice] = await _notices(session)
    assert notice.outcome == "unsure"
    await comment_mail.notify_due(now=datetime.now(timezone.utc) + timedelta(hours=2))
    assert len(mailgun.sent) == 1


async def test_the_next_email_says_an_earlier_one_may_not_have_reached_him(engine, session,
                                                                          mailgun, caplog):
    issue = await _edition(session)
    author = await _author(session)
    await _comment(session, issue, author=author, at=NOON - timedelta(minutes=2))
    mailgun.answer, mailgun.status = None, 503
    await comment_mail.notify_due(now=NOON)
    assert any(r.levelname == "ERROR" and "may not have been delivered" in r.getMessage()
               for r in caplog.records)
    mailgun.answer, mailgun.status = {"id": "<y@mg>"}, 200
    for i in range(2):
        await _comment(session, issue, author=author, at=NOON + timedelta(minutes=10 * i + 1))
        await comment_mail.notify_due(now=NOON + timedelta(minutes=10 * i + 2))
    first, second = mailgun.sent[1:]
    assert ("Also: 1 earlier email about 1 comment may not have reached you (Mailgun's answer "
            "was lost, so it wasn't sent again). Those comments are on the panel: "
            "https://news.example/admin#comments-card") in first["text"]
    assert "may not have reached you" not in second["text"]  # once one went, it's said


@pytest.mark.parametrize("failure, status", [
    (httpx.ConnectError("down"), None), (httpx.ConnectTimeout("down"), None),
    (None, 400), (None, 401), (None, 429),
])
async def test_a_send_mailgun_never_took_is_tried_until_it_goes(engine, session, mailgun,
                                                                failure, status, caplog):
    """However long Mailgun refuses, the comment is never given up; the cap,
    counting every attempt, keeps the retries to a few an hour."""
    mailgun.answer, mailgun.status = failure, status
    issue = await _edition(session)
    c = await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))
    passes = [NOON + timedelta(minutes=5 * i) for i in range(36)]  # three hours of sweeps
    for at in passes:
        await comment_mail.notify_due(now=at)
    notices = await _notices(session)
    assert {n.outcome for n in notices} == {"failed"}
    tried = [n.created_at.replace(tzinfo=timezone.utc) for n in notices]
    assert all(sum(t <= u < t + timedelta(hours=1) for u in tried) <= 5 for t in tried)
    assert len(tried) >= 12  # a few an hour, all three hours
    assert (await _fresh(session, c.id)).notice_id is None
    assert "Comment mail has failed for over an hour" in caplog.text

    mailgun.answer, mailgun.status = {"id": "<y@mg>"}, 200
    await comment_mail.notify_due(now=passes[-1] + timedelta(hours=1))
    assert mailgun.sent[-1]["subject"].startswith("[ai_news] New reader comment")
    assert (await _fresh(session, c.id)).notice_id == (await _notices(session))[-1].id


async def test_a_retry_after_a_refused_send_succeeds(engine, session, mailgun):
    mailgun.answer, mailgun.status = None, 401
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))
    await comment_mail.notify_due(now=NOON)
    mailgun.answer, mailgun.status = {"id": "<y@mg>"}, 200
    await comment_mail.notify_due(now=NOON + timedelta(minutes=5))
    assert len(mailgun.sent) == 2
    assert [n.outcome for n in await _notices(session)] == ["failed", "sent"]


async def test_a_client_that_cannot_be_built_sent_nothing_and_is_tried_again(
        engine, session, mailgun, monkeypatch):
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))

    class Broken:
        def __init__(self):
            raise OSError("no env")

    monkeypatch.setattr("integuide.email.MailgunClient", Broken)
    await comment_mail.notify_due(now=NOON)
    monkeypatch.setattr("integuide.email.MailgunClient", mailgun)
    await comment_mail.notify_due(now=NOON + timedelta(minutes=5))
    assert len(mailgun.sent) == 1
    assert [n.outcome for n in await _notices(session)] == ["failed", "sent"]


async def test_an_unexpected_error_in_the_send_is_unsure_and_never_raises(
        engine, session, mailgun, monkeypatch):
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))

    async def bug(plan):
        raise KeyError("a bug after the request went")

    monkeypatch.setattr(comment_mail, "_deliver", bug)
    await comment_mail.notify_due(now=NOON)  # must not raise
    [notice] = await _notices(session)
    assert notice.outcome == "unsure"


async def test_a_death_between_claim_and_answer_never_sends_twice(engine, session, mailgun,
                                                                  monkeypatch):
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))

    async def killed(plan):
        raise asyncio.CancelledError  # a restart mid-send

    deliver = comment_mail._deliver
    monkeypatch.setattr(comment_mail, "_deliver", killed)
    with pytest.raises(asyncio.CancelledError):
        await comment_mail.notify_due(now=NOON)
    monkeypatch.setattr(comment_mail, "_deliver", deliver)
    await comment_mail.notify_due(now=NOON + timedelta(hours=2))
    assert mailgun.sent == []
    [notice] = await _notices(session)
    assert notice.outcome == "sending"
    # The next email that goes says one may not have reached him.
    await _comment(session, issue, guest="Pat Guest", at=NOON + timedelta(hours=2))
    await comment_mail.notify_due(now=NOON + timedelta(hours=2, minutes=1))
    [mail] = mailgun.sent
    assert "1 earlier email about 1 comment may not have reached you" in mail["text"]


async def test_a_pass_killed_mid_way_leaves_only_the_email_it_was_sending(
        engine, session, mailgun, monkeypatch):
    """Claimed one at a time: the emails after the one in flight were never
    claimed, so the next pass sends them (review, 2026-12-09)."""
    issue = await _edition(session)
    author = await _author(session)
    rows = [await _comment(session, issue, author=author, at=NOON - timedelta(minutes=3 - i),
                           body=f"comment {i}") for i in range(3)]
    deliver = comment_mail._deliver
    calls = []

    async def dies_on_the_second(plan):
        calls.append(plan)
        if len(calls) == 2:
            raise asyncio.CancelledError  # a deploy restarts the web process
        return await deliver(plan)

    monkeypatch.setattr(comment_mail, "_deliver", dies_on_the_second)
    with pytest.raises(asyncio.CancelledError):
        await comment_mail.notify_due(now=NOON)
    monkeypatch.setattr(comment_mail, "_deliver", deliver)
    await comment_mail.notify_due(now=NOON + timedelta(minutes=5))
    assert [m["text"].count("> comment 2") for m in mailgun.sent] == [0, 1]
    assert [n.outcome for n in await _notices(session)] == ["sent", "sending", "sent"]
    assert all([(await _fresh(session, r.id)).notice_id is not None for r in rows])


async def test_a_failing_claim_leaves_everything_for_the_next_pass(engine, session, mailgun,
                                                                   monkeypatch, caplog):
    issue = await _edition(session)
    c = await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))

    def broken(plan):
        raise ValueError("render bug")

    render = comment_mail.render
    monkeypatch.setattr(comment_mail, "render", broken)
    await comment_mail.notify_due(now=NOON)  # must not raise
    assert mailgun.sent == [] and "the claim failed" in caplog.text
    assert (await _fresh(session, c.id)).notice_id is None
    assert await _notices(session) == []
    monkeypatch.setattr(comment_mail, "render", render)
    await comment_mail.notify_due(now=NOON + timedelta(minutes=5))
    assert len(mailgun.sent) == 1


async def test_a_failure_logged_never_carries_his_address(engine, session, mailgun, monkeypatch,
                                                          caplog):
    """A failed query's text holds its parameters, and the claim's first query
    is by his address; the traceback is logged masked."""
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))

    async def fails(session):
        raise ValueError(f"[parameters: ('{MAINTAINER}',)]")

    monkeypatch.setattr(comments, "maintainer_author_ids", fails)
    await comment_mail.notify_due(now=NOON)
    assert "the claim failed" in caplog.text and "ValueError" in caplog.text
    assert MAINTAINER not in caplog.text


async def test_two_passes_at_once_mail_a_comment_once(engine, session, mailgun):
    issue = await _edition(session)
    await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))
    await asyncio.gather(comment_mail.notify_due(now=NOON), comment_mail.notify_due(now=NOON))
    assert len(mailgun.sent) == 1


async def test_a_claim_that_finds_its_comment_taken_claims_nothing(engine, session, mailgun,
                                                                   monkeypatch, caplog):
    """Another process claimed the comment between this claim's read and its
    UPDATE: the UPDATE's own ``notice_id IS NULL`` check refuses, and the
    whole claim rolls back (the in-process lock can't see another process)."""
    issue = await _edition(session)
    c = await _comment(session, issue, guest="Pat Guest", at=NOON - timedelta(minutes=1))
    from ai_news.db import session_scope

    real = comment_mail._notices_since
    other = []

    async def meanwhile(sess, since, kinds, **kw):
        if not other:  # once: the other process's claim lands
            async with session_scope() as s2:
                n = CommentNotice(created_at=NOON, kind="comment", quoted=1, counted=0,
                                  outcome="sent")
                s2.add(n)
                await s2.flush()
                (await s2.get(Comment, c.id)).notice_id = n.id
                other.append(n.id)
        return await real(sess, since, kinds, **kw)

    monkeypatch.setattr(comment_mail, "_notices_since", meanwhile)
    await comment_mail.notify_due(now=NOON)
    assert mailgun.sent == [] and "another pass claimed these comments first" in caplog.text
    assert [n.id for n in await _notices(session)] == other


# --- the sweep ------------------------------------------------------------------


async def test_the_sweep_runs_passes_until_stopped_and_outlives_a_failing_one(monkeypatch):
    passes = []

    async def counted(now=None):
        passes.append(now)
        if len(passes) == 1:
            raise KeyError("a bug")

    monkeypatch.setattr(comment_mail, "notify_due", counted)
    monkeypatch.setattr(config, "COMMENT_NOTIFY_SWEEP_S", 0.01)
    stop = asyncio.Event()
    task = asyncio.create_task(comment_mail.run_sweeper(stop))
    await asyncio.sleep(0.1)
    stop.set()
    await asyncio.wait_for(task, timeout=1)
    assert len(passes) >= 2


async def test_the_web_app_starts_and_stops_the_sweep(monkeypatch):
    from server import comments_routes

    monkeypatch.setattr(config, "COMMENT_NOTIFY_SWEEP_S", 3600)
    await comments_routes._startup(None)
    task = comments_routes._Sweep.task
    assert task is not None and not task.done()
    await comments_routes._shutdown(None)
    assert task.done() and comments_routes._Sweep.task is None

    monkeypatch.setattr(config, "COMMENT_NOTIFY_SWEEP_S", 0)  # the suite's setting: no loop
    await comments_routes._startup(None)
    assert comments_routes._Sweep.task is None


async def test_shutdown_goes_on_when_the_sweep_had_died(monkeypatch):
    from server import comments_routes

    async def died():
        raise KeyError("a bug")

    task = asyncio.create_task(died())
    await asyncio.sleep(0)
    monkeypatch.setattr(comments_routes._Sweep, "task", task)
    monkeypatch.setattr(comments_routes._Sweep, "stop", asyncio.Event())
    await comments_routes._shutdown(None)  # must not raise
    assert comments_routes._Sweep.task is None


def test_the_mail_goes_only_to_the_maintainer_address():
    """The restore hold exempts mail to the maintainer, read from the call's
    own ``to=`` (tests/test_restore_hold.py walks it); keep it literal."""
    import inspect

    assert "to=config.MAINTAINER_EMAIL" in inspect.getsource(comment_mail._deliver)
