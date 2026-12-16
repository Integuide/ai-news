"""The maintainer's morning: a preview and its notices he can act on from a phone.

The preview and its reply path are the maintainer's real daily path, read on
a phone. Each test pins a sentence
those emails say against the code path it describes.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_news import anomalies, config
from ai_news.llm import provider as llm_provider
from ai_news.llm.provider import ReviseResult, RevisedItem, StubProvider
from ai_news.models import (
    Issue, IssueStatus, Item, ItemStatus, ReviewComment, Subscriber, SubscriberStatus,
)
from ai_news.pipeline import review
from tests.test_review import _assembled_issue, _FailingReviseProvider, _FakeMailgun

_ROOT = Path(__file__).resolve().parent.parent


class _CountingFailingRevise(_FailingReviseProvider):
    def __init__(self):
        self.calls = 0

    async def revise(self, data, *, toolkit=None):
        self.calls += 1
        return await super().revise(data, toolkit=toolkit)


async def _held_issue(session, monkeypatch, *, provider=None):
    """An IN_REVIEW issue whose one reply just failed to apply: (issue, alert mail)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 2)
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)
    issue.review_token = "tok"
    session.add(Subscriber(email="s@x.com", email_normalized="s@x.com",
                           status=SubscriberStatus.ACTIVE))
    session.add(ReviewComment(
        issue_id=issue.id, body="drop item 2",
        created_at=datetime.now(timezone.utc) - timedelta(minutes=30),
    ))
    await session.flush()
    fake = _FakeMailgun()
    rc = await review.finalize_issue(
        session, issue, provider=provider or _CountingFailingRevise(), client=fake,
    )
    assert rc == -2 and len(fake.sent) == 1
    return issue, fake.sent[0]


# --- 1. the held-revise alert -------------------------------------------------


async def test_held_alert_leads_with_the_decision_and_needs_no_shell(session, monkeypatch):
    """The alert is read on a phone: what happened first, then the three things
    he can do in the order he would try them, the technical reason last. It
    used to offer only `python scripts/run_daily.py --finalize` (root SSH) and
    a bare `/admin` path."""
    _, mail = await _held_issue(session, monkeypatch)
    body = mail["text"]
    assert "HELD" in mail["subject"]
    # Its edition's token: by the tokenless fallback a reply to it would land
    # on the newest edition in review, another day's once a later preview went.
    assert mail["subject"].endswith(" [ai-news#tok]")
    assert "reply again, to this email or the preview (any text)" in body
    assert body.startswith("HELD")
    assert "NOT been sent" in body and "still queued" in body
    assert "run_daily" not in body and "--finalize" not in body
    order = [body.index(s) for s in (
        "1. To retry now", "2. If you do nothing", "3. To send it WITHOUT",
        "Technical reason:",
    )]
    assert order == sorted(order)
    assert "https://news.example/admin" in body
    assert body.rstrip().endswith("(simulated parse failure).")


async def test_held_alert_retry_by_reply_is_what_the_code_does(session, monkeypatch):
    """Sentence 1: a fresh reply re-arms the retry, which runs with every
    queued reply on the first tick after reply + REVIEW_REPLY_GRACE_MINUTES,
    before the review deadline and (since 2026-12-05) after it too."""
    prov = _CountingFailingRevise()
    issue, mail = await _held_issue(session, monkeypatch, provider=prov)
    # The ticks below are minutes after the real clock. From 15:53 Sydney a
    # reply's grace would run past the day's last catch-up tick, where the cap
    # (its own test: test_review.py) makes the retry due at once, so this test
    # failed every evening. Here only the reply's grace times it.
    monkeypatch.setattr(review, "_LAST_CATCHUP_TICK_LOCAL", "")
    assert ("The retry is due within 2 minutes of your reply and runs on the "
            "next send tick after that") in mail["text"]
    assert review._CATCHUP_TICKS_LOCAL in mail["text"]
    assert prov.calls == 2          # every failing pass is two attempts: the try and its one retry

    async def tick():
        return await review.finalize_due_reviews(
            session=session, provider=prov, client=_FakeMailgun(), catchup=True)

    # Held: the catch-up ticks leave it alone.
    assert await tick() == [] and prov.calls == 2

    # An early-morning hold: the review deadline is still ahead, so the reply's
    # grace is what times the retry.
    now = datetime.now(timezone.utc)
    issue.review_sent_at = now - timedelta(minutes=10)
    reply = await review.record_reply(session, token="tok", sender="m@x.com", body="retry")
    reply.created_at = now
    await session.flush()
    monkeypatch.setattr(review, "_utcnow", lambda: now + timedelta(seconds=60))
    assert (await tick())[0]["sent_to"] == -1 and prov.calls == 2   # inside the grace
    monkeypatch.setattr(review, "_utcnow", lambda: now + timedelta(seconds=121))
    assert (await tick())[0]["sent_to"] == -2 and prov.calls == 4   # the first tick past it

    # Held again. Past the review deadline the reply's grace still times the
    # retry, so a second email a minute later rides the same pass.
    assert issue.revise_alert_sent_at is not None
    issue.review_sent_at = now - timedelta(minutes=120)
    reply = await review.record_reply(session, token="tok", sender="m@x.com", body="again")
    reply.created_at = now + timedelta(seconds=130)
    await session.flush()
    monkeypatch.setattr(review, "_utcnow", lambda: now + timedelta(seconds=131))
    assert (await tick())[0]["sent_to"] == -1 and prov.calls == 4   # inside the grace
    monkeypatch.setattr(review, "_utcnow", lambda: now + timedelta(seconds=251))
    assert (await tick())[0]["sent_to"] == -2 and prov.calls == 6


def _next_send_tick(t: datetime) -> datetime:
    """The first catch-up tick at or after ``t`` (a Sydney wall-clock time
    between 07:00 and 15:55): every minute before 10:00, every 5 from then,
    as test_held_alert_names_the_real_button_and_timers pins to the unit."""
    step = 1 if t.hour < 10 else 5
    tick = t.replace(second=0, microsecond=0)
    while tick < t or tick.minute % step:
        tick += timedelta(minutes=1)
    return tick


@pytest.mark.parametrize("hh, mm, ss, tick_hhmm", [
    (7, 40, 30, "07:43"),    # due 07:42:30, the tick is 2.5 minutes after the reply
    (10, 1, 0, "10:05"),     # past the deadline: due at once, the tick 4 minutes on
    (12, 6, 0, "12:10"),
])
async def test_held_alert_promises_the_due_time_not_the_tick(
    session, monkeypatch, hh, mm, ss, tick_hhmm,
):
    """Reply + grace is when the retry becomes DUE; it runs on the first tick
    at or after that. The alert used to promise the retry "at most 2 minutes
    after your reply", which the ticks miss by up to a minute before 10:00
    and up to five after. It now promises only the due time and names the
    tick."""
    _, mail = await _held_issue(session, monkeypatch)
    step = mail["text"][mail["text"].index("1. To retry now"):mail["text"].index("2. If you")]
    assert "at most" not in step
    assert "is due within 2 minutes of your reply" in step
    assert "runs on the next send tick after that" in step

    # Prod's clock: a 06:50 preview, the 08:30 replied floor, 2 minutes' grace.
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    day = datetime(2026, 11, 11, tzinfo=config.EDITORIAL_TZ)
    reply = day.replace(hour=hh, minute=mm, second=ss)
    due = review._review_deadline(day.replace(hour=6, minute=50), has_reply=True,
                                  last_reply_at=reply)
    grace = timedelta(minutes=config.REVIEW_REPLY_GRACE_MINUTES)
    assert due <= reply + grace                              # "due within 2 minutes": true
    tick = _next_send_tick(max(due, reply).astimezone(config.EDITORIAL_TZ))
    assert tick.strftime("%H:%M") == tick_hhmm
    assert tick - reply > grace                              # "at most 2 minutes": was false


async def test_held_alert_do_nothing_is_what_the_code_does(session, monkeypatch):
    """Sentence 2: with no new reply only the primary (non-catch-up) finalize
    retries, and a second failure sends no second alert."""
    prov = _CountingFailingRevise()
    issue, mail = await _held_issue(session, monkeypatch, provider=prov)
    assert f"the next {review._PRIMARY_FINALIZE_LOCAL} Sydney finalize" in mail["text"]
    assert "no second alert" in mail["text"]

    quiet = _FakeMailgun()
    assert await review.finalize_due_reviews(
        session=session, provider=prov, client=quiet, catchup=True) == []
    out = await review.finalize_due_reviews(session=session, provider=prov, client=quiet)
    assert out[0]["sent_to"] == -2 and prov.calls == 4
    assert quiet.sent == [] and issue.status == IssueStatus.IN_REVIEW


async def test_held_alert_says_so_when_the_next_tick_retries_by_itself(session, monkeypatch):
    """A reply that landed while the failing revise ran leaves the latch armed
    (ISSUE-4), so 'nothing more is tried until 10:00' would be false: the alert
    says the next tick retries with every reply."""
    class _ReplyLandsMidRevise(_CountingFailingRevise):
        async def revise(self, data, *, toolkit=None):
            if not self.calls:
                await review.record_reply(session, token="tok", sender="m@x.com",
                                          body="and keep item 1 as the lead")
            return await super().revise(data, toolkit=toolkit)

    prov = _ReplyLandsMidRevise()
    issue, mail = await _held_issue(session, monkeypatch, provider=prov)
    assert issue.revise_alert_sent_at is None
    # No second attempt in this pass: it would have run without the new reply.
    assert prov.calls == 1 and "failed twice" not in mail["text"]
    assert "retries by itself" in mail["text"]
    assert "2. If you do nothing" not in mail["text"]
    assert "https://news.example/admin" in mail["text"]


async def test_held_alert_send_without_edits_says_which_edition_the_button_sends(
    session, monkeypatch,
):
    """Sentence 3 names the panel's send-to-all button, which sends the NEWEST
    edition day's edition: the held one only until a newer day's exists. The
    alert used to say flatly that the button sends "it"; followed after the
    next preview, that shipped the next day's edition early and left this one
    held. It now says what the button targets and to check the date its
    confirm names."""
    import server.admin as admin

    issue, mail = await _held_issue(session, monkeypatch)
    body = mail["text"]
    step = body[body.index("3. To send it WITHOUT"):body.index("Technical reason:")]
    assert f"\"{review._PANEL_SEND_ALL_LABEL}\"" in step
    assert "sends the newest edition" in step
    assert f"only if it says {issue.run_date}" in step
    assert "any other date is a different edition, so cancel" in step
    assert "kept on record but not applied" in step

    # What the sentence states, in the code: today the button would send the
    # held edition; once a newer day's edition is in review it sends that one.
    assert (await admin._broadcast_candidate(session)).id == issue.id
    newer = Issue(run_date=issue.run_date + timedelta(days=1), status=IssueStatus.IN_REVIEW,
                  subject="Digest: the next day", item_count=2, review_token="tok-next",
                  review_sent_at=datetime.now(timezone.utc))
    session.add(newer)
    await session.flush()
    assert (await admin._broadcast_candidate(session)).id == newer.id
    # ...and the confirm he is told to read names that date.
    panel = (_ROOT / "server" / "static" / "admin.html").read_text()
    assert "`the ${s.run_date} edition`" in panel


async def test_held_alert_self_retry_variant_carries_the_same_caution(session, monkeypatch):
    class _ReplyLandsMidRevise(_CountingFailingRevise):
        async def revise(self, data, *, toolkit=None):
            if not self.calls:
                await review.record_reply(session, token="tok", sender="m@x.com",
                                          body="and keep item 1 as the lead")
            return await super().revise(data, toolkit=toolkit)

    issue, mail = await _held_issue(session, monkeypatch, provider=_ReplyLandsMidRevise())
    assert "retries by itself" in mail["text"]
    assert "sends the newest edition" in mail["text"]
    assert f"only if it says {issue.run_date}" in mail["text"]


def test_held_alert_names_the_real_button_and_timers():
    """Sentences 2 and 3 quote things that live outside review.py: the panel's
    broadcast button and the two finalize timers. Retime a unit or relabel the
    button and this fails, pointing at the alert text."""
    panel = (_ROOT / "server" / "static" / "admin.html").read_text()
    assert f">{review._PANEL_SEND_ALL_LABEL}</button>" in panel
    primary = (_ROOT / "deploy" / "systemd" / "ainews-finalize.timer").read_text()
    assert f"OnCalendar=*-*-* {review._PRIMARY_FINALIZE_LOCAL}:00 Australia/Sydney" in primary
    ticks = (_ROOT / "deploy" / "systemd" / "ainews-finalize-catchup.timer").read_text()
    assert "OnCalendar=*-*-* 07..09:00/1 Australia/Sydney" in ticks
    assert "OnCalendar=*-*-* 10..15:00/5 Australia/Sydney" in ticks
    assert review._CATCHUP_TICKS_LOCAL == (
        "every minute from 07:00 to 10:00 Sydney, then every 5 minutes to 15:55"
    )
    # The deadline's cap on a reply's grace is that cadence's last tick.
    assert review._LAST_CATCHUP_TICK_LOCAL == "15:55"
    assert review._CATCHUP_TICKS_LOCAL.endswith(review._LAST_CATCHUP_TICK_LOCAL)


# --- 1b. "held" ends where the reply is accepted ------------------------------


async def test_a_held_edition_whose_retry_revises_but_cannot_send_is_no_longer_held(
    session, monkeypatch,
):
    """Held, then the retry (the 10:00 primary, or the panel's "Retry my reply
    and send") applies the reply and Mailgun fails every delivery. The edition
    is now "IN_REVIEW, revised", not held: the latch used to stay set, so the
    Today card said the reply could not be applied (it was), hid the retry
    button, and every catch-up tick skipped the edition until the next 10:00
    primary. It now goes out on the first tick after Mailgun recovers, like
    any ordinary morning's failed send, with no second editor pass."""
    import server.admin as admin
    from ai_news.digest import DigestDeliveryError
    from tests.test_review import _DeadMailgun

    issue, _ = await _held_issue(session, monkeypatch)
    assert issue.revise_alert_sent_at is not None
    prov = _CountingRevise()
    with pytest.raises(DigestDeliveryError):
        await review.finalize_due_reviews(session=session, provider=prov, client=_DeadMailgun())
    await session.rollback()
    await session.refresh(issue)
    assert issue.status == IssueStatus.IN_REVIEW and len(prov.feedback) == 1
    assert issue.revise_alert_sent_at is None

    card = await admin._review_state(session, issue, now=datetime.now(timezone.utc))
    assert card["held"] is False and card["held_why"] is None
    assert card["replies_queued"] == 0 and card["replies_applied"] == 1

    good = _FakeMailgun()
    out = await review.finalize_due_reviews(
        session=session, provider=prov, client=good, catchup=True)
    assert out[0]["sent_to"] == 1 and issue.status == IssueStatus.SENT
    assert len(prov.feedback) == 1                      # the revise was not re-run
    assert "s@x.com" in [m["to"] for m in good.sent]
    assert any("drop item 2" in m["text"] for m in good.sent)   # the ack it was owed


async def test_an_accepted_approval_releases_the_latch_too(session, monkeypatch):
    """The approval path accepts replies through the same stamp. record_reply
    clears the latch for any reply, so a set latch beside an all-approval queue
    takes a hand-edited row; even so, accepted is never also held."""
    from ai_news.digest import DigestDeliveryError
    from tests.test_review import _DeadMailgun

    issue, (c,) = await _replied_issue(session, monkeypatch, "looks good")
    issue.revise_alert_sent_at = datetime.now(timezone.utc)
    await session.flush()
    with pytest.raises(DigestDeliveryError):
        await review.finalize_issue(session, issue, provider=_CountingRevise(),
                                    client=_DeadMailgun())
    await session.rollback()
    await session.refresh(issue)
    await session.refresh(c)
    assert c.processed is True and issue.revise_alert_sent_at is None


# --- 1c. a failed revise is retried once before the hold ------------------------


class _FailsThenRevises(StubProvider):
    """Fails the way ``ClaudeProvider.revise`` reports a failure for the first
    ``failures`` calls, then is the stub editor (which honours "remove item N")."""

    def __init__(self, failures=1, *, failure="ValueError", retryable=True):
        self.failures, self.failure, self.retryable = failures, failure, retryable
        self.inputs: list = []

    async def revise(self, data, *, toolkit=None):
        self.inputs.append(data)
        n = len(self.inputs)
        if n > self.failures:
            return await super().revise(data, toolkit=toolkit)
        return ReviseResult(
            subject=data.subject,
            items=[RevisedItem(item_id=str(it["item_id"]), blurb=it.get("blurb") or "")
                   for it in data.current_items],
            note=f"Couldn't apply your reply automatically (attempt {n}: the model said IGNORE).",
            failed=True, failure=self.failure, retryable=self.retryable,
        )


def _revise_notes(issue):
    """The pass's own account of a failed editor pass (other revise notes aside)."""
    return [n for n in issue.ops_notes or [] if "the editor pass failed" in n["message"]]


async def test_a_failed_revise_is_retried_once_in_the_same_pass_and_a_good_retry_sends(
    session, monkeypatch,
):
    """One failed editor pass used to hold the edition at once: an alert on his
    phone, and nothing sent until a later tick or a new reply. Most such
    failures are one bad answer, so the pass runs once more first, from the
    very input the first attempt had. A good retry is an ordinary morning: the
    edition and its ack go out, nothing is held, and the ack says it happened
    (under a stage of its own: a `revise:` line makes the ack warn of a dropped
    story, and none was)."""
    issue, (c,) = await _replied_issue(session, monkeypatch, "please remove item 3")
    prov, fake = _FailsThenRevises(), _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=prov, client=fake)

    assert len(prov.inputs) == 2 and prov.inputs[0] is prov.inputs[1]
    assert sent == 1 and issue.status == IssueStatus.SENT and issue.item_count == 2
    assert c.processed is True and issue.revise_alert_sent_at is None
    assert [m["to"] for m in fake.sent] == ["s@x.com", "m@x.com"]   # digest + ack, no alert
    (note,) = _revise_notes(issue)
    assert note["stage"] == "revise-retry"
    assert "first attempt (ValueError)" in note["message"]
    assert "retry succeeded" in note["message"]
    assert "IGNORE" not in note["message"] and "held" not in note["message"]
    ack = fake.sent[1]["text"]
    assert "revise-retry: the editor pass failed on its first attempt" in ack
    assert "dropped story" not in ack


async def test_a_revise_that_fails_twice_holds_and_says_it_was_tried_twice(session, monkeypatch):
    issue, (c,) = await _replied_issue(session, monkeypatch, "please remove item 2")
    prov, fake = _FailsThenRevises(failures=2), _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=prov, client=fake) == -2

    assert len(prov.inputs) == 2
    assert issue.status == IssueStatus.IN_REVIEW and issue.item_count == 3
    assert c.processed is False and issue.revise_alert_sent_at is not None
    (mail,) = fake.sent
    assert mail["to"] == "m@x.com" and "HELD" in mail["subject"]
    lead = mail["text"].split("\n\n")[0]
    assert "the editor pass failed twice" in lead and "retried once" in lead
    reason = mail["text"][mail["text"].index("Technical reason:"):]
    assert "attempt 2: the model said IGNORE" in reason
    assert "attempt 1: the model said IGNORE" in reason
    (note,) = _revise_notes(issue)
    assert note["stage"] == "revise"
    assert "failed twice" in note["message"] and "edition was held" in note["message"]
    assert "(ValueError, then ValueError)" in note["message"]
    assert "IGNORE" not in note["message"]

    # Held as before: the ticks leave it alone and nobody is mailed again.
    quiet = _FakeMailgun()
    assert await review.finalize_due_reviews(
        session=session, provider=prov, client=quiet, catchup=True) == []
    assert len(prov.inputs) == 2 and quiet.sent == []


@pytest.mark.parametrize("why, retryable, budget_s, said", [
    ("an account rejection or a refused request repeats", False, None,
     "a second attempt would fail the same way"),
    ("a failure that took a timeout to arrive is not waited for twice", True, 0,
     "the first attempt took"),
])
async def test_a_failure_a_retry_cannot_fix_holds_after_one_attempt(
    session, monkeypatch, why, retryable, budget_s, said,
):
    if budget_s is not None:
        monkeypatch.setattr(review, "_REVISE_RETRY_WITHIN_S", budget_s)
    issue, _ = await _replied_issue(session, monkeypatch, "please remove item 2")
    prov, fake = _FailsThenRevises(failure="LLMAccountError", retryable=retryable), _FakeMailgun()
    assert await review.finalize_issue(session, issue, provider=prov, client=fake) == -2
    assert len(prov.inputs) == 1, why
    (mail,) = fake.sent
    assert "failed twice" not in mail["text"]
    (note,) = _revise_notes(issue)
    assert note["stage"] == "revise" and "was not retried" in note["message"]
    assert said in note["message"] and "edition was held" in note["message"]
    assert "(LLMAccountError)" in note["message"]


def test_the_retry_budget_sits_between_a_real_revise_and_one_call_timeout():
    """Only a first attempt that failed inside the budget is retried, which is
    what bounds a pass: a timeout takes the provider's whole per-call ceiling
    to arrive, so no timed-out attempt is ever run again, and the longest real
    revise on record (17 minutes) still is."""
    assert 17 * 60 < review._REVISE_RETRY_WITHIN_S < llm_provider._LLM_TIMEOUT_S


@pytest.mark.parametrize("exc, retryable", [
    (ValueError("revise response was not a JSON object"), True),
    (RuntimeError("tool loop did not converge within 8 turns"), True),
    (RuntimeError("fallback model claude-opus-4-8 also refused the request"), True),
    (llm_provider.LLMAccountError("Anthropic account cannot serve requests"), False),
])
def test_which_revise_failures_a_second_attempt_can_fix(exc, retryable):
    assert llm_provider._revise_retryable(exc) is retryable


@pytest.mark.parametrize("status, retryable", [
    (400, False), (404, False), (413, False), (422, False),
    (408, True), (409, True), (429, True), (500, True), (529, True),
])
def test_a_request_the_api_refused_is_not_sent_again(status, retryable):
    """A 4xx about the request itself already went to the fallback model
    (`_create_checked` fails over on it), so two models refused it."""
    from tests.test_llm import _status_error

    assert llm_provider._revise_retryable(_status_error(status)) is retryable


# --- 2. the banner says up front what the edition is and whether the run was healthy


_DEADLINE = datetime(2026, 8, 5, 22, 0, tzinfo=timezone.utc)
_STUB_NOTE = {
    "stage": "assembly", "count": 1, "at": "2026-08-04 20:31 UTC",
    "message": "assembly call failed; today's issue was assembled by the "
               "deterministic fallback (top-N by score, stub blurbs)",
}
_FETCH_NOTE = {"stage": "fetch", "count": 2, "at": "2026-08-04 20:02 UTC",
               "message": "GET example.com failed: HTTP 403"}


def _edition(**kw):
    return Issue(run_date=date(2026, 8, 5), subject="Digest: x", **kw)


def _stories(n):
    return [Item(url=f"http://e/{i}", title=f"Item {i}", blurb="b", position=i)
            for i in range(n)]


def _preview(issue, items=(), **kw):
    return review.render_preview(
        issue, list(items), deadline=_DEADLINE, subscriber_count=1, token="tok", **kw)


def _banner(text):
    """The preview's lines up to the edition's own subject line."""
    return text.split("\nDigest: x\n")[0].splitlines()


def test_banner_states_the_editions_shape_and_a_clean_run():
    issue = _edition(
        releases=[{"url": "http://r/1", "name": "M", "note": "n"},
                  {"url": "http://r/2", "name": "N", "note": "n"}],
        quick_takes=[{"url": "http://x/1", "quote": "q"}],
        checkins=[{"kind": "30d", "label": "30 Days On", "text": "prose"}],
        vibes="A column.",
    )
    subject, text = _preview(issue, _stories(3))
    lines = _banner(text)
    assert lines[0] == "REVIEW PREVIEW — not yet sent."
    assert lines[1] == "3 stories · 2 releases · 1 card · check-in · Vibes"
    assert lines[2] == "Run: clean (no operational notes)."
    assert subject == "[AI News review] Digest: x [ai-news#tok]"


def test_banner_names_a_normal_section_that_is_missing(monkeypatch):
    """Cards, the check-in and Vibes are in a normal edition, so their absence
    is named; releases and ICYMI are occasional and only listed when present.
    A section switched off in config is not "missing"."""
    _, text = _preview(_edition(), _stories(1))
    assert _banner(text)[1] == "1 story · NO cards · NO check-in · NO Vibes"
    monkeypatch.setattr(config, "VIBES_ENABLED", False)
    monkeypatch.setattr(config, "QUICK_TAKES_MAX", 0)
    _, text = _preview(_edition(icymi=[{"url": "http://i/1", "note": "n"}]), _stories(2))
    assert _banner(text)[1] == "2 stories · 1 ICYMI · NO check-in"


def test_banner_counts_the_runs_notes_by_stage():
    issue = _edition(ops_notes=[
        _FETCH_NOTE,
        {"stage": "fetch", "message": "GET other.com failed: HTTP 500", "count": 1},
        {"stage": "x-api", "message": "X API request failed: HTTP 402", "count": 14},
    ])
    subject, text = _preview(issue, _stories(2))
    lines = _banner(text)
    assert lines[0] == "REVIEW PREVIEW — not yet sent."
    assert lines[2] == ("Run: 3 notes (fetch x2, x-api), see OPERATIONAL NOTES "
                        "below the edition.")
    assert "DEGRADED" not in subject and "DEGRADED" not in text


def test_a_stub_assembled_edition_leads_the_banner_and_marks_the_subject():
    """The stub fallback (top-N by score, stub blurbs) used to look like any
    other edition until the notes block, ~17 phone screens down, and it
    shipped on silence at the no-reply floor. It is now held there instead,
    and the banner says so wherever it used to promise the send."""
    issue = _edition(ops_notes=[_FETCH_NOTE, _STUB_NOTE])
    subject, text = _preview(issue, _stories(3))
    assert subject == "[AI News review] DEGRADED: Digest: x [ai-news#tok]"
    lines = _banner(text)
    assert lines[0].startswith("DEGRADED EDITION")
    assert "HELD, not sent, unless you reply" in lines[0]
    banner = "\n".join(lines)
    assert "still sends" not in banner and "sends as-is at" not in banner
    assert "or stay silent" not in banner
    assert "with no reply by ~" in banner and "it is held, not sent" in banner
    assert "Reply just 'looks good' to send it as it stands" in banner
    assert lines[1] == "- " + _STUB_NOTE["message"]
    assert lines[2] == "REVIEW PREVIEW — not yet sent."
    assert lines[4].startswith("Run: 2 notes (fetch, assembly), 1 degrading the edition")
    # In the block itself the degrading note leads and is marked.
    block = text[text.index("OPERATIONAL NOTES (reviewer-only"):]
    first = next(ln for ln in block.splitlines() if ln.startswith("- "))
    assert first.startswith("- DEGRADED ") and "deterministic fallback" in first


def test_a_degraded_edition_an_editor_wrote_still_says_it_sends_on_silence():
    """Only the stub-assembled edition is held: one that lost its Vibes or its
    check-in was still chosen and written by the editor, and ships."""
    lost_vibes = {"stage": "vibes", "count": 1, "message": "Vibes writer failed (ValueError)"}
    issue = _edition(ops_notes=[lost_vibes])
    subject, text = _preview(issue, _stories(3))
    lines = _banner(text)
    assert "DEGRADED: " in subject
    assert lines[0] == "DEGRADED EDITION (it still sends as it stands if you don't reply):"
    assert "or stay silent" in "\n".join(lines) and "held" not in "\n".join(lines)


@pytest.mark.parametrize("path, stage, marker", [
    ("ai_news/llm/provider.py", "assembly", "deterministic fallback"),
    ("ai_news/pipeline/run.py", "pipeline", "no retrospective sections"),
    ("ai_news/llm/provider.py", "checkin", "check-in writer failed"),
    ("ai_news/pipeline/run.py", "pipeline", "Vibes step failed"),
    ("ai_news/llm/provider.py", "vibes", "Vibes writer failed"),
    ("ai_news/pipeline/score.py", "scoring", "could not be scored"),
    ("ai_news/llm/provider.py", "llm-batch", "left unscored"),
])
def test_every_degraded_rule_matches_a_note_the_code_still_writes(path, stage, marker):
    """`anomalies.is_degraded` reads a note's stage + a phrase of its message
    (the notes are stored as text, with no severity). This pins each phrase to
    the call site that writes it: reword the note there and this fails, naming
    the rule to update."""
    assert (stage, marker) in anomalies._DEGRADED_MARKERS
    source = (_ROOT / path).read_text()
    assert marker in source and f'"{stage}"' in source
    assert anomalies.is_degraded({"stage": stage, "message": f"… {marker} …"})
    assert not anomalies.is_degraded({"stage": "fetch", "message": f"… {marker} …"})
    assert len(anomalies._DEGRADED_MARKERS) == 7


async def test_unscored_items_degrade_the_edition_through_the_real_scoring_path(session):
    """One rule end to end: a scoring call that returns nothing for an item
    leaves it NEW, and the note that pass writes is a degrading one."""
    from ai_news.pipeline.score import score_new_items

    class _ScoresNothing(StubProvider):
        async def score_items(self, items, *, use_batch=None):
            return []

    session.add(Item(url="http://e/new", title="New", status=ItemStatus.NEW))
    await session.flush()
    anomalies.drain_anomalies()
    await score_new_items(session, _ScoresNothing())
    notes = anomalies.drain_anomalies()
    assert [anomalies.is_degraded(n) for n in notes] == [True]


async def test_a_failed_checkin_writer_is_noted_not_only_logged():
    """The check-in writer swallowed its own failure with a journald WARNING
    and no note, so a missing section had no reviewer-visible cause."""
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import CheckinInput, ClaudeProvider

    provider = ClaudeProvider(api_key="sk-ant-test")
    provider._run_tool_loop = AsyncMock(side_effect=RuntimeError("down"))
    anomalies.drain_anomalies()
    out = await provider.write_checkin(CheckinInput(
        kind="30d", label="30 Days On", days_ago=30, target_run_date="2026-07-06",
        target_edition_block="x", target_items=[{"id": "1", "title": "t", "url": "http://e"}],
    ))
    assert out.items == []
    notes = anomalies.drain_anomalies()
    assert any(anomalies.is_degraded(n) and "30 Days On" in n["message"] for n in notes)


# --- 3. OPERATIONAL NOTES remembers earlier mornings ---------------------------


def _note(stage, message, count=1):
    return {"stage": stage, "message": message, "count": count,
            "at": "2026-08-04 20:02 UTC"}


_LAWFARE = _note("fetch", "GET lawfaremedia.org failed: HTTP 403")
_S2 = _note("enrich", "S2 citation batch failed (HTTP 429): no citation signal for 37 paper(s)")
_S2_OTHER_DAY = _note("enrich", "S2 citation batch failed (HTTP 429): no citation signal for 9 paper(s)")
_X_NEW = _note("x-api", "X API request failed: HTTP 402", 14)


def test_repeat_mornings_counts_the_same_note_across_editions():
    """Same stage + same message once its digits are normalised (the S2 note's
    paper count changes daily). A run with no gap is "running"; a gap is
    reported as N of the last M."""
    history = [[_LAWFARE, _S2_OTHER_DAY], [_LAWFARE], [_LAWFARE, _S2_OTHER_DAY], []]
    got = anomalies.repeat_mornings([_LAWFARE, _S2, _X_NEW], history)
    assert got[anomalies.note_key(_LAWFARE)] == (4, "4th morning running")
    assert got[anomalies.note_key(_S2)] == (3, "on 3 of the last 5 mornings")
    assert anomalies.note_key(_X_NEW) not in got
    # Every edition we looked back over carried it: at least that many.
    full = anomalies.repeat_mornings([_LAWFARE], [[_LAWFARE]] * 7, lookback=7)
    assert full[anomalies.note_key(_LAWFARE)] == (8, "8+ mornings running")
    assert anomalies.repeat_mornings([_LAWFARE], [[_LAWFARE]])[
        anomalies.note_key(_LAWFARE)] == (2, "2nd morning running")
    # A different stage or a different host is a different note.
    assert not anomalies.repeat_mornings(
        [_LAWFARE], [[_note("fetch", "GET other.org failed: HTTP 403")],
                     [_note("scout", _LAWFARE["message"])]])


def test_preview_groups_notes_still_failing_ahead_of_new_ones():
    """Day 11 of a dead source used to read exactly like day 1, which trains
    the reader to skip the block. Repeats of 3+ mornings go in a short group
    of their own so a new note is not buried among them."""
    issue = _edition(ops_notes=[_X_NEW, _LAWFARE, _S2])
    history = [[_LAWFARE, _S2_OTHER_DAY], [_LAWFARE], [_LAWFARE]]
    _, text = _preview(issue, _stories(2), history=history)
    block = text[text.index("OPERATIONAL NOTES (reviewer-only"):].splitlines()
    still = block.index("Still failing (3 or more recent mornings):")
    fresh = block.index("New or recent:")
    assert still < fresh
    assert block[still + 1] == ("- fetch: GET lawfaremedia.org failed: HTTP 403 "
                                "(4th morning running)")
    assert block[still + 2] == ""
    assert block[fresh + 1] == ("- [2026-08-04 20:02 UTC] x-api: X API request failed: "
                                "HTTP 402 (x14)")
    assert block[fresh + 2].endswith("for 37 paper(s) (2nd morning running)")
    # The banner says how much of it is new, so he knows whether to scroll.
    assert _banner(text)[2] == (
        "Run: 3 notes (x-api, fetch, enrich), 1 new today, see OPERATIONAL NOTES "
        "below the edition.")


def test_preview_without_history_or_repeats_reads_as_before():
    issue = _edition(ops_notes=[_X_NEW, _LAWFARE])
    for history in (None, [], [[_S2]]):
        _, text = _preview(issue, _stories(1), history=history)
        assert "Still failing" not in text and "New or recent" not in text
        assert "morning" not in text[text.index("OPERATIONAL NOTES (reviewer-only"):]
        assert "new today" not in text


async def test_send_preview_reads_the_last_sent_editions_and_writes_nothing_back(
    session, monkeypatch,
):
    """Render-time only: the annotation is in the email, never in
    Issue.ops_notes (the post-send ack diffs that field, and the revise prompt
    is handed it)."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    for days_ago, status in ((1, IssueStatus.SENT), (2, IssueStatus.SENT),
                             (3, IssueStatus.ASSEMBLED), (4, IssueStatus.SENT)):
        session.add(Issue(
            run_date=date(2026, 5, 31) - timedelta(days=days_ago), status=status,
            subject="Digest: old", item_count=1, ops_notes=[_LAWFARE],
            sent_at=datetime.now(timezone.utc) if status == IssueStatus.SENT else None,
        ))
    issue, _ = await _assembled_issue(session, 2)
    stored = [dict(_LAWFARE), dict(_X_NEW)]
    issue.ops_notes = [dict(n) for n in stored]
    await session.flush()

    fake = _FakeMailgun()
    await review.send_preview(session, issue, client=fake)
    text = fake.sent[0]["text"]
    # Three SENT editions carried it (the unsent husk in between doesn't count).
    assert "GET lawfaremedia.org failed: HTTP 403 (4th morning running)" in text
    assert issue.ops_notes == stored

    # ...and the revise prompt's own notes are those stored ones, unannotated.
    seen = {}

    class _Capture(StubProvider):
        async def revise(self, data, *, toolkit=None):
            seen["ops_notes"] = data.ops_notes
            return await super().revise(data, toolkit=toolkit)

    c = ReviewComment(issue_id=issue.id, body="drop item 2")
    session.add(c)
    await session.flush()
    anomalies.drain_anomalies()
    await review.apply_feedback(session, issue, _Capture(), [c])
    assert seen["ops_notes"] == stored


# --- 4. a bare approval sends as assembled, with no editor pass ----------------


class _CountingRevise(StubProvider):
    def __init__(self):
        self.feedback: list[str] = []

    async def revise(self, data, *, toolkit=None):
        self.feedback.append(data.feedback)
        return await super().revise(data, toolkit=toolkit)


async def _replied_issue(session, monkeypatch, *bodies):
    """A due IN_REVIEW issue (3 items, one subscriber) with these pending replies."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    issue, _ = await _assembled_issue(session, 3, status=IssueStatus.IN_REVIEW)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120)
    issue.review_token = "tok"
    session.add(Subscriber(email="s@x.com", email_normalized="s@x.com",
                           status=SubscriberStatus.ACTIVE))
    comments = [
        ReviewComment(issue_id=issue.id, body=b,
                      created_at=datetime.now(timezone.utc) - timedelta(minutes=30 - i))
        for i, b in enumerate(bodies)
    ]
    session.add_all(comments)
    await session.flush()
    return issue, comments


@pytest.mark.parametrize("body", [
    "looks good", "Looks good!", "LGTM", "lgtm.", "Send it", "send", "Ship it!!",
    "Good to go.", "Approved", "looks good to send", "Looks good to send as-is.",
    "👍", "👍🏽", "  looks   good \n\n",
])
async def test_a_bare_approval_sends_without_the_editor_pass(session, monkeypatch, body):
    """The banner offers "Reply 'looks good' … to send as-is", and that reply
    ran the whole editorial revise (about 4 minutes and $5; a failure held the
    edition). It now sends as assembled: zero revise calls."""
    issue, (c,) = await _replied_issue(session, monkeypatch, body)
    prov, fake = _CountingRevise(), _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=prov, client=fake)
    assert prov.feedback == []                         # no editor pass
    assert sent == 1 and issue.status == IssueStatus.SENT
    assert issue.item_count == 3 and c.processed is True
    assert issue.revise_note == review._APPROVAL_NOTE
    assert "no editor pass" in review._APPROVAL_NOTE
    # The send and the ack go out as on any replied morning.
    assert [m["to"] for m in fake.sent] == ["s@x.com", "m@x.com"]
    ack = fake.sent[1]
    assert "ai-retro#tok" in ack["subject"]
    assert "sent as assembled" in ack["text"] and "no editor pass" in ack["text"]
    assert "A note from the editor pass" not in ack["text"]
    assert body.strip() in ack["text"]                 # the reply as it reached us


@pytest.mark.parametrize("body", [
    "looks good but drop 2",
    "Looks good, thanks!",
    "send it tomorrow",
    "not approved",
    "looks good https://x.com/someone/status/123",
    "looks good\n\nSent from my iPhone",
    "👍 but fix the subject",
    "",
])
async def test_anything_more_than_a_bare_approval_still_goes_to_the_editor(
    session, monkeypatch, body,
):
    assert not review._is_bare_approval(body)
    issue, _ = await _replied_issue(session, monkeypatch, body)
    prov = _CountingRevise()
    await review.finalize_issue(session, issue, provider=prov, client=_FakeMailgun())
    assert len(prov.feedback) == 1


async def test_an_approval_beside_an_edit_reply_revises_with_both(session, monkeypatch):
    issue, comments = await _replied_issue(
        session, monkeypatch, "please remove item 2", "looks good")
    prov, fake = _CountingRevise(), _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=prov, client=fake)
    assert len(prov.feedback) == 1
    assert "please remove item 2" in prov.feedback[0] and "looks good" in prov.feedback[0]
    assert sent == 1 and issue.item_count == 2
    assert all(c.processed for c in comments)
    assert issue.revise_note != review._APPROVAL_NOTE


async def test_two_bare_approvals_are_still_an_approval(session, monkeypatch):
    issue, comments = await _replied_issue(session, monkeypatch, "lgtm", "Send it!")
    prov = _CountingRevise()
    sent = await review.finalize_issue(session, issue, provider=prov, client=_FakeMailgun())
    assert prov.feedback == [] and sent == 1 and all(c.processed for c in comments)


def test_an_approval_above_gmails_quoted_preview_is_bare_once_stripped():
    """The stored reply body is what the webhook's quote-stripper left, so a
    phone reply with the whole preview quoted under it still matches."""
    from server.review_routes import _strip_quoted_history

    raw = (
        "Looks good!\n\n"
        "On Tue, 10 Nov 2026 at 06:52, Integuide AI News <news@integuide.com> wrote:\n"
        "> REVIEW PREVIEW — not yet sent.\n"
        "> This goes to 40 subscriber(s)...\n"
    )
    assert not review._is_bare_approval(raw)
    assert review._is_bare_approval(_strip_quoted_history(raw))


async def test_an_approval_after_an_unsent_revise_keeps_that_revises_ack(session, monkeypatch):
    """An earlier pass revised and committed but its send failed (0/N). A
    "send it" then ships that revise: the ack still carries the editor's note
    and the edit reply, not the approval's."""
    issue, (edit, ok) = await _replied_issue(
        session, monkeypatch, "please remove item 2", "send it")
    edit.processed = True
    issue.revise_note = "Removed item 2; couldn't source the other story."
    await session.flush()
    prov, fake = _CountingRevise(), _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=prov, client=fake)
    assert prov.feedback == [] and sent == 1 and ok.processed is True
    assert issue.revise_note == "Removed item 2; couldn't source the other story."
    ack = fake.sent[-1]["text"]
    assert "couldn't source the other story" in ack
    assert "please remove item 2" in ack and "send it" in ack


async def test_an_approval_survives_a_failed_send_and_the_retry_still_acks_it(
    session, monkeypatch,
):
    """The approval's stamps are committed before the broadcast, like a
    revise's (ISSUE-2): a 0/N send leaves them, and the pass that finally
    sends rebuilds the approval's ack from the stored note."""
    from ai_news.digest import DigestDeliveryError
    from tests.test_review import _DeadMailgun

    issue, (c,) = await _replied_issue(session, monkeypatch, "looks good")
    prov = _CountingRevise()
    with pytest.raises(DigestDeliveryError):
        await review.finalize_issue(session, issue, provider=prov, client=_DeadMailgun())
    await session.rollback()
    await session.refresh(issue)
    await session.refresh(c)
    assert issue.status == IssueStatus.IN_REVIEW and c.processed is True

    good = _FakeMailgun()
    sent = await review.finalize_issue(session, issue, provider=prov, client=good)
    assert sent == 1 and prov.feedback == []
    assert "sent as assembled" in good.sent[-1]["text"]


async def test_an_approval_does_not_send_a_held_edition_without_its_edits(session, monkeypatch):
    """After a hold, "send it" is not a way round the queued edit: the failed
    reply is still pending, so the pair goes back to the editor (the alert
    points at the panel for sending without the edits)."""
    prov = _CountingFailingRevise()
    issue, _ = await _held_issue(session, monkeypatch, provider=prov)
    await review.record_reply(session, token="tok", sender="m@x.com", body="send it")
    later = datetime.now(timezone.utc) + timedelta(minutes=3)  # past its grace
    monkeypatch.setattr(review, "_utcnow", lambda: later)
    out = await review.finalize_due_reviews(
        session=session, provider=prov, client=_FakeMailgun(), catchup=True)
    assert out[0]["sent_to"] == -2 and prov.calls == 4
    assert issue.status == IssueStatus.IN_REVIEW


# --- 5. the unapplied-reply notice says what is true ----------------------------


async def test_late_reply_notice_quotes_the_reply_and_names_only_real_fixes(
    session, monkeypatch,
):
    """It said a sent edition "has to [be changed] manually (admin panel
    /admin)" when the panel had no edit action. And with two replies in a row
    it didn't say which one missed. Since the correction channel
    (pipeline/corrections.py) there is one real way to change the archive
    copy, and the notice names it; tests/test_corrections.py pins the button
    it quotes to the panel."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    issue, _ = await _assembled_issue(session, 2, status=IssueStatus.SENT)
    issue.review_token = "tok"
    await session.flush()
    comment = await review.record_reply(
        session, token="tok", sender="m@x.com", body="oh, one more thing: drop item 2")
    fake = _FakeMailgun()
    assert await review.notify_if_reply_unapplied(session, comment.id, client=fake)
    (mail,) = fake.sent
    assert "NOT applied" in mail["subject"] and "arrived after" in mail["subject"]
    body = mail["text"]
    assert "arrived after the 2026-05-31 digest had already been sent" in body
    assert "cannot be changed" in body
    assert "manually" not in body
    assert "weekly editorial retro" in body and "standing editorial memo" in body
    assert "oh, one more thing: drop item 2" in body


async def test_panel_send_over_a_queued_reply_gets_its_own_true_wording(session, monkeypatch):
    """send_all ships an edition whose reply was queued BEFORE the send. The
    notice claimed the reply "arrived after" it, which is false."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    issue, (c1, c2) = await _replied_issue(
        session, monkeypatch, "swap the lead", "and cut item 3")
    issue.status = IssueStatus.SENT        # the panel's broadcast just went out
    await session.flush()
    fake = _FakeMailgun()
    await review.notify_unapplied_replies(session, issue, client=fake, when="send_all")
    (mail,) = fake.sent
    assert "NOT applied" in mail["subject"] and "sent from the ops panel" in mail["subject"]
    body = mail["text"]
    assert "arrived after" not in body and "arrived after" not in mail["subject"]
    assert "sent from the ops panel" in body and "without applying" in body
    assert "cannot be changed" in body and "manually" not in body
    assert body.index("swap the lead") < body.index("and cut item 3")
    # The reply-in-one-email tip is about the accelerated send, not this case.
    assert "Tip:" not in body


async def test_mid_finalize_reply_notice_still_says_it_arrived_late(session, monkeypatch):
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    issue, (c,) = await _replied_issue(session, monkeypatch, "wait, drop item 1")
    issue.status = IssueStatus.SENT
    await session.flush()
    fake = _FakeMailgun()
    await review.notify_unapplied_replies(session, issue, client=fake, when="mid-finalize")
    (mail,) = fake.sent
    assert "arrived after" in mail["text"] and "wait, drop item 1" in mail["text"]
    assert "Tip:" in mail["text"]


# --- 6. an edition no editor wrote is held on a silent morning, not shipped -----


async def _silent_stub_edition(session, monkeypatch, *, notes=None, days_ago=0, token="tok"):
    """A due IN_REVIEW edition nobody has replied to (3 items, one subscriber),
    assembled by the stub fallback unless ``notes`` says otherwise."""
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 2)
    issue, items = await _assembled_issue(session, 3, status=IssueStatus.IN_REVIEW)
    for it in items:                         # two editions in one test: distinct pages
        it.url = f"http://e/{token}/{it.position}"
    issue.run_date = issue.run_date - timedelta(days=days_ago)
    issue.review_sent_at = datetime.now(timezone.utc) - timedelta(minutes=120 + 1440 * days_ago)
    issue.review_token = token
    issue.ops_notes = [_FETCH_NOTE, _STUB_NOTE] if notes is None else notes
    if not days_ago:
        session.add(Subscriber(email="s@x.com", email_normalized="s@x.com",
                               status=SubscriberStatus.ACTIVE))
    await session.flush()
    return issue


async def _tick(session, prov, fake, **kw):
    return await review.finalize_due_reviews(
        session=session, provider=prov, client=fake, catchup=True, **kw)


def test_stub_assembly_is_read_from_the_note_the_fallback_files():
    """The hold keys on how stub assembly is recorded: the `assembly` note
    `ClaudeProvider.assemble` files when it degrades (nothing else marks it).
    It is the first `is_degraded` rule, and the only one the hold reads."""
    assert anomalies._DEGRADED_MARKERS[0] == anomalies._STUB_ASSEMBLY
    assert anomalies.stub_assembled([_FETCH_NOTE, _STUB_NOTE])
    assert not anomalies.stub_assembled([_FETCH_NOTE])
    assert not anomalies.stub_assembled(None)
    # Every other degraded note is an edition the editor still chose and wrote.
    for stage, marker in anomalies._DEGRADED_MARKERS[1:]:
        assert not anomalies.stub_assembled([{"stage": stage, "message": f"… {marker} …"}])


def test_a_storm_of_routine_notes_cannot_crowd_out_the_stub_assembly_note():
    """The run drains its ledger once, after assembly, and the ledger keeps
    40 distinct notes. On a morning when many fetches fail (the kind of
    morning the editor's call fails too) the stub note arrived 41st and was
    counted, not stored: no DEGRADED lead, and nothing for the hold to read."""
    anomalies.drain_anomalies()
    for i in range(anomalies._MAX_ENTRIES + 3):
        anomalies.note_anomaly("fetch", f"GET host{i}.example failed: HTTP 403")
    anomalies.note_anomaly(_STUB_NOTE["stage"], _STUB_NOTE["message"])
    notes = anomalies.drain_anomalies()
    assert anomalies.stub_assembled(notes)
    assert sum(1 for n in notes if n["stage"] == "fetch") == anomalies._MAX_ENTRIES
    assert notes[-1]["stage"] == "anomalies" and "3 further" in notes[-1]["message"]


async def test_the_real_assembly_degrade_marks_the_edition_stub_assembled():
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import AssembleCandidate, ClaudeProvider

    anomalies.drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(side_effect=ValueError("not JSON"))
    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S",
                               relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]
    assert anomalies.stub_assembled(anomalies.drain_anomalies())


async def test_a_stub_assembled_edition_is_held_on_a_silent_morning_and_he_is_told_once(
    session, monkeypatch,
):
    """Silence used to ship whatever was assembled at the no-reply floor, the
    stub fallback's top-N by score included: the one edition no editor chose
    or wrote went to every subscriber on exactly the mornings nobody looked.
    It is now held, with one alert he can act on from a phone."""
    issue = await _silent_stub_edition(session, monkeypatch)
    prov, fake = _CountingRevise(), _FakeMailgun()
    out = await _tick(session, prov, fake)

    assert out[0]["sent_to"] == -2                       # the tick's fail ping, as a held reply
    assert issue.status == IssueStatus.IN_REVIEW and issue.revise_alert_sent_at is not None
    (mail,) = fake.sent                                  # the maintainer, never a subscriber
    assert mail["to"] == "m@x.com"
    assert "HELD" in mail["subject"] and "[ai-news#tok]" in mail["subject"]
    body = mail["text"]
    assert body.startswith("HELD: the 2026-05-31 digest has NOT been sent.")
    assert "run_daily" not in body and "--finalize" not in body
    order = [body.index(s) for s in (
        "1. To send it as it stands", "2. To have it edited first",
        "3. From the ops panel", "4. If you do nothing",
    )]
    assert order == sorted(order)
    assert "reply \"send it\"" in body and "within 2 minutes of your reply" in body
    assert review._CATCHUP_TICKS_LOCAL in body
    assert f"\"{review._PANEL_SEND_ALL_LABEL}\"" in body
    assert "only if it says 2026-05-31" in body
    assert "This is the only alert" in body
    assert f"{review._PRIMARY_FINALIZE_LOCAL} Sydney" in body
    assert body.rstrip().endswith(review._EXPIRY_SENTENCE)
    # On the record too: the Today card and the retro export show the hold.
    assert any(n["stage"] == "review" and "held instead of sent" in n["message"]
               for n in issue.ops_notes)

    # Every later tick skips it: no second alert, no model call.
    quiet = _FakeMailgun()
    assert await _tick(session, prov, quiet) == []
    # The 10:00 primary looks again, still holds, still says nothing: its -2
    # is the day's failed heartbeat (run_daily._unsent_count).
    out = await review.finalize_due_reviews(session=session, provider=prov, client=quiet)
    assert out[0]["sent_to"] == -2 and quiet.sent == [] and prov.feedback == []
    assert issue.status == IssueStatus.IN_REVIEW


@pytest.mark.parametrize("notes", [
    [],
    [_FETCH_NOTE],
    [{"stage": "vibes", "count": 1, "message": "Vibes writer failed (ValueError)"}],
    [{"stage": "x-api", "count": 14, "message": "X API request failed: HTTP 402"}],
])
async def test_every_other_silent_morning_still_ships_at_the_floor(session, monkeypatch, notes):
    """The hold is for the stub-assembled edition only: a clean run, a routine
    note, a dead X API and an edition that lost a section all ship on silence."""
    issue = await _silent_stub_edition(session, monkeypatch, notes=notes)
    fake = _FakeMailgun()
    out = await _tick(session, _CountingRevise(), fake)
    assert out[0]["sent_to"] == 1 and issue.status == IssueStatus.SENT
    assert [m["to"] for m in fake.sent] == ["s@x.com"]


async def test_send_it_releases_a_held_stub_edition_as_it_stands(session, monkeypatch):
    """Any authenticated reply releases it the usual way. A bare approval is
    now his explicit choice to ship the stub: no editor pass, the usual ack."""
    issue = await _silent_stub_edition(session, monkeypatch)
    prov = _CountingRevise()
    await _tick(session, prov, _FakeMailgun())
    assert issue.revise_alert_sent_at is not None

    await review.record_reply(session, token="tok", sender="m@x.com", body="send it")
    assert issue.revise_alert_sent_at is None
    monkeypatch.setattr(review, "_utcnow",
                        lambda: datetime.now(timezone.utc) + timedelta(minutes=3))
    fake = _FakeMailgun()
    out = await _tick(session, prov, fake)
    assert out[0]["sent_to"] == 1 and issue.status == IssueStatus.SENT
    assert prov.feedback == [] and issue.item_count == 3
    assert [m["to"] for m in fake.sent] == ["s@x.com", "m@x.com"]
    assert "sent as assembled" in fake.sent[1]["text"]


async def test_a_reply_with_edits_to_a_held_stub_edition_goes_to_the_editor(session, monkeypatch):
    issue = await _silent_stub_edition(session, monkeypatch)
    prov = _CountingRevise()
    await _tick(session, prov, _FakeMailgun())
    await review.record_reply(session, token="tok", sender="m@x.com",
                              body="please remove item 3")
    monkeypatch.setattr(review, "_utcnow",
                        lambda: datetime.now(timezone.utc) + timedelta(minutes=3))
    out = await _tick(session, prov, _FakeMailgun())
    assert out[0]["sent_to"] == 1 and issue.status == IssueStatus.SENT
    assert len(prov.feedback) == 1 and issue.item_count == 2


async def test_a_stub_edition_he_replied_to_in_time_is_never_held(session, monkeypatch):
    issue = await _silent_stub_edition(session, monkeypatch)
    session.add(ReviewComment(issue_id=issue.id, body="looks good",
                              created_at=datetime.now(timezone.utc) - timedelta(minutes=30)))
    await session.flush()
    fake = _FakeMailgun()
    out = await _tick(session, _CountingRevise(), fake)
    assert out[0]["sent_to"] == 1 and issue.revise_alert_sent_at is None
    assert not any("HELD" in m["subject"] for m in fake.sent)


async def test_a_revise_that_failed_to_send_is_not_re_held_as_silent(session, monkeypatch):
    """A reply was accepted and the broadcast then failed (0/N): the next tick
    has nothing pending, but the morning was not silent, so it sends."""
    issue = await _silent_stub_edition(session, monkeypatch)
    session.add(ReviewComment(issue_id=issue.id, body="please remove item 3", processed=True,
                              created_at=datetime.now(timezone.utc) - timedelta(minutes=30)))
    await session.flush()
    out = await _tick(session, _CountingRevise(), _FakeMailgun())
    assert out[0]["sent_to"] == 1 and issue.status == IssueStatus.SENT


async def test_a_forced_manual_finalize_sends_a_stub_edition(session, monkeypatch):
    """`--finalize --force` is an operator at a shell saying "send now", the
    CLI twin of the panel's send-to-all: no timer and no panel mode passes it."""
    issue = await _silent_stub_edition(session, monkeypatch)
    fake = _FakeMailgun()
    sent = await review.finalize_issue(
        session, issue, provider=_CountingRevise(), client=fake, force=True)
    assert sent == 1 and issue.status == IssueStatus.SENT
    for unit in (_ROOT / "deploy" / "systemd").glob("ainews-*.service"):
        assert "--force" not in "".join(
            ln for ln in unit.read_text().splitlines() if ln.startswith("ExecStart"))


async def test_a_dry_run_reports_the_hold_and_changes_nothing(session, monkeypatch):
    issue = await _silent_stub_edition(session, monkeypatch)
    fake = _FakeMailgun()
    rc = await review.finalize_issue(
        session, issue, provider=_CountingRevise(), client=fake, dry_run=True)
    assert rc == -2 and fake.sent == []
    assert issue.revise_alert_sent_at is None and issue.status == IssueStatus.IN_REVIEW


async def test_a_reply_landing_as_the_hold_is_decided_is_not_latched_behind_it(
    session, monkeypatch,
):
    """ISSUE-4's shape: the pass read "no reply", a reply then committed, and
    a latch set over it would hide that reply from every tick until the 10:00
    primary. The hold re-reads first and leaves such a reply to the next tick."""
    issue = await _silent_stub_edition(session, monkeypatch)

    async def landed(session, issue, snapshot):
        return True

    monkeypatch.setattr(review, "_replied_since", landed)
    fake = _FakeMailgun()
    out = await _tick(session, _CountingRevise(), fake)
    assert out[0]["sent_to"] == -1 and fake.sent == []
    assert issue.revise_alert_sent_at is None and issue.status == IssueStatus.IN_REVIEW


async def test_the_today_card_says_why_each_kind_of_hold_is_held(session, monkeypatch):
    """One latch, two holds, told apart by what is queued: a failed revise
    always has its reply pending; a stub hold never has one (a reply re-arms
    the latch as it lands)."""
    import server.admin as admin

    issue = await _silent_stub_edition(session, monkeypatch)
    await _tick(session, _CountingRevise(), _FakeMailgun())
    card = await admin._review_state(session, issue, now=datetime.now(timezone.utc))
    assert card["held"] is True and card["replies_queued"] == 0
    assert "automatic fallback" in card["held_why"] and "send it" in card["held_why"]
    assert "could not apply" not in card["held_why"]

    # He replies with an edit and the editor then fails it twice: held again,
    # now for the other reason, and the card says that one.
    await review.record_reply(session, token="tok", sender="m@x.com", body="swap the lead")
    monkeypatch.setattr(review, "_utcnow",
                        lambda: datetime.now(timezone.utc) + timedelta(minutes=3))
    out = await _tick(session, _CountingFailingRevise(), _FakeMailgun())
    assert out[0]["sent_to"] == -2
    card = await admin._review_state(session, issue, now=datetime.now(timezone.utc))
    assert card["held"] is True and card["replies_queued"] == 1
    assert "could not apply the queued reply" in card["held_why"]


def test_the_panels_finalize_says_why_a_stub_hold_did_not_send():
    import server.admin as admin

    result = {"run_date": "2026-11-11", "sent_to": -2, "status": "in_review"}
    why = admin._finalize_blocker(result, queued_reply=False)
    assert "automatic fallback" in why and "nobody has replied" in why
    assert "send it" in why and "could not be applied" not in why
    assert "could not be applied" in admin._finalize_blocker(result)


async def test_the_panels_send_to_all_still_targets_a_held_stub_edition(session, monkeypatch):
    import server.admin as admin

    issue = await _silent_stub_edition(session, monkeypatch)
    await _tick(session, _CountingRevise(), _FakeMailgun())
    assert (await admin._broadcast_candidate(session)).id == issue.id
    assert (await admin._send_all_preview(session))["queued_replies"] == 0


async def test_a_held_edition_nobody_answered_stays_held_while_nothing_newer_is_out(
    session, monkeypatch,
):
    """The still-waiting path. Yesterday's stub edition is held, today's is in
    review but not out yet: the hold is the maintainer's question until
    something newer has been SENT, so no pass expires it, the primary's -2
    keeps the 10:00 check failing, and "send it" still releases it."""
    old = await _silent_stub_edition(session, monkeypatch, days_ago=1, token="tok-old")
    prov = _CountingRevise()
    first = _FakeMailgun()
    await _tick(session, prov, first)
    assert len(first.sent) == 1 and old.revise_alert_sent_at is not None

    today = await _silent_stub_edition(session, monkeypatch, notes=[], token="tok-new")
    today.review_sent_at = datetime.now(timezone.utc)        # its window is still open
    await session.flush()
    for _ in range(2):                                       # a tick, then the primary
        quiet = _FakeMailgun()
        assert await _tick(session, prov, quiet) == [
            {"issue_id": str(today.id), "run_date": today.run_date.isoformat(),
             "status": "in_review", "sent_to": -1}]
        out = await review.finalize_due_reviews(session=session, provider=prov, client=quiet)
        assert [(r["run_date"], r["sent_to"]) for r in out] == [
            (old.run_date.isoformat(), -2), (today.run_date.isoformat(), -1)]
        assert quiet.sent == [] and "expired" not in out[0]
    assert old.status == IssueStatus.IN_REVIEW
    assert [it.issue_id for it in await _items_of("tok-old", session)] == [old.id] * 3

    await review.record_reply(session, token="tok-old", sender="m@x.com", body="send it")
    monkeypatch.setattr(review, "_utcnow",
                        lambda: datetime.now(timezone.utc) + timedelta(minutes=3))
    out = await _tick(session, prov, _FakeMailgun())
    assert out[0]["sent_to"] == 1 and old.status == IssueStatus.SENT
    assert prov.feedback == []


# --- 7. a hold nobody answered expires once a newer edition has gone out --------


async def _items_of(token: str, session) -> list[Item]:
    """The rows ``_silent_stub_edition(token=…)`` made, in edition order."""
    from sqlalchemy import select

    return list((await session.execute(
        select(Item).where(Item.url.like(f"http://e/{token}/%")).order_by(Item.url)
    )).scalars().all())


async def _held_then_superseded(session, monkeypatch):
    """Yesterday's stub edition, held and unanswered, and today's ordinary
    edition, due. Returns (old, today, provider)."""
    old = await _silent_stub_edition(session, monkeypatch, days_ago=1, token="tok-old")
    prov = _CountingRevise()
    await _tick(session, prov, _FakeMailgun())
    assert old.revise_alert_sent_at is not None
    for i, it in enumerate(await _items_of("tok-old", session)):
        it.title = f"Held story {i}"                 # not today's headlines (the dedup)
        it.fetched_at = datetime.now(timezone.utc) - timedelta(days=2, hours=3)  # as ingested
    today = await _silent_stub_edition(session, monkeypatch, notes=[], token="tok-new")
    return old, today, prov


async def test_a_held_edition_expires_once_a_newer_edition_has_been_sent(session, monkeypatch):
    """ISSUE-14: nothing ended a hold but a send. A stub edition held while
    the maintainer was away stayed IN_REVIEW for good: the 10:00 check failed
    every day and its stories stayed attached to it, out of every pool. Once
    a newer edition is SENT the hold is past answering, so it expires in the
    pass that sent the newer one: the row is kept as EXPIRED, the stories go
    back to the pool, and he is told once."""
    old, today, prov = await _held_then_superseded(session, monkeypatch)
    fake = _FakeMailgun()
    out = await _tick(session, prov, fake)

    assert [(r["run_date"], r["sent_to"], r.get("expired")) for r in out] == [
        (today.run_date.isoformat(), 1, None),
        (old.run_date.isoformat(), 0, f"superseded by the {today.run_date} edition"),
    ]
    assert today.status == IssueStatus.SENT and old.status == IssueStatus.EXPIRED
    assert old.sent_at is None and old.recipient_count in (None, 0)
    # The row and its token survive: a late "send it" must land HERE, not on
    # the newest edition in review.
    assert old.review_token == "tok-old"
    # Subscribers got today's edition only; the maintainer got one notice.
    assert [m["to"] for m in fake.sent] == ["s@x.com", "m@x.com"]
    assert prov.feedback == []                           # no model call anywhere

    # A later tick and the primary find nothing: no -2, so the check is green.
    quiet = _FakeMailgun()
    assert await _tick(session, prov, quiet) == []
    assert await review.finalize_due_reviews(session=session, provider=prov, client=quiet) == []
    assert quiet.sent == []


async def test_expired_stories_return_to_the_pool_with_a_fresh_window(session, monkeypatch):
    """Nothing in an expired edition is silently lost. Its stories were out
    of the pool for the whole hold, and the candidate window is two days:
    freed on their old stamp they would be too old for the next assembly,
    and the top stories of a day we never published would vanish unseen."""
    from ai_news.pipeline import assemble

    old, _today, prov = await _held_then_superseded(session, monkeypatch)
    await _tick(session, prov, _FakeMailgun())
    assert old.status == IssueStatus.EXPIRED

    rows = await _items_of("tok-old", session)
    assert len(rows) == 3
    window_start = datetime.now(timezone.utc) - timedelta(days=config.CANDIDATE_WINDOW_DAYS)
    for it in rows:
        assert (it.status, it.issue_id, it.position, it.blurb) == (
            ItemStatus.SCORED, None, None, None)
        fetched = it.fetched_at if it.fetched_at.tzinfo else it.fetched_at.replace(tzinfo=timezone.utc)
        assert fetched >= window_start
    # They are candidates again: the next assembly places them.
    monkeypatch.setattr(config, "editorial_today", lambda *a: old.run_date + timedelta(days=2))
    nxt = await assemble.assemble_issue(session, StubProvider(), retire_covered=False)
    assert {it.url for it in rows} <= {
        it.url for it in (await review._ordered_items(session, nxt))}
    # The expired row is not a husk: the assembly's reclaim left it alone.
    assert old.status == IssueStatus.EXPIRED and await session.get(Issue, old.id) is old


async def test_the_expiry_notice_says_what_happened_and_what_became_of_the_stories(
    session, monkeypatch,
):
    """What he sees: one email, read on a phone coming back from being away.
    Decision first (nothing is owed), then the stories by headline, and the
    record on the edition that the panel and the retro export show."""
    old, today, prov = await _held_then_superseded(session, monkeypatch)
    fake = _FakeMailgun()
    await _tick(session, prov, fake)

    mail = fake.sent[-1]
    assert mail["to"] == "m@x.com"
    assert mail["subject"] == (
        f"[AI News review] EXPIRED: the {old.run_date} digest was never sent [ai-news#tok-old]")
    body = mail["text"]
    assert body.startswith(f"EXPIRED: the {old.run_date} digest was never sent")
    assert f"the {today.run_date} edition has now gone out" in body
    assert "the automatic fallback assembled it" in body
    assert "There is nothing you need to do." in body
    assert f"Its 3 stories are back in the candidate pool for the next {config.CANDIDATE_WINDOW_DAYS} days" in body
    assert [ln for ln in body.splitlines() if ln.startswith("- ")] == [
        "- Held story 0", "- Held story 1", "- Held story 2"]
    assert f"The {review._PRIMARY_FINALIZE_LOCAL} Sydney check no longer reports" in body
    assert "run_daily" not in body and "--finalize" not in body and "Your queued" not in body

    (note,) = [n for n in old.ops_notes if "expired unsent" in n["message"]]
    assert note["stage"] == "review"
    assert f"once the {today.run_date} edition had gone out" in note["message"]
    assert "its 3 stories went back to the candidate pool" in note["message"]
    # The hold's own note is still there: the record reads held, then expired.
    assert any("held instead of sent" in n["message"] for n in old.ops_notes)


async def test_the_primary_that_sends_todays_edition_does_not_report_the_expired_hold(
    session, monkeypatch,
):
    """The 10:00 check goes green. When the primary itself sends the newer
    edition it looks at yesterday's hold first (run_date order) and re-holds
    it (-2, which fails the heartbeat); by the end of the pass that hold has
    expired, so the pass reports the expiry and nothing unsent."""
    from scripts import run_daily as run_daily_script

    old, today, prov = await _held_then_superseded(session, monkeypatch)
    fake = _FakeMailgun()
    out = await review.finalize_due_reviews(session=session, provider=prov, client=fake)
    assert [(r["run_date"], r["sent_to"]) for r in out] == [
        (today.run_date.isoformat(), 1), (old.run_date.isoformat(), 0)]
    assert "expired" in out[1] and old.status == IssueStatus.EXPIRED
    assert run_daily_script._unsent_count(out) == 0
    assert [m["to"] for m in fake.sent] == ["s@x.com", "m@x.com"]


async def test_an_expiry_that_fails_never_costs_the_days_send(session, monkeypatch):
    """The expiry runs before today's edition is reached (run_date order). An
    error in it used to be able to abort the whole pass, on every tick, with
    today's edition never sent. It is now undone and logged: the old edition
    stays held with its stories (never EXPIRED and still holding them), and
    today's goes out."""
    old, today, prov = await _held_then_superseded(session, monkeypatch)
    newer = Issue(run_date=today.run_date + timedelta(days=1), status=IssueStatus.SENT,
                  sent_at=datetime.now(timezone.utc), subject="already out", item_count=0)
    session.add(newer)                       # so the expiry is tried BEFORE today's send
    await session.flush()

    async def _boom(*a, **k):
        raise RuntimeError("release failed")

    monkeypatch.setattr(review, "release_items", _boom)
    fake = _FakeMailgun()
    out = await review.finalize_due_reviews(session=session, provider=prov, client=fake)
    assert [(r["run_date"], r["sent_to"]) for r in out] == [
        (old.run_date.isoformat(), -2), (today.run_date.isoformat(), 1)]
    assert today.status == IssueStatus.SENT and [m["to"] for m in fake.sent] == ["s@x.com"]
    # The half-made expiry was rolled back, on the row and in the pass's copy.
    from sqlalchemy import select
    assert (await session.execute(
        select(Issue.status).where(Issue.id == old.id))).scalar_one() == IssueStatus.IN_REVIEW
    assert old.status == IssueStatus.IN_REVIEW and old.revise_alert_sent_at is not None
    assert [it.issue_id for it in await _items_of("tok-old", session)] == [old.id] * 3

    # The fault gone, the next pass expires it.
    monkeypatch.undo()
    monkeypatch.setattr(config, "REVIEW_EMAIL", "m@x.com")
    out = await _tick(session, prov, _FakeMailgun())
    assert [(r["run_date"], "expired" in r) for r in out] == [(old.run_date.isoformat(), True)]
    assert old.status == IssueStatus.EXPIRED


async def test_a_newer_edition_sent_to_nobody_still_ends_the_hold_in_that_pass(
    session, monkeypatch,
):
    """A send to an empty list is still a SENT edition (``sent_to`` 0). The
    pass's second look keys on the status, not the recipient count, so the
    primary does not fail-ping for a hold that is already superseded."""
    from sqlalchemy import delete

    from scripts import run_daily as run_daily_script

    old, today, prov = await _held_then_superseded(session, monkeypatch)
    await session.execute(delete(Subscriber))
    fake = _FakeMailgun()
    out = await review.finalize_due_reviews(session=session, provider=prov, client=fake)
    assert [(r["run_date"], r["status"], r["sent_to"]) for r in out] == [
        (today.run_date.isoformat(), "sent", 0), (old.run_date.isoformat(), "expired", 0)]
    assert run_daily_script._unsent_count(out) == 0
    assert [m["to"] for m in fake.sent] == ["m@x.com"]


async def test_an_expiry_files_its_note_on_its_own_edition_only(session, monkeypatch):
    """The expiry's note goes straight onto the expired edition. Through the
    run-scoped ledger its drain would also move every note still pending for
    another edition of the pass onto the expired row, and lose it there."""
    old, today, prov = await _held_then_superseded(session, monkeypatch)
    today.status, today.sent_at = IssueStatus.SENT, datetime.now(timezone.utc)
    await session.flush()
    anomalies.drain_anomalies()
    anomalies.note_anomaly("fetch", "a note pending for another edition")
    assert await review.expire_superseded_hold(session, old) is not None
    assert not any(n["stage"] == "fetch" and "pending for another" in n["message"]
                   for n in old.ops_notes)
    assert [n["message"] for n in anomalies.drain_anomalies()] == [
        "a note pending for another edition"]


async def test_a_hold_expires_on_the_first_pass_after_a_send_from_anywhere(session, monkeypatch):
    """The newer edition can go out by a route no finalize pass sees (the
    panel's send-to-all, ``--send``). The next pass, tick or primary, expires
    the hold before it would skip, retry or re-hold it."""
    old, today, prov = await _held_then_superseded(session, monkeypatch)
    today.status, today.sent_at = IssueStatus.SENT, datetime.now(timezone.utc)
    await session.flush()
    fake = _FakeMailgun()
    out = await review.finalize_due_reviews(session=session, provider=prov, client=fake)
    assert [(r["run_date"], r["sent_to"], "expired" in r) for r in out] == [
        (old.run_date.isoformat(), 0, True)]
    assert old.status == IssueStatus.EXPIRED and [m["to"] for m in fake.sent] == ["m@x.com"]


async def test_an_older_sent_edition_does_not_expire_a_hold(session, monkeypatch):
    """Only a NEWER edition supersedes a hold: yesterday's sent edition says
    nothing about whether today's held one is still worth answering."""
    held = await _silent_stub_edition(session, monkeypatch)
    prov = _CountingRevise()
    await _tick(session, prov, _FakeMailgun())
    session.add(Issue(run_date=held.run_date - timedelta(days=1), status=IssueStatus.SENT,
                      sent_at=datetime.now(timezone.utc), subject="yesterday", item_count=0))
    await session.flush()
    quiet = _FakeMailgun()
    assert await _tick(session, prov, quiet) == []
    out = await review.finalize_due_reviews(session=session, provider=prov, client=quiet)
    assert out[0]["sent_to"] == -2 and held.status == IssueStatus.IN_REVIEW and quiet.sent == []


async def test_a_held_revise_expires_too_and_the_notice_carries_the_unapplied_reply(
    session, monkeypatch,
):
    """The other hold on the latch: a reply the editor could not apply. Once
    a newer edition is out the daily retry would send an older edition behind
    a newer one, so it expires the same way, with no further editor call, and
    the notice quotes the reply that was never applied (kept, unprocessed,
    for the retro)."""
    issue, _alert = await _held_issue(session, monkeypatch)
    newer = Issue(run_date=issue.run_date + timedelta(days=1), status=IssueStatus.SENT,
                  sent_at=datetime.now(timezone.utc), subject="next day", item_count=0)
    session.add(newer)
    await session.flush()
    prov, fake = _CountingFailingRevise(), _FakeMailgun()
    out = await review.finalize_due_reviews(session=session, provider=prov, client=fake)
    assert [(r["sent_to"], "expired" in r) for r in out] == [(0, True)]
    assert issue.status == IssueStatus.EXPIRED and prov.calls == 0
    (mail,) = fake.sent
    body = mail["text"]
    assert "your reply to it couldn't be applied" in body
    assert "Your queued reply was not applied to anything." in body and "drop item 2" in body
    from sqlalchemy import select
    (c,) = (await session.execute(
        select(ReviewComment).where(ReviewComment.issue_id == issue.id))).scalars().all()
    assert c.processed is False
    assert any("1 queued reply was not applied" in n["message"] for n in issue.ops_notes)


async def test_a_reply_that_lands_first_keeps_the_edition_out_of_the_expiry(session, monkeypatch):
    """A reply re-arms the latch (``record_reply``), and the expiry is a
    compare-and-set on "still held": an edition he has just answered is not
    expired under him. His reply is acted on instead."""
    old, today, prov = await _held_then_superseded(session, monkeypatch)
    today.status, today.sent_at = IssueStatus.SENT, datetime.now(timezone.utc)
    await review.record_reply(session, token="tok-old", sender="m@x.com", body="send it")
    assert old.revise_alert_sent_at is None
    assert await review.expire_superseded_hold(session, old) is None
    monkeypatch.setattr(review, "_utcnow",
                        lambda: datetime.now(timezone.utc) + timedelta(minutes=3))
    out = await _tick(session, prov, _FakeMailgun())
    assert out[0]["sent_to"] == 1 and old.status == IssueStatus.SENT


async def test_the_expiry_claim_loses_to_a_release_it_did_not_see(session, monkeypatch):
    """The same race one step later: this pass loaded the edition as held,
    and the release committed before its claim. The claim's own WHERE reads
    the row, not the pass's copy, so nothing is expired and no item moves."""
    from sqlalchemy import update

    old, today, prov = await _held_then_superseded(session, monkeypatch)
    today.status, today.sent_at = IssueStatus.SENT, datetime.now(timezone.utc)
    await session.flush()
    stale = old.revise_alert_sent_at
    await session.execute(
        update(Issue).where(Issue.id == old.id).values(revise_alert_sent_at=None)
        .execution_options(synchronize_session=False))
    assert old.revise_alert_sent_at == stale              # the pass's copy still says held
    assert await review.expire_superseded_hold(session, old) is None
    assert old.status == IssueStatus.IN_REVIEW and old.revise_alert_sent_at is None
    assert [it.issue_id for it in await _items_of("tok-old", session)] == [old.id] * 3


async def test_a_forced_or_dry_finalize_expires_nothing(session, monkeypatch):
    """``--force`` is the operator asking for what is in review to be sent,
    and a dry run writes nothing."""
    old, today, prov = await _held_then_superseded(session, monkeypatch)
    today.status, today.sent_at = IssueStatus.SENT, datetime.now(timezone.utc)
    await session.flush()
    await review.finalize_due_reviews(session=session, provider=prov,
                                      client=_FakeMailgun(), dry_run=True)
    assert old.status == IssueStatus.IN_REVIEW
    fake = _FakeMailgun()
    out = await review.finalize_due_reviews(session=session, provider=prov, client=fake, force=True)
    assert out[0]["sent_to"] == 1 and old.status == IssueStatus.SENT


async def test_a_reply_to_an_expired_edition_is_answered_and_never_sends_it(session, monkeypatch):
    """After the expiry: "send it" to the old preview (or to the HELD email)
    lands on the expired edition by its token, is stored and not applied, and
    the notice says what is true of an edition that was never sent. Nothing
    can send it: the broadcast's claim refuses an EXPIRED row."""
    from ai_news import digest

    old, today, prov = await _held_then_superseded(session, monkeypatch)
    await _tick(session, prov, _FakeMailgun())
    assert old.status == IssueStatus.EXPIRED

    c = await review.record_reply(session, token="tok-old", sender="m@x.com", body="send it")
    await session.flush()
    assert c.issue_id == old.id and old.status == IssueStatus.EXPIRED
    fake = _FakeMailgun()
    assert await review.notify_if_reply_unapplied(session, c.id, client=fake) is True
    (mail,) = fake.sent
    assert "expired" in mail["subject"] and "NOT applied" in mail["subject"]
    # A reply to the notice routes back to this edition by its token.
    assert mail["subject"].endswith(" [ai-news#tok-old]")
    body = mail["text"]
    assert "never sent and no longer can be" in body and "send it" in body
    assert "reply to that morning's preview with the story's link" in body
    # Nothing here is the sent-edition notice: no archive copy, no correction.
    assert "Correction:" not in body and "subscribers received" not in body

    quiet = _FakeMailgun()
    assert await _tick(session, prov, quiet) == []        # no pass picks it up again
    assert await digest.send_issue(session, old, client=quiet) == 0
    assert old.status == IssueStatus.EXPIRED and quiet.sent == []


def test_both_hold_alerts_say_how_an_unanswered_hold_ends():
    """The HELD emails used to say the edition "stays held" with no end. Each
    now carries the one sentence the expiry makes true."""
    import inspect

    assert "expires unsent" in review._EXPIRY_SENTENCE
    assert "when a later edition goes out" in review._EXPIRY_SENTENCE
    for fn in (review._alert_revise_failure, review._alert_stub_hold):
        assert "_EXPIRY_SENTENCE" in inspect.getsource(fn)
