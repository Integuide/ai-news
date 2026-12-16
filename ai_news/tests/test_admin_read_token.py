"""The read-only admin token (``AINEWS_ADMIN_READ_TOKEN``, 2026-11-20).

It exists so a Claude session or a CI job can read costs, counts and the
retro/audit exports without the token that can broadcast to every
subscriber. What these tests hold it to:

- every route under ``/admin`` is classified here, so a new one fails the
  walk until someone decides which side it is on;
- the read token gets 200 on exactly the read routes and 403 on every other
  gated route, the POST included (and no run starts);
- nothing the read token reads carries an email address: addresses are
  planted everywhere they can come from, the full token's responses are
  checked to carry them (so the absence means something), and the read
  token's are checked to carry none;
- the full token is unchanged, an unset read token is simply off, and two
  equal tokens shut the admin API (503) rather than hand out the full one.

Driven through httpx's ASGITransport so the real app (auth, the masking
route class) serves requests over the in-memory engine the tests seed.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient

import server.admin as admin
from ai_news import config, reconfirm
from ai_news.models import (
    AuthorNote,
    Comment,
    CommentAuthor,
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    ReviewCommentKind,
    Subscriber,
    SubscriberEvent,
    SubscriberEventType,
    SubscriberList,
    SubscriberStatus,
    TipSubmission,
)
from integuide.privacy import mask_addresses, mask_email

FULL = "full-token-for-tests"
READ = "read-token-for-tests"

# Every admin route, by what the read token may do with it.
READ_ROUTES = {
    ("GET", "/admin/api/access"),          # which token this is; reads nothing
    ("GET", "/admin/api/overview"),        # counts + config; the maintainer's address masked
    ("GET", "/admin/api/today"),           # today's edition and its review state
    ("GET", "/admin/api/analytics"),       # subscriber counts by day
    ("GET", "/admin/api/churn"),           # departures, pseudonymised
    ("GET", "/admin/api/reconfirmation"),  # the reconfirmation as counts and dates
    ("GET", "/admin/api/costs"),           # the LLM ledger
    ("GET", "/admin/api/review-timing"),   # the review loop's clock
    ("GET", "/admin/api/retro"),           # the weekly retro's export
    ("GET", "/admin/api/selection-audit"), # the monthly audit's export
    ("GET", "/admin/api/status"),          # the run in progress, if any
    ("GET", "/admin/api/issues"),          # the last 30 editions
    ("GET", "/admin/api/issues/{issue_id}"),
    ("GET", "/admin/api/issues/{issue_id}/preview"),
    ("GET", "/admin/api/comments"),        # comment counts per edition, no text
    ("GET", "/admin/api/comments/recent"), # comments' words and names; no addresses
    ("GET", "/admin/api/funding"),         # the funding table and lead counts; no people
}
FULL_ONLY_ROUTES = {
    ("GET", "/admin/api/subscribers"),      # recent signups, by address
    ("GET", "/admin/api/subscribers.txt"),  # the whole list, by address
    ("POST", "/admin/api/run"),             # runs the pipeline, sends
    ("POST", "/admin/api/comments/{comment_id}/{action}"),       # hide / delete
    ("POST", "/admin/api/comment-authors/{author_id}/{action}"), # block
}
# The panel's static page: no data, no token, nothing to gate.
PUBLIC_ROUTES = {("GET", "/admin"), ("GET", "/admin/")}

# Planted below, each where the read routes could otherwise echo it.
MAINTAINER = "maintainer.person@example.org"
REVIEWER = "reviewer.person@example.org"
ADDRESSES = {
    MAINTAINER, REVIEWER,
    "digest.reader@example.org", "raw.reader@example.org", "gone.reader@example.org",
    "unmatched.bounce@example.org", "named.in.reply@example.org",
    "tipster.person@example.org", "author.person@example.org",
    "ops.note@example.org", "press.office@example.org", "log.line@example.org",
    # Text we didn't compose: an internationalised address, a trailing number.
    "jörg.müller@exämple.de", "trailing.number@acme.example.net",
}
# In a forwarded tip, under the maintainer's own note: other people's data.
FORWARDED_NAME, FORWARDED_PHONE = "Tipster Person", "+61 491 570 156"
RUN_DAY = date(2026, 11, 20)
# Address-shaped but not addresses: masking must leave them whole.
VERSIONED_TITLE = "claude-code@2.1.0 released"
VERSIONED_URL = "https://cdn.jsdelivr.net/npm/react@18.3.1/index.js"


@pytest.fixture
def tokens(monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", FULL)
    monkeypatch.setattr(config, "ADMIN_READ_TOKEN", READ)
    monkeypatch.setattr(config, "MAINTAINER_EMAIL", MAINTAINER)
    monkeypatch.setattr(config, "REVIEW_EMAIL", REVIEWER)
    # The run manager is process-wide: a fresh log buffer for the line _seed plants.
    monkeypatch.setattr(admin._manager, "_buffer", admin._LogBuffer())


@pytest.fixture
def no_run(monkeypatch):
    """Fail the test if anything tries to start a pipeline run."""
    def refuse(action, mode):
        pytest.fail(f"a run was started ({mode})")
    monkeypatch.setattr(admin._manager, "start", refuse)


def _admin_routes() -> set[tuple[str, str]]:
    """Every (method, path) under /admin the app serves: each feature router's
    own routes, which main.py mounts whole (on FastAPI 0.16x ``app.routes``
    holds wrappers, so the routers are where to look)."""
    import server.main  # noqa: F401  (imports every feature, registering its router)
    from ai_news.features import iter_features

    found = set()
    for feature in iter_features():
        for route in feature.router.routes if feature.router is not None else ():
            if isinstance(route, APIRoute) and route.path.startswith("/admin"):
                found |= {(m, route.path) for m in route.methods}
    return found


async def _call(method: str, url: str, token: str | None, *, bearer=False):
    from server.main import app

    headers = {}
    if token:
        headers = {"Authorization": f"Bearer {token}"} if bearer else {"X-Admin-Token": token}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        return await c.request(method, url, headers=headers,
                               json={"mode": "preview"} if method == "POST" else None)


def _url(path: str, issue_id) -> str:
    url = path.replace("{issue_id}", str(issue_id))
    url = url.replace("{comment_id}", str(issue_id)).replace("{author_id}", str(issue_id))
    url = url.replace("{action}", "block" if "comment-authors" in path else "hide")
    if path == "/admin/api/reconfirmation":
        url += "?from=2026-07-15&to=2026-07-25"
    return url


async def _seed(session) -> Issue:
    """One of everything a read route reports, each carrying an address."""
    now = datetime.now(timezone.utc)
    july = datetime(2026, 7, 18, 2, tzinfo=timezone.utc)
    digest = Subscriber(email="digest.reader@example.org", email_normalized="digest.reader@example.org",
                        list_key=SubscriberList.DIGEST, status=SubscriberStatus.ACTIVE,
                        created_at=july, confirm_token="pending-tok", confirm_sent_at=now - timedelta(days=9))
    raw = Subscriber(email="raw.reader@example.org", email_normalized="raw.reader@example.org",
                     list_key=SubscriberList.RAW, status=SubscriberStatus.ACTIVE, created_at=july)
    gone = Subscriber(email="gone.reader@example.org", email_normalized="gone.reader@example.org",
                      list_key=SubscriberList.DIGEST, status=SubscriberStatus.UNSUBSCRIBED,
                      created_at=july, unsubscribed_at=now - timedelta(days=1))
    session.add_all([digest, raw, gone])
    await session.flush()
    session.add_all([
        SubscriberEvent(subscriber_id=gone.id, event=SubscriberEventType.UNSUBSCRIBED,
                        source="email-link", created_at=now - timedelta(days=1)),
        # An unmatched deliverability event keeps its address only in meta.
        SubscriberEvent(subscriber_id=None, event=SubscriberEventType.BOUNCED, source="mailgun",
                        meta={"email": "unmatched.bounce@example.org", "code": "550"},
                        created_at=now - timedelta(days=1)),
    ])
    issue = Issue(
        run_date=config.editorial_today(), status=IssueStatus.IN_REVIEW,
        subject="Digest: the lead story", intro="Intro.", item_count=1,
        review_sent_at=now - timedelta(hours=1),
        ops_notes=[{"stage": "send", "message": "deferred for ops.note@example.org",
                    "count": 1, "at": now.strftime("%Y-%m-%d %H:%M UTC")}],
    )
    session.add(issue)
    await session.flush()
    item = Item(url=VERSIONED_URL, title=VERSIONED_TITLE, blurb="Ask press.office@example.org.",
                relevance_score=90, categories={}, issue_id=issue.id,
                status=ItemStatus.INCLUDED, position=1)
    session.add(item)
    await session.flush()
    session.add_all([
        ReviewComment(issue_id=issue.id, sender=REVIEWER, kind=str(ReviewCommentKind.REVIEW),
                      body="Thank named.in.reply@example.org and jörg.müller@exämple.de "
                           "(or trailing.number@acme.example.net.1) for this one.", created_at=now),
        TipSubmission(sender=REVIEWER, subject="Fwd: a story",
                      body="Worth a look.\n\n---------- Forwarded message ---------\n"
                           f"From: {FORWARDED_NAME} <tipster.person@example.org>\n"
                           f"Phone: {FORWARDED_PHONE}\nhttps://e.com/tip", received_at=now),
        AuthorNote(issue_id=issue.id, item_id=item.id, recipient_email="author.person@example.org",
                   author_name="An Author", subject="Thanks", body="Thanks.",
                   approval_token="note-tok", created_at=now),
    ])
    # A reader's comment: the commenter's own address must not come back,
    # nor one they typed into the comment.
    author = CommentAuthor(subscriber_id=digest.id, display_name="A Reader", name_key="areader")
    session.add(author)
    await session.flush()
    session.add(Comment(issue_id=issue.id, author_id=author.id, item_id=item.id,
                        body="Typed by a reader: ops.note@example.org", created_at=now))
    await session.commit()
    admin._manager._buffer.lines.append("12:00:00 INFO ai_news: sent to log.line@example.org")
    return issue


async def test_every_admin_route_is_classified():
    """A new admin route fails here until it is put on one side: the read
    token can't reach it in the meantime (``require_admin`` refuses it)."""
    assert _admin_routes() == READ_ROUTES | FULL_ONLY_ROUTES | PUBLIC_ROUTES


async def test_read_token_opens_exactly_the_read_routes(engine, session, tokens, no_run):
    issue = await _seed(session)
    for method, path in sorted(_admin_routes()):
        r = await _call(method, _url(path, issue.id), READ)
        if (method, path) in READ_ROUTES | PUBLIC_ROUTES:
            assert r.status_code == 200, (method, path, r.status_code, r.text[:200])
        else:
            assert r.status_code == 403, (method, path, r.status_code)
            assert "AINEWS_ADMIN_TOKEN" in r.json()["detail"]
    # The Bearer form reaches the same gate.
    assert (await _call("GET", "/admin/api/costs", READ, bearer=True)).status_code == 200
    assert (await _call("GET", "/admin/api/subscribers", READ, bearer=True)).status_code == 403
    assert (await _call("GET", "/admin/api/access", READ)).json() == {"access": "read"}


async def test_full_token_is_unchanged(engine, session, tokens):
    issue = await _seed(session)
    for method, path in sorted(_admin_routes()):
        if method != "GET":
            continue  # the run lifecycle under the full token: tests/test_admin.py
        r = await _call(method, _url(path, issue.id), FULL)
        assert r.status_code == 200, (method, path, r.status_code, r.text[:200])
    assert (await _call("GET", "/admin/api/access", FULL)).json() == {"access": "full"}
    # Nothing masked for the full token.
    subs = (await _call("GET", "/admin/api/subscribers", FULL)).json()["subscribers"]
    assert "digest.reader@example.org" in {s["email"] for s in subs}
    overview = (await _call("GET", "/admin/api/overview", FULL)).json()
    assert overview["env"]["maintainer_email"] == MAINTAINER


async def test_nothing_the_read_token_reads_carries_an_address(engine, session, tokens):
    issue = await _seed(session)
    full_text, read_text = "", ""
    for method, path in sorted(READ_ROUTES):
        url = _url(path, issue.id)
        full, read = await _call(method, url, FULL), await _call(method, url, READ)
        assert full.status_code == read.status_code == 200, path
        full_text += full.text
        read_text += read.text
        for address in ADDRESSES:
            # Not even part of one: its local part is what names the person.
            assert address.split("@")[0] not in read.text, (path, address)
        # Not just the planted ones: no address-shaped token survives at all,
        # judged by the masker and, independently of it, by "a letter or digit,
        # @, a letter" (a version pin like react@18.3.1 has a digit after @).
        assert mask_addresses(read.text) == read.text, path
        assert not re.search(r"[^\W_]@[^\W\d_]", read.text), path
        # Masking leaves the payload a valid document of the same kind.
        assert read.headers["content-type"] == full.headers["content-type"], path
        if path != "/admin/api/issues/{issue_id}/preview":
            read.json()
    # The positive control: the full token's responses DO carry these, so
    # their absence above is the masking, not data that never reached a route.
    for address in (MAINTAINER, REVIEWER, "named.in.reply@example.org",
                    "tipster.person@example.org", "ops.note@example.org",
                    "press.office@example.org", "log.line@example.org"):
        assert address in full_text, address
    # ... and the read token sees each in exactly the masked form the logs use
    # (a masker that read only part of a local part would leave the rest),
    # while a version pin in a title or URL comes through whole.
    # The forwarded part of a tip is withheld whole, so its address isn't
    # there even masked.
    withheld = {"tipster.person@example.org"}
    for address in ADDRESSES:
        if address in withheld:
            assert mask_email(address) not in read_text, address
        elif address in full_text:
            assert mask_email(address) in read_text, address
    assert VERSIONED_TITLE in read_text and VERSIONED_URL in read_text
    # A forwarded tip: the read token gets the maintainer's own note and the
    # links, not the forwarded mail's names and numbers; the full token, all.
    for token, has_forward in ((FULL, True), (READ, False)):
        (tip,) = (await _call("GET", "/admin/api/retro", token)).json()["tips"]
        assert tip["body"].startswith("Worth a look.")
        assert (FORWARDED_NAME in tip["body"]) is has_forward
        assert (FORWARDED_PHONE in tip["body"]) is has_forward
        assert tip["forward_withheld"] is (not has_forward)
        assert "https://e.com/tip" in tip["body_links"]


async def test_the_read_gate_refuses_a_route_that_does_not_mask(tokens):
    """require_admin_read on a router without the masking route class would
    hand the read token unmasked addresses, so it refuses to run there."""
    from fastapi import Depends, FastAPI
    from fastapi.routing import APIRouter

    plain = APIRouter()

    @plain.get("/admin/api/elsewhere")
    async def elsewhere(_: str = Depends(admin.require_admin_read)):
        return {"sender": REVIEWER}

    app = FastAPI()
    app.include_router(plain)
    async with AsyncClient(transport=ASGITransport(app=app, raise_app_exceptions=False),
                           base_url="http://t") as c:
        r = await c.get("/admin/api/elsewhere", headers={"X-Admin-Token": READ})
    assert r.status_code == 500 and REVIEWER not in r.text


def test_configured_tokens_are_stripped():
    """A stray space or newline around a token in .env can't make it unusable
    (the gate strips what is presented), nor hide a clash between the two."""
    import os
    import subprocess
    import sys

    def load(full, read):
        env = {**os.environ, "AINEWS_ADMIN_TOKEN": full, "AINEWS_ADMIN_READ_TOKEN": read}
        return subprocess.run(
            [sys.executable, "-c", "from ai_news import config; "
             "print(repr(config.ADMIN_TOKEN), repr(config.ADMIN_READ_TOKEN))"],
            env=env, capture_output=True, text=True, check=True,
        ).stdout.strip()

    read = "r" * 43
    assert load(" full-x\n", f"\t{read} ") == f"'full-x' '{read}'"
    # A template placeholder uncommented as-is, or a short value, is off.
    assert load("full-x", "<32+ RANDOM CHARS>") == "'full-x' None"
    assert load("full-x", "short-read") == "'full-x' None"


async def test_an_unset_read_token_is_off(engine, session, tokens, monkeypatch):
    issue = await _seed(session)
    monkeypatch.setattr(config, "ADMIN_READ_TOKEN", None)
    for method, path in sorted(_admin_routes() - PUBLIC_ROUTES):
        if method != "GET":
            continue
        assert (await _call(method, _url(path, issue.id), READ)).status_code == 401, path
    assert (await _call("GET", "/admin/api/retro", FULL)).status_code == 200


@pytest.mark.parametrize("read_value", [FULL, f" {FULL}\n"])
async def test_equal_tokens_shut_the_admin_api(engine, session, tokens, monkeypatch, no_run, read_value):
    """Equal tokens mean the value handed out as read-only is the full one:
    neither works until they differ, and the 503 says why."""
    issue = await _seed(session)
    monkeypatch.setattr(config, "ADMIN_READ_TOKEN", read_value)
    for method, path in sorted(_admin_routes() - PUBLIC_ROUTES):
        r = await _call(method, _url(path, issue.id), FULL)
        assert r.status_code == 503, (method, path, r.status_code)
        assert "must differ" in r.json()["detail"]


async def test_no_full_token_means_no_admin_api(engine, session, tokens, monkeypatch, no_run):
    """The read token alone never turns the admin API on."""
    monkeypatch.setattr(config, "ADMIN_TOKEN", None)
    for method, path in sorted(_admin_routes() - PUBLIC_ROUTES):
        r = await _call(method, _url(path, "00000000-0000-0000-0000-000000000000"), READ)
        assert r.status_code == 503, (method, path)


async def test_reconfirmation_counts(engine, session, tokens, monkeypatch):
    """The maintainer's question as counts: how many digest readers are active, how
    many are still pending and when they lapse, how many are left after."""
    monkeypatch.setattr(config, "RECONFIRM_DAYS", 14)
    asked = datetime(2026, 11, 11, 3, tzinfo=timezone.utc)
    july = datetime(2026, 7, 18, 2, tzinfo=timezone.utc)

    def sub(email, *, list_key=SubscriberList.DIGEST, status=SubscriberStatus.ACTIVE,
            created=july, token=None, sent_at=None):
        return Subscriber(email=email, email_normalized=email, list_key=list_key, status=status,
                          created_at=created, confirm_token=token, confirm_sent_at=sent_at)

    rows = {
        "pending": sub("p1@x.org", token="t1", sent_at=asked),
        "pending2": sub("p2@x.org", token="t2", sent_at=asked),
        "pending_raw": sub("p3@x.org", list_key=SubscriberList.RAW, token="t3", sent_at=asked),
        "clicked": sub("c1@x.org"),
        "lapsed": sub("l1@x.org", status=SubscriberStatus.UNSUBSCRIBED, token="t4", sent_at=asked),
        "to_ask": sub("a1@x.org"),
        "outside": sub("o1@x.org", created=datetime(2026, 9, 1, tzinfo=timezone.utc)),
    }
    session.add_all(rows.values())
    await session.flush()
    session.add_all([
        SubscriberEvent(subscriber_id=rows["clicked"].id, event=SubscriberEventType.RECONFIRMED),
        SubscriberEvent(subscriber_id=rows["lapsed"].id, event=SubscriberEventType.UNSUBSCRIBED,
                        source=reconfirm.EXPIRED_SOURCE),
    ])
    await session.commit()

    body = (await _call("GET", "/admin/api/reconfirmation?from=2026-07-15&to=2026-07-25", READ)).json()
    # Active digest: two pending, clicked, to_ask, outside the window.
    assert body["active_subscribers"] == {"digest": 5, "raw": 1}
    assert body["pending"] == {"digest": 2, "raw": 1}
    assert body["digest_active_after_pending_lapse"] == 3
    # Sent 11 Nov (Sydney) + 14 days: the last day to click is 25 Nov.
    assert body["pending_by_last_day"] == [{
        "last_day": "2026-11-25", "lapses_at": "2026-11-25T13:00:00+00:00", "digest": 2, "raw": 1,
    }]
    assert body["cohort"]["digest"] == {
        "to_ask": 1, "pending": 2, "reconfirmed": 1, "lapsed": 1, "left": 0, "skipped": 0,
    }
    assert body["cohort"]["all"]["pending"] == 3
    # Counts and dates only.
    assert "@" not in str(body)

    bare = (await _call("GET", "/admin/api/reconfirmation", READ)).json()
    assert bare["cohort"] is None and bare["pending"] == body["pending"]
    for bad in ("?from=2026-07-15", "?to=2026-07-25", "?from=2026-07-25&to=2026-07-15"):
        assert (await _call("GET", "/admin/api/reconfirmation" + bad, READ)).status_code == 400, bad


_NOTE = "Worth a look, maybe a source."
_FWD = "Jane Smith"


@pytest.mark.parametrize("subject, body, note", [
    ("Fwd: x", f"{_NOTE}\n\n---------- Forwarded message ---------\nFrom: {_FWD} <j@a.org>\n", _NOTE),
    ("FW: x", f"{_NOTE}\r\n\r\n________________________________\r\nFrom:\xa0{_FWD}\r\nSent: Mon\r\n", _NOTE),
    ("x", f"{_NOTE}\nFrom:\xa0{_FWD}\n", _NOTE),
    ("x", f"{_NOTE}\n*From:* {_FWD}\n", _NOTE),
    ("x", f"{_NOTE}\n> From: {_FWD}\n", _NOTE),
    ("x", f"{_NOTE}\nOn Mon, 3 Nov 2026, {_FWD} <j@a.org> wrote:\n> hi\n", _NOTE),
    ("WG: x", f"{_NOTE}\n-------- Weitergeleitete Nachricht --------\nVon: {_FWD}\n", _NOTE),
    ("TR: x", f"{_NOTE}\nDe : {_FWD}\nEnvoyé : lundi\n", _NOTE),
    ("x", f"{_NOTE}\nFrom:\n{_FWD}\n", _NOTE),
    # No marker: the first line with an address is where the note ends.
    ("x", f"{_NOTE}\n{_FWD} | jane.smith@acme.example.net | +61 491 570 156\n", _NOTE),
    # Looks forwarded, no cut point found: no body at all.
    ("Fwd: the newsletter", f"{_FWD}'s newsletter, issue 12, call +61 491 570 156", ""),
    ("x", f"<html><body><p>{_FWD}</p></body></html>", ""),
    # A plain note with no forward is kept whole.
    ("A story", f"{_NOTE}\nhttps://e.com/story", f"{_NOTE}\nhttps://e.com/story"),
])
def test_a_tips_own_note_never_carries_the_forward(subject, body, note):
    tip = TipSubmission(subject=subject, body=body)
    out = admin._tip_own_note(tip)
    assert out == note
    assert _FWD not in out and "+61" not in out


async def test_a_plain_tip_with_a_trailing_newline_is_not_a_withheld_forward(session):
    """The note is rstripped, so a tip with no forward but a trailing newline
    must not report ``forward_withheld`` (the PR 1033 review's nit)."""
    now = datetime.now(timezone.utc)
    session.add(TipSubmission(sender=REVIEWER, subject="A story",
                              body=f"{_NOTE}\nhttps://e.com/story\n\n", received_at=now))
    await session.commit()
    (tip,) = await admin._retro_tips(session, now.date() - timedelta(days=1), own_note_only=True)
    assert tip["body"] == f"{_NOTE}\nhttps://e.com/story"
    assert tip["forward_withheld"] is False


async def test_a_refused_or_clashing_read_token_is_logged_at_startup(monkeypatch, caplog):
    monkeypatch.setattr(config, "ADMIN_TOKEN", FULL)
    monkeypatch.setattr(config, "ADMIN_READ_TOKEN", None)
    monkeypatch.setattr(config, "ADMIN_READ_TOKEN_REFUSED", "it is under 32 characters")
    with caplog.at_level("WARNING", logger="ai_news.admin"):
        await admin._warn_about_admin_tokens(None)
    monkeypatch.setattr(config, "ADMIN_READ_TOKEN_REFUSED", None)
    monkeypatch.setattr(config, "ADMIN_READ_TOKEN", FULL)
    with caplog.at_level("WARNING", logger="ai_news.admin"):
        await admin._warn_about_admin_tokens(None)
    text = caplog.text
    assert "set but off: it is under 32 characters" in text and "until they differ" in text


def test_the_forward_cut_reads_a_long_dash_line_in_linear_time():
    """Tips are capped at 20,000 characters and the cut runs on the event loop:
    a line of dashes must not cost a quadratic regex search."""
    import time

    for body in ("-" * 20_000, "note\n" + "-" * 19_990 + "x", "- " * 10_000):
        start = time.perf_counter()
        admin._tip_own_note(TipSubmission(subject="x", body=body))
        assert time.perf_counter() - start < 0.5, body[:20]
