"""Tests for the ops/admin panel.

Three layers, all hermetic (SQLite, no network, no live LLM/Mailgun):
- ``send_issue`` recipient-override / mark_sent / subject_prefix behaviour,
- the in-process ``RunManager`` (background run, log capture, error, concurrency),
- the token-gated HTTP endpoints (503 disabled / 401 / overview / run lifecycle).
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timedelta, timezone

import pytest

import server.admin as admin
from ai_news import config, digest
from ai_news.models import (
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    ReviewCommentKind,
    Source,
    SourceType,
    Subscriber,
    SubscriberStatus,
    TipSubmission,
)
from ai_news.pipeline.run import RunSummary


class _FakeMailgun:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        self.sent.append({"to": to, "subject": subject, "text": text, "html": html,
                          "reply_to": reply_to, "headers": headers})
        return {"id": "fake"}


def _issue_with_items() -> tuple[Issue, list[Item]]:
    issue = Issue(
        run_date=date(2026, 5, 31),
        status=IssueStatus.ASSEMBLED,
        subject="AI News — test",
        intro="Intro.",
        item_count=2,
    )
    items = [
        Item(url="https://e.com/1", title="Item one", blurb="Why one.",
             relevance_score=90, categories={}),
        Item(url="https://e.com/2", title="Item two", blurb="Why two.",
             relevance_score=70, categories={}),
    ]
    return issue, items


async def _persist_issue(session, *, subscribers=()) -> Issue:
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        session.add(it)
    for sub in subscribers:
        session.add(sub)
    await session.flush()
    return issue


# --- send_issue overrides ---------------------------------------------------


async def test_recipient_override_sends_only_to_one(session):
    me = Subscriber(email="me@x.com", email_normalized="me@x.com",
                    status=SubscriberStatus.ACTIVE, unsubscribe_token="realtoken")
    other = Subscriber(email="other@x.com", email_normalized="other@x.com",
                       status=SubscriberStatus.ACTIVE)
    issue = await _persist_issue(session, subscribers=[me, other])

    fake = _FakeMailgun()
    sent = await digest.send_issue(
        session, issue, client=fake,
        recipient_override="me@x.com", mark_sent=False, subject_prefix="[staging test] ",
    )
    assert sent == 1
    assert [m["to"] for m in fake.sent] == ["me@x.com"]
    assert fake.sent[0]["subject"].startswith("[staging test] ")
    # Reused the real subscriber's unsubscribe token in the rendered email.
    assert "realtoken" in fake.sent[0]["text"]
    # Not marked sent → the real broadcast can still go out later.
    assert issue.status == IssueStatus.ASSEMBLED
    assert issue.recipient_count == 0
    assert issue.sent_at is None


async def test_recipient_override_without_subscriber_uses_placeholder(session):
    issue = await _persist_issue(session)  # no subscribers at all
    fake = _FakeMailgun()
    sent = await digest.send_issue(
        session, issue, client=fake, recipient_override="ghost@x.com", mark_sent=False,
    )
    assert sent == 1
    assert fake.sent[0]["to"] == "ghost@x.com"
    assert "token=preview" in fake.sent[0]["text"]


async def test_override_does_not_send_to_subscribers(session):
    # An override must NOT fan out to the active list even if one exists.
    active = Subscriber(email="real@x.com", email_normalized="real@x.com",
                        status=SubscriberStatus.ACTIVE)
    issue = await _persist_issue(session, subscribers=[active])
    fake = _FakeMailgun()
    await digest.send_issue(session, issue, client=fake, recipient_override="me@x.com",
                            mark_sent=False)
    assert [m["to"] for m in fake.sent] == ["me@x.com"]


# --- _send_latest -----------------------------------------------------------


async def test_send_latest_no_issue_raises(engine):
    with pytest.raises(RuntimeError):
        await admin._send_latest(recipient_override="me@x.com", mark_sent=False,
                                 subject_prefix="")


async def test_send_latest_targets_most_recent(engine, session, monkeypatch):
    issue = await _persist_issue(session)
    await session.commit()  # so _send_latest's own session_scope sees it

    calls: dict = {}

    async def fake_send_issue(sess, iss, **kwargs):
        calls.update(kwargs)
        calls["issue_id"] = str(iss.id)
        return 1

    monkeypatch.setattr(admin, "send_issue", fake_send_issue)
    out = await admin._send_latest(recipient_override="me@x.com", mark_sent=False,
                                   subject_prefix="[t] ")
    assert out["sent_to"] == 1
    assert out["issue_id"] == str(issue.id)
    assert calls["recipient_override"] == "me@x.com"
    assert calls["mark_sent"] is False
    assert calls["subject_prefix"] == "[t] "


async def test_send_all_refuses_already_sent_issue(engine, session, monkeypatch):
    """The real broadcast (send_all) must never re-send a SENT issue — that
    would double-email every subscriber and clobber sent_at/recipient_count.
    A maintainer test send on the same SENT issue stays allowed."""
    issue = await _persist_issue(session)
    issue.status = IssueStatus.SENT
    issue.sent_at = datetime.now(timezone.utc)
    issue.recipient_count = 7
    await session.commit()  # so _send_latest's own session_scope sees it

    sends: list = []

    async def fake_send_issue(sess, iss, **kwargs):
        sends.append(kwargs)
        return 1

    monkeypatch.setattr(admin, "send_issue", fake_send_issue)
    with pytest.raises(RuntimeError, match="already SENT"):
        await admin._send_latest(recipient_override=None, mark_sent=True,
                                 subject_prefix="")
    assert sends == []  # refused before any send

    # send_test mode (override + mark_sent=False) still works on a SENT issue.
    out = await admin._send_latest(recipient_override="me@x.com", mark_sent=False,
                                   subject_prefix="[t] ")
    assert out["sent_to"] == 1 and len(sends) == 1


async def test_send_all_re_reads_the_issue_under_the_send_lock(engine, session, monkeypatch):
    """Code review: send_all took the send lock but broadcast from the Issue
    it loaded before taking it — so a finalize that revised (or sent) in
    between left it mailing stale columns. It re-reads under the lock and
    refuses an issue that went out meanwhile."""
    from sqlalchemy import update

    issue = await _persist_issue(session)
    issue.status = IssueStatus.IN_REVIEW
    await session.commit()

    async def _lock_while_a_finalize_sends(sess, iss):
        await sess.execute(
            update(Issue).where(Issue.id == iss.id)
            .values(status=IssueStatus.SENT, sent_at=datetime.now(timezone.utc))
            .execution_options(synchronize_session=False)
        )
        return True

    sends: list = []

    async def fake_send_issue(sess, iss, **kwargs):
        sends.append(kwargs)
        return 1

    monkeypatch.setattr(admin, "try_lock_issue_for_send", _lock_while_a_finalize_sends)
    monkeypatch.setattr(admin, "send_issue", fake_send_issue)
    with pytest.raises(RuntimeError, match="sent while this request waited"):
        await admin._send_latest(recipient_override=None, mark_sent=True,
                                 subject_prefix="")
    assert sends == []


# --- RunManager -------------------------------------------------------------


async def test_run_manager_runs_and_captures_logs(engine):
    logging.getLogger("ai_news").setLevel(logging.INFO)
    mgr = admin.RunManager()

    async def action():
        logging.getLogger("ai_news.pipeline._t").info("hello from the run")
        return RunSummary("iid", "2026-05-31", 3, 2, 1, "Subj", 0)

    rid = mgr.start(lambda: action(), "preview")
    assert rid == 1
    await mgr._task
    snap = mgr.snapshot()
    assert snap["state"] == "done"
    assert snap["summary"]["ingested"] == 3
    assert snap["finished_at"] is not None
    assert any("hello from the run" in line for line in snap["logs"])
    # Buffer handler detached after the run (no lingering handler on 'ai_news').
    assert mgr._buffer not in logging.getLogger("ai_news").handlers


async def test_run_manager_rejects_concurrent(engine):
    mgr = admin.RunManager()
    gate = asyncio.Event()

    async def slow():
        await gate.wait()
        return RunSummary("i", "d", 0, 0, 0, None, 0)

    assert mgr.start(lambda: slow(), "preview") == 1
    assert mgr.start(lambda: slow(), "preview") is None  # busy → refused
    gate.set()
    await mgr._task
    assert mgr.state == "done"


async def test_run_manager_captures_error(engine):
    mgr = admin.RunManager()

    async def boom():
        raise ValueError("kaboom")

    mgr.start(lambda: boom(), "preview")
    await mgr._task
    assert mgr.state == "error"
    assert "kaboom" in (mgr.error or "")


# --- HTTP endpoints ---------------------------------------------------------


def _hdr(token: str) -> dict:
    return {"X-Admin-Token": token}


def pathlib_Path(p):
    import pathlib

    return pathlib.Path(p)


def _a_live_pid_that_is_not(mine: int) -> int:
    """A pid that exists but isn't ours, so `read()` sees a live foreign run.

    PID 1 always exists; under the deployment both units run as the same user,
    and run_state treats a PermissionError as "exists" anyway.
    """
    return 1 if mine != 1 else 2


def test_admin_page_is_served(client):
    r = client.get("/admin")
    assert r.status_code == 200
    assert "Ops panel" in r.text


def test_admin_disabled_returns_503(client, monkeypatch):
    """With no AINEWS_ADMIN_TOKEN every data/action endpoint under /admin/api
    is a 503 — walked off the router, so a new endpoint can't quietly skip
    the ``require_admin`` gate (the page shell itself stays public)."""
    from fastapi.routing import APIRoute

    monkeypatch.setattr(config, "ADMIN_TOKEN", None, raising=False)
    api_routes = [
        (r.path, sorted(r.methods)) for r in admin.router.routes
        if isinstance(r, APIRoute) and r.path.startswith("/admin/api/")
    ]
    assert len(api_routes) >= 8  # overview/analytics/costs/subscribers/retro/run/status/issues…
    for path, methods in api_routes:
        url = path.replace("{issue_id}", "00000000-0000-0000-0000-000000000000")
        for method in methods:
            r = client.request(
                method, url, json={"mode": "preview"} if method == "POST" else None
            )
            assert r.status_code == 503, (method, url, r.status_code)
    assert client.get("/admin").status_code == 200


def test_admin_requires_valid_token(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    assert client.get("/admin/api/overview").status_code == 401
    assert client.get("/admin/api/overview", headers=_hdr("nope")).status_code == 401


def test_admin_non_ascii_token_is_401_not_500(client, monkeypatch):
    # A WRONG token carrying a non-ASCII char (an interior non-breaking space, an
    # accented letter) must be a clean 401, never a 500: secrets.compare_digest
    # raises TypeError on a non-ASCII *str*, which previously surfaced as a 500.
    # An interior \xa0 can't be stripped into a match, so these stay wrong.
    # (Headers sent as latin-1 bytes to mimic the browser — httpx won't
    # ASCII-encode a non-ASCII str.)
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    for bad in ("se\xa0cret", "café", "nope"):
        headers = {"X-Admin-Token": bad.encode("latin-1")}
        assert client.get(
            "/admin/api/overview", headers=headers
        ).status_code == 401, bad


async def test_admin_token_surrounding_whitespace_is_trimmed(monkeypatch):
    # The correct token with stray surrounding whitespace — including a
    # non-breaking space (\xa0), the classic paste artifact — authenticates,
    # because require_admin strip()s it before the byte comparison. Tested by
    # calling require_admin directly: the HTTP TestClient re-encodes a raw \xa0
    # header byte to UTF-8 on the wire, so it can't deliver a clean trailing \xa0.
    from fastapi import HTTPException

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    for ok in ("secret\xa0", "\xa0secret", "\xa0secret\xa0", " secret ", "\tsecret\n"):
        await admin.require_admin(x_admin_token=ok)  # returns None == authenticated
    # A wrong token — including interior non-ASCII that strip() can't remove — is
    # still rejected with 401 (and never a 500).
    for bad in ("se\xa0cret", "café", "wrong"):
        with pytest.raises(HTTPException) as ei:
            await admin.require_admin(x_admin_token=bad)
        assert ei.value.status_code == 401


def test_admin_overview_ok(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    r = client.get("/admin/api/overview", headers=_hdr("secret"))
    assert r.status_code == 200
    body = r.json()
    assert {"env", "counts", "latest_issue", "run"} <= set(body)
    assert body["env"]["db"] == "sqlite"
    assert "active_subscribers" in body["counts"]


def test_admin_subscribers_requires_token(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    assert client.get("/admin/api/subscribers").status_code in (401, 403)


def test_admin_subscribers_newest_first(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    from ai_news import antispam

    for email in ("first@example.net", "second@example.net"):
        r = client.post(
            "/subscribe",
            json={"email": email, "form_ts": antispam.new_challenge()[1]},
        )
        assert r.json()["ok"] is True

    r = client.get("/admin/api/subscribers?limit=100", headers=_hdr("secret"))
    assert r.status_code == 200
    subs = r.json()["subscribers"]
    emails = [s["email"] for s in subs]
    assert {"first@example.net", "second@example.net"} <= set(emails)
    # Newest first, and each row carries the audit-relevant fields.
    created = [s["created_at"] for s in subs]
    assert created == sorted(created, reverse=True)
    assert {"email", "list", "status", "source", "created_at"} <= set(subs[0])


def test_admin_subscribers_plaintext_export(client, monkeypatch):
    """The plaintext export: every matching address, one per line, sorted,
    defaulting to what a digest send reaches (digest + active), uncapped."""
    import sqlite3

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    assert client.get("/admin/api/subscribers.txt").status_code in (401, 403)

    from ai_news import antispam

    def signup(email, list_key="digest"):
        r = client.post(
            "/subscribe",
            json={"email": email, "form_ts": antispam.new_challenge()[1], "list": list_key},
        )
        assert r.json()["ok"] is True, r.text

    signup("zed@example.net")
    signup("alpha@example.net")
    signup("gone@example.net")
    signup("raw-only@example.net", "raw")
    signup("alpha@example.net", "raw")  # on both lists
    # Flip one digest row to unsubscribed straight in the temp sqlite file.
    con = sqlite3.connect(str(config.DATABASE_URL).split("///", 1)[1])
    con.execute(
        "UPDATE subscribers SET status='unsubscribed' WHERE email='gone@example.net'"
    )
    con.commit()
    con.close()

    r = client.get("/admin/api/subscribers.txt", headers=_hdr("secret"))
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert r.text == "alpha@example.net\nzed@example.net\n"
    assert r.headers["x-subscriber-count"] == "2"

    r = client.get("/admin/api/subscribers.txt?list=all", headers=_hdr("secret"))
    assert r.text.splitlines() == ["alpha@example.net", "raw-only@example.net", "zed@example.net"]

    r = client.get("/admin/api/subscribers.txt?status=all", headers=_hdr("secret"))
    assert r.text.splitlines() == ["alpha@example.net", "gone@example.net", "zed@example.net"]

    r = client.get("/admin/api/subscribers.txt?list=raw", headers=_hdr("secret"))
    assert r.text.splitlines() == ["alpha@example.net", "raw-only@example.net"]
    assert r.headers["content-disposition"] == 'inline; filename="subscribers-raw-active.txt"'
    assert r.headers["cache-control"] == "no-store"

    r = client.get("/admin/api/subscribers.txt?list=raw&status=unsubscribed", headers=_hdr("secret"))
    assert r.text == ""
    assert r.headers["x-subscriber-count"] == "0"

    assert client.get("/admin/api/subscribers.txt?list=nope", headers=_hdr("secret")).status_code == 422


def test_admin_subscribers_plaintext_has_no_row_cap(client, monkeypatch):
    """The point versus /api/subscribers (capped at 500): the whole list."""
    import secrets
    import sqlite3
    import uuid

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    con = sqlite3.connect(str(config.DATABASE_URL).split("///", 1)[1])
    con.executemany(
        "INSERT INTO subscribers "
        "(id, email, email_normalized, status, list_key, unsubscribe_token) "
        "VALUES (?,?,?,?,?,?)",
        [
            (uuid.uuid4().hex, f"s{i:04d}@example.net", f"s{i:04d}@example.net",
             "active", "digest", secrets.token_urlsafe(32))
            for i in range(620)
        ],
    )
    con.commit()
    con.close()

    r = client.get("/admin/api/subscribers.txt", headers=_hdr("secret"))
    assert r.status_code == 200
    assert r.headers["x-subscriber-count"] == "620"
    assert len(r.text.splitlines()) == 620
    # ...where the JSON window really is capped.
    r = client.get("/admin/api/subscribers?limit=9999", headers=_hdr("secret"))
    assert len(r.json()["subscribers"]) == 500


def test_admin_run_bad_mode(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    # Unknown mode now fails pydantic Literal validation → 422.
    r = client.post("/admin/api/run", json={"mode": "nope"}, headers=_hdr("secret"))
    assert r.status_code == 422
    # Null/empty body too (body is now a required model).
    assert client.post("/admin/api/run", json=None, headers=_hdr("secret")).status_code == 422


def test_admin_run_send_test_requires_maintainer(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAINTAINER_EMAIL", "", raising=False)
    r = client.post("/admin/api/run", json={"mode": "run_send_test"}, headers=_hdr("secret"))
    assert r.status_code == 400


def test_admin_run_preview_lifecycle(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)

    async def fake_run_daily(*args, **kwargs):
        # Assert the preview action drives a no-send run.
        assert kwargs.get("send") is False
        return RunSummary("iid", "2026-05-31", 5, 3, 2, "Subj", 0)

    monkeypatch.setattr(admin, "run_daily", fake_run_daily)

    r = client.post("/admin/api/run", json={"mode": "preview"}, headers=_hdr("secret"))
    assert r.status_code == 200
    assert r.json()["ok"] is True

    st = {}
    for _ in range(60):
        st = client.get("/admin/api/status", headers=_hdr("secret")).json()
        if st["state"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert st["state"] == "done", st
    assert st["summary"]["ingested"] == 5


def test_admin_run_send_test_wiring(client, monkeypatch):
    """run_send_test forwards recipient_override / mark_sent / prefix to run_daily."""
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAINTAINER_EMAIL", "me@x.com", raising=False)
    captured: dict = {}

    async def fake_run_daily(*args, **kwargs):
        captured.update(kwargs)
        return RunSummary("iid", "2026-06-01", 2, 2, 2, "S", 1)

    monkeypatch.setattr(admin, "run_daily", fake_run_daily)
    r = client.post("/admin/api/run", json={"mode": "run_send_test"}, headers=_hdr("secret"))
    assert r.status_code == 200

    st = {}
    for _ in range(60):
        st = client.get("/admin/api/status", headers=_hdr("secret")).json()
        if st["state"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert st["state"] == "done", st
    assert captured.get("recipient_override") == "me@x.com"
    assert captured.get("mark_sent") is False
    assert captured.get("subject_prefix", "").startswith("[staging test]")


def test_admin_run_test_explicit_recipient(client, monkeypatch):
    """An explicit recipient targets the test send (e.g. a mail-tester.com
    address) instead of MAINTAINER_EMAIL — and works even without one set."""
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAINTAINER_EMAIL", "", raising=False)
    captured: dict = {}

    async def fake_run_daily(*args, **kwargs):
        captured.update(kwargs)
        return RunSummary("iid", "2026-06-01", 2, 2, 2, "S", 1)

    monkeypatch.setattr(admin, "run_daily", fake_run_daily)
    r = client.post(
        "/admin/api/run",
        json={"mode": "run_send_test", "recipient": "check@example.net"},
        headers=_hdr("secret"),
    )
    assert r.status_code == 200

    st = {}
    for _ in range(60):
        st = client.get("/admin/api/status", headers=_hdr("secret")).json()
        if st["state"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert st["state"] == "done", st
    assert captured.get("recipient_override") == "check@example.net"
    assert captured.get("mark_sent") is False


def test_admin_run_recipient_rejected_on_non_test_modes(client, monkeypatch):
    """A recipient must never ride a broadcast or preview — 400, not ignored."""
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    for mode in ("preview", "send_all"):
        r = client.post(
            "/admin/api/run",
            json={"mode": mode, "recipient": "x@example.net"},
            headers=_hdr("secret"),
        )
        assert r.status_code == 400, mode
        assert "test-send" in r.json()["detail"]


def test_admin_run_invalid_recipient_rejected(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    r = client.post(
        "/admin/api/run",
        json={"mode": "send_test", "recipient": "not-an-email"},
        headers=_hdr("secret"),
    )
    assert r.status_code == 400
    assert "Invalid test recipient" in r.json()["detail"]


# --- issue detail + preview (direct route calls) ----------------------------


async def test_issue_preview_has_working_unsub_link(session):
    """The preview footer must be a real /unsubscribe link, not the homepage."""
    issue = await _persist_issue(session)
    await session.flush()
    resp = await admin.issue_preview(str(issue.id), _=None, session=session)
    html = resp.body.decode()
    assert "Unsubscribe" in html
    assert "/unsubscribe?token=" in html  # regression guard for the base-URL bug


async def test_issue_preview_renders_html_email_escaped(session):
    """The preview shows the HTML part of the email (what most subscribers'
    clients render), with headline hyperlinks — and any HTML in the third-party
    content is escaped, never interpreted."""
    issue, items = _issue_with_items()
    items[0].title = 'Lead <b>bold</b> & "co"'  # would-be HTML in a title
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        session.add(it)
    await session.flush()

    resp = await admin.issue_preview(str(issue.id), _=None, session=session)
    body = resp.body.decode()
    # The styled HTML email, headlines hyperlinked.
    assert "Top story" in body and "Other news" in body
    assert '<a href="' in body
    # The title's HTML is escaped, not live markup.
    assert "<b>bold</b>" not in body
    assert "&lt;b&gt;bold&lt;/b&gt;" in body


async def test_issue_detail_includes_items_and_source(session):
    src = Source(key="af", name="Alignment Forum", type=SourceType.RSS, url="https://x/af")
    session.add(src)
    await session.flush()
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        it.source_id = src.id          # exercise the selectin eager-load path
        session.add(it)
    await session.flush()

    data = await admin.issue_detail(str(issue.id), _=None, session=session)
    assert data["item_count"] == issue.item_count
    assert len(data["items"]) == 2
    assert data["items"][0]["relevance_score"] is not None
    assert data["items"][0]["source"] == "Alignment Forum"


async def test_issue_detail_404(session):
    import uuid

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as ei:
        await admin.issue_detail(str(uuid.uuid4()), _=None, session=session)
    assert ei.value.status_code == 404


# --- retro export -------------------------------------------------------------


def test_admin_retro_requires_token(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    assert client.get("/admin/api/retro").status_code == 401


async def test_retro_export_carries_author_note_batches(session):
    """The approval reply (the maintainer's feedback on the notes) and each
    note's fate ride the retro export, grouped per batch."""
    from ai_news.models import AuthorNote, AuthorNoteStatus

    issue, items = _issue_with_items()
    issue.run_date = config.editorial_today()
    issue.status = IssueStatus.SENT
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        session.add(it)
    await session.flush()
    for pos, (it, status, reply) in enumerate(zip(
        items, [AuthorNoteStatus.SENT, AuthorNoteStatus.DECLINED],
        ["send 1 — and link the article next time", None],
    ), start=1):
        session.add(AuthorNote(
            issue_id=issue.id, item_id=it.id, position=pos,
            recipient_email=f"a{pos}@ex.org", author_name=f"A{pos}",
            address_source="arXiv PDF", subject="s", body="b",
            status=status, approval_token="tok", approval_reply=reply,
            delivery_note="bounced: no such mailbox" if pos == 1 else None,
        ))
    await session.flush()

    data = await admin.retro_export(days=28, access=admin.FULL, session=session)
    assert len(data["author_notes"]) == 1
    batch = data["author_notes"][0]
    assert batch["run_date"] == config.editorial_today().isoformat()
    assert batch["reply"] == "send 1 — and link the article next time"
    # Domain only — the export lands on a CI runner; the local part stays home.
    assert [(n["position"], n["recipient_domain"], n["status"]) for n in batch["notes"]] == [
        (1, "ex.org", "sent"), (2, "ex.org", "declined"),
    ]
    assert not any("recipient" in n for n in batch["notes"])
    assert batch["notes"][0]["delivery_note"] == "bounced: no such mailbox"
    assert batch["notes"][0]["title"] == items[0].title


async def test_retro_export_shapes_editions(session):
    """An in-window edition comes back with all four evidence blocks — the
    draft snapshot, the replies, the final items (ordered), and the memo it
    ran with — and the newest memo doubles as the standing memo."""
    issue, items = _issue_with_items()
    issue.run_date = config.editorial_today()
    issue.status = IssueStatus.SENT
    issue.editorial_memo = "Prefers policy stories over funding rounds."
    issue.revise_note = "Couldn't retrieve the post — X blocks fetching."
    issue.draft_snapshot = {
        "subject": "Digest: draft subject",
        "intro": "Draft intro.",
        "items": [{"title": "Item one", "position": 0}],
    }
    session.add(issue)
    await session.flush()
    for pos, it in enumerate(items):
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        it.position = pos
        session.add(it)
    session.add(ReviewComment(
        issue_id=issue.id,
        sender="reviewer@example.com",
        body="Drop the funding round; add the evals story.",
        processed=True,
    ))
    issue.checkins = [
        {"kind": "30d", "label": "30 Days On", "target_issue_id": "tid",
         "target_run_date": "2026-06-11", "text": "Since then…", "links": [],
         "items": [
             {"title": "Old story", "url": "https://o.example/1",
              "update": "It moved.", "links": []},
             {"title": "Quiet one", "url": "https://o.example/2",
              "update": "Nothing.", "links": [], "significant": False},
         ],
         "hindsight": [{"title": "Old story", "verdict": "faded", "note": "no follow-up"}]},
        # An entry without hindsight (pre-feature, or the writer skipped it)
        # is simply not exported.
        {"kind": "183d", "label": "Six Months On", "target_issue_id": "tid2",
         "target_run_date": "2026-01-10", "text": "Long ago…", "links": []},
    ]
    await session.flush()

    data = await admin.retro_export(days=28, access=admin.FULL, session=session)
    assert data["window_days"] == 28
    assert data["standing_memo"] == "Prefers policy stories over funding rounds."
    assert len(data["editions"]) == 1
    ed = data["editions"][0]
    assert ed["run_date"] == config.editorial_today().isoformat()
    assert ed["draft"]["subject"] == "Digest: draft subject"
    assert [r["body"] for r in ed["replies"]] == [
        "Drop the funding round; add the evals story."
    ]
    assert ed["replies"][0]["processed"] is True
    assert [i["title"] for i in ed["final_items"]] == ["Item one", "Item two"]
    assert ed["editorial_memo"] == data["standing_memo"]
    # The revise pass's note back to the reviewer — the "why a request didn't
    # work" evidence the retro mines for recurring blockers.
    assert ed["revise_note"] == "Couldn't retrieve the post — X blocks fetching."
    # Only the check-in entries that carry a hindsight audit are exported —
    # each with the stories the writer demoted to headline-only, so the retro
    # can see a systematic over-/under-demotion pattern.
    assert ed["hindsight_reviews"] == [{
        "kind": "30d",
        "target_run_date": "2026-06-11",
        "hindsight": [{"title": "Old story", "verdict": "faded", "note": "no follow-up"}],
        "quiet_stories": ["Quiet one"],
    }]


async def test_retro_export_window_excludes_old_editions(session):
    """The days window is a real filter, and an edition with no snapshot/replies
    (pre-feature history) still exports cleanly with empty evidence blocks."""
    today = config.editorial_today()
    session.add(Issue(run_date=today - timedelta(days=40),
                      status=IssueStatus.SENT, subject="Digest: old"))
    session.add(Issue(run_date=today, status=IssueStatus.SENT,
                      subject="Digest: new"))
    await session.flush()

    data = await admin.retro_export(days=7, access=admin.FULL, session=session)
    assert [e["subject"] for e in data["editions"]] == ["Digest: new"]
    ed = data["editions"][0]
    assert ed["draft"] is None
    assert ed["replies"] == [] and ed["final_items"] == []
    assert ed["hindsight_reviews"] == []  # no checkins → empty, not a crash
    assert data["standing_memo"] is None

    # The days param is clamped to [1, 120].
    assert (await admin.retro_export(days=999, access=admin.FULL, session=session))[
        "window_days"
    ] == 120
    assert (await admin.retro_export(days=0, access=admin.FULL, session=session))[
        "window_days"
    ] == 1
    assert data["tips"] == []  # no tips in the window → empty, not a crash


async def test_retro_export_includes_tips_with_link_outcomes(session):
    """Forwarded tips ride the export with each link's destination + what it
    became — the retro's source-coverage evidence, which `final_items` can't
    carry (an unshipped tip never reaches an edition at all)."""
    src = Source(key="newsletter", name="Some Newsletter", type=SourceType.RSS,
                 url="https://news.example.com/feed")
    session.add(src)
    await session.flush()
    shipped = Item(url="https://news.example.com/post", title="Tipped story",
                   relevance_score=90, categories={}, source_id=src.id,
                   maintainer_pick=True, status=ItemStatus.INCLUDED)
    unshipped = Item(url="https://x.com/someone/status/1", title="A take",
                     relevance_score=90, categories={}, maintainer_pick=True,
                     status=ItemStatus.SCORED, source_label="X")
    session.add_all([shipped, unshipped])
    await session.flush()
    issue = Issue(run_date=config.editorial_today(), status=IssueStatus.SENT,
                  subject="Digest: ran it")
    session.add(issue)
    await session.flush()
    shipped.issue_id = issue.id

    session.add(TipSubmission(
        sender="hunter@example.com",
        subject="Fwd: worth a look",
        body="This newsletter is consistently good.",
        received_at=datetime.now(timezone.utc),
        consumed_at=datetime.now(timezone.utc),
        result={"items": [
            {"item_id": str(shipped.id), "url": shipped.url},
            {"item_id": str(unshipped.id), "url": unshipped.url},
            # A link the tips step couldn't use keeps its reason, and a
            # malformed stored id must not sink the whole export.
            {"url": "mailto:nope", "skipped": "no usable URL"},
            {"item_id": "not-a-uuid", "url": "https://e.com/x"},
        ]},
    ))
    await session.flush()

    data = await admin.retro_export(days=28, access=admin.FULL, session=session)
    assert len(data["tips"]) == 1
    tip = data["tips"][0]
    assert tip["subject"] == "Fwd: worth a look"
    assert tip["body"] == "This newsletter is consistently good."
    assert tip["body_truncated"] is False
    assert tip["consumed_at"] is not None
    assert [ln["url"] for ln in tip["links"]] == [
        "https://news.example.com/post", "https://x.com/someone/status/1",
        "mailto:nope", "https://e.com/x",
    ]
    # The publication we attributed each link to — what the retro greps the
    # seed lists for — plus the edition it landed in AND that edition's status
    # (issue_id is set at assembly, so a bare bool would call a held draft
    # "published").
    assert tip["links"][0]["source"] == "Some Newsletter"
    assert tip["links"][0]["edition"] == {
        "run_date": config.editorial_today().isoformat(), "status": IssueStatus.SENT,
    }
    assert tip["links"][1]["source"] == "X"
    assert tip["links"][1]["edition"] is None       # still a source candidate
    assert tip["links"][2]["skipped"] == "no usable URL"
    assert tip["links"][3]["title"] is None         # unresolvable id, no crash


async def test_retro_export_tip_link_placed_in_unsent_edition(session):
    """A link placed in an edition that never shipped reports that edition's
    real status — the retro must not read a held draft as published."""
    item = Item(url="https://e.com/held", title="Held story", relevance_score=90,
                categories={}, maintainer_pick=True, status=ItemStatus.INCLUDED)
    issue = Issue(run_date=config.editorial_today(), status=IssueStatus.IN_REVIEW,
                  subject="Digest: not sent")
    session.add_all([item, issue])
    await session.flush()
    item.issue_id = issue.id
    session.add(TipSubmission(
        body="held", received_at=datetime.now(timezone.utc),
        consumed_at=datetime.now(timezone.utc),
        result={"items": [{"item_id": str(item.id), "url": item.url}]},
    ))
    await session.flush()

    data = await admin.retro_export(days=28, access=admin.FULL, session=session)
    assert data["tips"][0]["links"][0]["edition"]["status"] == IssueStatus.IN_REVIEW


async def test_retro_export_tip_link_already_in_an_issue_resolves_by_url(session):
    """The tips step records an already-placed link WITHOUT an item_id, so the
    export falls back to a url match — otherwise the already-covered case (the
    one where we most want the publication named) exports as an unknown."""
    src = Source(key="pub", name="Some Publication", type=SourceType.RSS,
                 url="https://pub.example.com/feed")
    session.add(src)
    await session.flush()
    item = Item(url="https://pub.example.com/story", title="Ran already",
                relevance_score=80, categories={}, source_id=src.id,
                status=ItemStatus.INCLUDED)
    session.add(item)
    await session.flush()
    session.add(TipSubmission(
        body="fyi", received_at=datetime.now(timezone.utc),
        consumed_at=datetime.now(timezone.utc),
        result={"items": [
            {"url": "https://pub.example.com/story", "skipped": "already in an issue"},
        ]},
    ))
    await session.flush()

    data = await admin.retro_export(days=28, access=admin.FULL, session=session)
    link = data["tips"][0]["links"][0]
    assert link["skipped"] == "already in an issue"
    assert link["source"] == "Some Publication"   # resolved by url, not id
    assert link["title"] == "Ran already"


async def test_retro_export_tips_window_and_body_clamp(session):
    """Tips obey the same days window as editions; a huge forwarded body is
    clamped at a whitespace boundary (flagged, so nothing reads as the whole
    mail) — and `body_links` still carries a link past the clamp, which is the
    normal case: the retro runs before the day's pipeline consumes the tip."""
    now = datetime.now(timezone.utc)
    session.add(TipSubmission(body="old tip", received_at=now - timedelta(days=40)))
    buried = "https://buried.example.com/the-actual-story"
    session.add(TipSubmission(
        subject="Fwd: newsletter",
        body="filler " * (admin._RETRO_TIP_BODY_MAX // 4) + buried,
        received_at=now,
    ))
    await session.flush()

    data = await admin.retro_export(days=7, access=admin.FULL, session=session)
    assert len(data["tips"]) == 1
    tip = data["tips"][0]
    assert len(tip["body"]) <= admin._RETRO_TIP_BODY_MAX
    assert not tip["body"].endswith("fille")   # cut at whitespace, not mid-token
    assert tip["body_truncated"] is True
    assert buried not in tip["body"]           # the clamp DID lose it...
    assert tip["body_links"] == [buried]       # ...and the raw scan didn't
    assert tip["links"] == []                  # result is None → nothing yet
    assert tip["consumed_at"] is None


async def test_retro_export_tip_body_links_are_bounded_and_deduped(session):
    """The raw scan is capped and order-preserving — a link-dense forward can't
    balloon the export, and the first links (where the payload sits) win."""
    urls = [f"https://e{n}.example.com/x" for n in range(admin._RETRO_TIP_LINKS_MAX + 5)]
    session.add(TipSubmission(
        body="\n".join(urls + [urls[0]]),   # a repeat must not take a slot
        received_at=datetime.now(timezone.utc),
    ))
    await session.flush()

    data = await admin.retro_export(days=7, access=admin.FULL, session=session)
    assert data["tips"][0]["body_links"] == urls[:admin._RETRO_TIP_LINKS_MAX]


# --- /admin/api/status: the scheduled run happening in another process ------
#
# RunManager is in-process, so before this the panel read "idle" for the whole
# of a systemd-timer run — including the 2026-09-04 morning where a run sat
# blocked on a stalled batch and the panel showed nothing at all.


@pytest.fixture
def _run_state_file(tmp_path, monkeypatch):
    from ai_news import run_state

    monkeypatch.setattr(config, "RUN_STATE_FILE", str(tmp_path / "run-state.json"))
    yield run_state
    admin._manager.state = "idle"
    admin._manager.mode = None
    admin._manager.started_at = None


def test_status_reports_a_scheduled_run_from_another_process(
    client, monkeypatch, _run_state_file
):
    """The whole point: a timer's run, in a different process, shows as running."""
    import json
    import os

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret")
    _run_state_file.begin("preview")
    _run_state_file.stage("ingest")
    # Re-stamp it as somebody else's live process — a scheduled run is never
    # this worker's pid. (The test process is alive, so it isn't stale.)
    path = pathlib_Path(config.RUN_STATE_FILE)
    raw = json.loads(path.read_text())
    raw["pid"] = _a_live_pid_that_is_not(os.getpid())
    raw["pid_start"] = _run_state_file._start_ticks(raw["pid"])  # that process's own (OPS-5)
    path.write_text(json.dumps(raw))

    body = client.get("/admin/api/status", headers=_hdr("secret")).json()

    assert body["state"] == "running"
    assert body["source"] == "scheduled"
    assert body["mode"] == "preview"
    assert body["stage"] == "ingest"
    assert body["started_at"]
    # The scheduled run's logs live in the journal; showing the panel's own
    # last-run logs beside it would misattribute one run's output to another.
    assert body["logs"] == []


def test_status_reports_a_dead_scheduled_run_as_an_error_not_running(
    client, monkeypatch, _run_state_file
):
    """A killed run (OOM) never writes its outcome — don't show it as live."""
    import json

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret")
    _run_state_file.begin("preview")
    path = pathlib_Path(config.RUN_STATE_FILE)
    raw = json.loads(path.read_text())
    raw["pid"] = 0  # never a real user process
    path.write_text(json.dumps(raw))

    body = client.get("/admin/api/status", headers=_hdr("secret")).json()

    assert body["state"] == "error"
    assert body["source"] == "scheduled"
    assert "out of memory" in body["error"]


def test_status_prefers_this_workers_own_run(client, monkeypatch, _run_state_file):
    """A panel run has captured logs; it must not be masked by the file."""
    import json
    import os

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret")
    _run_state_file.begin("preview")
    path = pathlib_Path(config.RUN_STATE_FILE)
    raw = json.loads(path.read_text())
    raw["pid"] = _a_live_pid_that_is_not(os.getpid())
    raw["pid_start"] = _run_state_file._start_ticks(raw["pid"])  # that process's own (OPS-5)
    path.write_text(json.dumps(raw))

    admin._manager.state = "running"
    admin._manager.mode = "run_send_test"

    body = client.get("/admin/api/status", headers=_hdr("secret")).json()

    assert body["source"] == "panel"
    assert body["mode"] == "run_send_test"


def test_status_is_idle_with_no_run_anywhere(client, monkeypatch, _run_state_file):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret")
    body = client.get("/admin/api/status", headers=_hdr("secret")).json()
    assert body["state"] == "idle"
    assert body["source"] == "panel"
    assert body["stage"] is None
# --- /admin/api/review-timing ------------------------------------------------


def _syd(run_date: date, hh: int, mm: int) -> datetime:
    """A UTC instant that lands at ``hh:mm`` Sydney time on ``run_date``.

    Built by converting *from* the editorial zone so the tests assert on the
    wall clock the panel shows, whatever the DST offset that day.
    """
    # Built with datetime(...) rather than datetime.combine(..., time(...)):
    # this module imports the stdlib ``time`` module at the top.
    local = datetime(run_date.year, run_date.month, run_date.day, hh, mm,
                     tzinfo=config.EDITORIAL_TZ)
    return local.astimezone(timezone.utc)


async def _timed_issue(session, run_date, *, preview=None, sent=None, replies=(),
                       recipients=0, held=False):
    issue = Issue(
        run_date=run_date,
        status=IssueStatus.SENT if sent else IssueStatus.IN_REVIEW,
        subject="Digest: test",
        review_sent_at=preview,
        sent_at=sent,
        recipient_count=recipients,
        revise_alert_sent_at=_syd(run_date, 9, 0) if held else None,
    )
    session.add(issue)
    await session.flush()
    for at in replies:
        session.add(ReviewComment(issue_id=issue.id, sender="a@b.com",
                                  body="looks good", created_at=at))
    await session.flush()
    return issue


async def test_review_timing_reports_local_clock_and_gaps(session):
    today = config.editorial_today()
    d1, d2 = today - timedelta(days=1), today - timedelta(days=2)
    # A replied morning: preview 07:30, reply 08:10 (+ a follow-up 08:20),
    # sent 08:35.
    await _timed_issue(
        session, d1,
        preview=_syd(d1, 7, 30), sent=_syd(d1, 8, 35),
        replies=[_syd(d1, 8, 10), _syd(d1, 8, 20)], recipients=110,
    )
    # A silent morning: no reply, the 10:00 floor sends it.
    await _timed_issue(
        session, d2, preview=_syd(d2, 7, 40), sent=_syd(d2, 10, 0), recipients=108
    )

    body = await admin.review_timing(days=30, _=None, session=session)
    assert body["window_days"] == 30
    assert body["timezone"] == config.EDITORIAL_TIMEZONE
    # Newest first.
    assert [e["run_date"] for e in body["editions"]] == [d1.isoformat(), d2.isoformat()]

    replied, silent = body["editions"]
    assert (replied["preview_local"], replied["reply_local"], replied["sent_local"]) == (
        "07:30", "08:10", "08:35")
    assert replied["preview_to_reply_minutes"] == 40
    # From the LAST reply the send could act on (08:20), not the first.
    assert replied["reply_to_send_minutes"] == 15
    assert replied["preview_to_send_minutes"] == 65
    assert replied["reply_count"] == 2
    assert replied["late_reply"] is False and replied["held"] is False
    assert replied["recipient_count"] == 110

    assert silent["reply_local"] is None
    assert silent["reply_count"] == 0
    assert silent["preview_to_reply_minutes"] is None
    assert silent["reply_to_send_minutes"] is None
    assert silent["preview_to_send_minutes"] == 140

    s = body["summary"]
    assert (s["editions"], s["sent"], s["replied"]) == (2, 2, 1)
    assert s["reply_rate"] == 0.5
    assert s["median_preview_local"] == "07:35"  # median of 07:30 / 07:40
    assert s["median_reply_local"] == "08:10"
    assert s["median_sent_local"] == "09:18"  # median of 08:35 / 10:00
    assert s["median_preview_to_reply_minutes"] == 40
    assert s["median_reply_to_send_minutes"] == 15
    assert s["median_preview_to_send_minutes"] == 102  # median of 65 / 140

    # Dense daily x-axis: a day with no edition stays in as a null.
    series = body["series"]
    assert len(series) == 30 and series[-1]["date"] == today.isoformat()
    assert series[-1]["preview_to_send_minutes"] is None
    assert series[-2]["preview_to_send_minutes"] == 65

    sch = body["schedule"]
    assert sch["review_window_minutes"] == config.REVIEW_WINDOW_MINUTES
    assert sch["reply_grace_minutes"] == config.REVIEW_REPLY_GRACE_MINUTES


async def test_review_timing_flags_late_reply_and_held(session):
    today = config.editorial_today()
    d = today - timedelta(days=1)
    # The reply landed AFTER the send — it never reached the edition, so it
    # must not be measured into reply → send.
    await _timed_issue(
        session, d, preview=_syd(d, 7, 20), sent=_syd(d, 10, 0),
        replies=[_syd(d, 10, 40)], recipients=100, held=True,
    )
    e = (await admin.review_timing(days=7, _=None, session=session))["editions"][0]
    assert e["late_reply"] is True
    assert e["held"] is True
    assert e["reply_local"] == "10:40"      # still reported — it did arrive
    assert e["reply_to_send_minutes"] is None  # ...but not credited to the send
    assert e["preview_to_send_minutes"] == 160
    # Deliberate: a late reply still counts as a reply. preview → reply is a
    # measure of reviewer responsiveness, which a reply that missed the send
    # still evidences — only the send-side gap is withheld.
    assert e["preview_to_reply_minutes"] == 200
    assert e["reply_count"] == 1


async def test_review_timing_marks_an_edition_that_expired_unsent(session):
    """A hold nobody released, ended when a newer edition went out: never
    sent, so it has no send time and counts in no send statistic, and the
    row says "expired" rather than reading as still in review."""
    today = config.editorial_today()
    d = today - timedelta(days=1)
    issue = await _timed_issue(session, d, preview=_syd(d, 7, 20), sent=None, held=True)
    issue.status = IssueStatus.EXPIRED
    await session.flush()
    out = await admin.review_timing(days=7, _=None, session=session)
    (e,) = out["editions"]
    assert e["expired"] is True and e["status"] == "expired"
    assert e["sent_local"] is None and e["preview_to_send_minutes"] is None
    assert out["summary"]["sent"] == 0


async def test_review_timing_ignores_retro_replies(session):
    """A reply to the post-send editor's note is post-send by construction —
    it must not read as a late review reply, nor inflate the reply count."""
    today = config.editorial_today()
    d = today - timedelta(days=1)
    issue = await _timed_issue(
        session, d, preview=_syd(d, 7, 20), sent=_syd(d, 8, 30),
        replies=[_syd(d, 7, 50)], recipients=100,
    )
    session.add(ReviewComment(
        issue_id=issue.id, sender="a@b.com", body="next time, more on policy",
        created_at=_syd(d, 11, 0), kind=str(ReviewCommentKind.RETRO),
    ))
    await session.flush()
    e = (await admin.review_timing(days=7, _=None, session=session))["editions"][0]
    assert e["late_reply"] is False
    assert e["reply_count"] == 1
    assert e["reply_local"] == "07:50"
    assert e["reply_to_send_minutes"] == 40


async def test_review_timing_skips_issues_that_never_reviewed_or_sent(session):
    today = config.editorial_today()
    # A crash husk / ops-panel test run: no review, no send — no morning to report.
    session.add(Issue(run_date=today, status=IssueStatus.ASSEMBLED, subject="x"))
    # ...and an edition outside the window.
    await _timed_issue(session, today - timedelta(days=40),
                       preview=_syd(today - timedelta(days=40), 7, 0),
                       sent=_syd(today - timedelta(days=40), 8, 0))
    await session.flush()

    body = await admin.review_timing(days=30, _=None, session=session)
    assert body["editions"] == []
    assert body["summary"]["editions"] == 0
    assert body["summary"]["reply_rate"] is None
    assert body["summary"]["median_preview_local"] is None


def test_review_timing_http_gated(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    r = client.get("/admin/api/review-timing", headers={"X-Admin-Token": "secret"})
    assert r.status_code == 200
    body = r.json()
    assert body["editions"] == [] and len(body["series"]) == body["window_days"] == 30
    assert client.get("/admin/api/review-timing").status_code == 401


async def test_review_timing_chart_day_belongs_to_the_sent_edition(session, monkeypatch):
    """Two issues could share a run_date before the 2026-06-14 floor of
    ux_issues_live_run_date (finalize held the duplicate rather than sending
    it). The chart has one bar per day, and it must be the edition that
    actually shipped. From the floor on the index makes the pair impossible,
    so the case is pinned on a pre-floor day."""
    from datetime import date

    today = date(2026, 6, 14)
    monkeypatch.setattr(config, "editorial_today", lambda now=None: today)
    d = today - timedelta(days=1)
    await _timed_issue(session, d, preview=_syd(d, 7, 30))          # held duplicate
    await _timed_issue(session, d, preview=_syd(d, 7, 0), sent=_syd(d, 9, 0))

    body = await admin.review_timing(days=7, _=None, session=session)
    assert len(body["editions"]) == 2
    day = next(s for s in body["series"] if s["date"] == d.isoformat())
    assert day["preview_to_send_minutes"] == 120  # the sent one, not the husk


async def test_review_timing_window_is_clamped(session):
    """Same clamp as /api/costs — a caller can't ask for a 0-day or a
    decade-long window."""
    assert (await admin.review_timing(days=0, _=None, session=session))["window_days"] == 1
    assert (await admin.review_timing(days=1000, _=None, session=session))["window_days"] == 365


def test_editorial_local_normalises_both_datetime_shapes():
    """SQLite hands back NAIVE datetimes and Postgres AWARE ones, so the suite
    only ever exercises one branch against a real DB — assert both here. A
    naive value is UTC (never local): reading it as local would shift every
    reported time by the UTC offset, which in Sydney is a whole edition
    morning."""
    aware = datetime(2026, 9, 3, 21, 30, tzinfo=timezone.utc)
    naive = aware.replace(tzinfo=None)
    assert admin._editorial_local(naive) == admin._editorial_local(aware)
    # 21:30 UTC is 07:30 the NEXT day in Sydney (+10).
    assert admin._hhmm(admin._editorial_local(naive)) == "07:30"
    assert admin._editorial_local(naive).date().isoformat() == "2026-09-04"
    assert admin._editorial_local(None) is None
    # ...and the instant survives the round trip back out to UTC.
    assert admin._utc_iso(admin._editorial_local(naive)) == aware.isoformat()


# --- send_all: what it may broadcast (ISSUE-6), its ack, its notes ---------


async def _capture_sends(monkeypatch):
    sent_ids: list[str] = []

    async def fake_send_issue(sess, iss, **kwargs):
        sent_ids.append(str(iss.id))
        return 1

    monkeypatch.setattr(admin, "send_issue", fake_send_issue)
    return sent_ids


async def test_send_all_broadcasts_the_days_review_not_a_newer_husk(engine, session, monkeypatch):
    """ISSUE-6: "the latest issue" was whatever row was newest — a test run's
    husk created after the day's review included. The day's IN_REVIEW row
    is the edition."""
    review_issue = await _persist_issue(session)
    review_issue.status = IssueStatus.IN_REVIEW
    review_issue.run_date = date(2026, 10, 1)
    await session.flush()
    session.add(Issue(run_date=date(2026, 10, 1), status=IssueStatus.ASSEMBLED,
                      subject="a later test run", item_count=3))
    await session.commit()

    sent_ids = await _capture_sends(monkeypatch)
    out = await admin._send_latest(recipient_override=None, mark_sent=True, subject_prefix="")
    assert sent_ids == [str(review_issue.id)] and out["issue_id"] == str(review_issue.id)


async def test_send_all_refuses_an_empty_issue(engine, session, monkeypatch):
    issue = await _persist_issue(session)
    issue.item_count = 0
    await session.commit()
    sent_ids = await _capture_sends(monkeypatch)
    with pytest.raises(RuntimeError, match="no items"):
        await admin._send_latest(recipient_override=None, mark_sent=True, subject_prefix="")
    assert sent_ids == []


async def test_send_all_waits_out_a_running_pipeline_before_an_assembled_rescue(engine, session, monkeypatch):
    """The crashed-preview rescue broadcasts an ASSEMBLED issue — but an
    ASSEMBLED issue may be a preview's own, mid check-ins. With a pipeline
    run in progress it is refused."""
    async def _busy(sess):
        return False

    monkeypatch.setattr(admin, "try_lock_pipeline", _busy)
    await _persist_issue(session)  # ASSEMBLED, 2 items
    await session.commit()
    sent_ids = await _capture_sends(monkeypatch)
    with pytest.raises(RuntimeError, match="pipeline run is in progress"):
        await admin._send_latest(recipient_override=None, mark_sent=True, subject_prefix="")
    assert sent_ids == []


async def test_send_all_that_ships_an_earlier_revise_sends_its_ack(engine, session, monkeypatch):
    """ISSUE-2 residual: send_all could win the send lock between a
    finalize's post-revise commit and its re-take, and ship the revise with
    no ack. Whoever moves an IN_REVIEW issue to SENT owes the applied
    replies their ack."""
    from ai_news.pipeline import review

    issue = await _persist_issue(session)
    issue.status = IssueStatus.IN_REVIEW
    issue.revise_note = "Dropped item two as asked."
    await session.flush()
    session.add(ReviewComment(issue_id=issue.id, body="drop item two", processed=True))
    await session.commit()

    acks: list = []

    async def fake_note(iss, note, *, comments=None, warnings=None, client=None):
        acks.append((note, comments))

    monkeypatch.setattr(review, "_send_revise_note", fake_note)
    await _capture_sends(monkeypatch)
    await admin._send_latest(recipient_override=None, mark_sent=True, subject_prefix="")
    assert acks == [("Dropped item two as asked.", ["drop item two"])]

    # A test send owes nothing.
    acks.clear()
    await admin._send_latest(recipient_override="me@x.com", mark_sent=False, subject_prefix="")
    assert acks == []


async def test_send_all_tells_the_reviewer_about_replies_it_shipped_unapplied(
    engine, session, monkeypatch,
):
    """A reply still pending when send_all broadcasts (the manual rescue of a
    held issue, or one recorded mid-broadcast) ships unapplied, and no later
    tick will apply it: the reviewer is told, as after a finalize."""
    from ai_news.pipeline import review

    issue = await _persist_issue(session)
    issue.status = IssueStatus.IN_REVIEW
    await session.flush()
    session.add(ReviewComment(issue_id=issue.id, body="swap the lead", processed=False))
    await session.commit()

    told: list = []

    async def fake_late(iss, *, client=None, **kw):
        told.append(iss.run_date)

    monkeypatch.setattr(review, "_notify_late_reply", fake_late)
    await _capture_sends(monkeypatch)
    await admin._send_latest(recipient_override=None, mark_sent=True, subject_prefix="")
    assert told == [issue.run_date]


async def test_send_all_keeps_its_own_notes_and_drops_strangers(engine, session, monkeypatch):
    """OPS-4: the web process's ledger is shared with webhooks, and send_all
    never drained it, so its notes rode the next panel run's edition or died.
    A note from before the send is dropped (logged); one from the send lands
    on the edition it broadcast."""
    from ai_news.anomalies import drain_anomalies, note_anomaly

    issue = await _persist_issue(session)
    issue.status = IssueStatus.IN_REVIEW
    await session.commit()
    drain_anomalies()
    note_anomaly("llm", "a webhook's failover from earlier")

    async def noisy_send(sess, iss, **kwargs):
        note_anomaly("send", "the card rows could not be retired")
        iss.status = IssueStatus.SENT
        return 1

    monkeypatch.setattr(admin, "send_issue", noisy_send)
    await admin._send_latest(recipient_override=None, mark_sent=True, subject_prefix="")
    await session.refresh(issue)
    assert [n["stage"] for n in issue.ops_notes] == ["send"]
    assert drain_anomalies() == []
