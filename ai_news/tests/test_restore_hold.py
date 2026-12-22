"""The restore hold (ai_news/restore_hold.py): while /etc/ainews-restore-hold
exists, nothing is mailed to readers, from any path; on a normal host it
costs one stat and changes nothing (docs/offline-backup.md, "Restore")."""
from __future__ import annotations

import ast
import time
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import select

from ai_news import restore_hold
from ai_news.models import Issue, IssueStatus, Subscriber, SubscriberStatus
from ai_news.restore_hold import RestoreHoldError

ROOT = Path(__file__).resolve().parent.parent
HELD_PATH = "/etc/ainews-restore-hold"

# Every mail send must call refuse_while_held in its own function, unless it
# goes only to the maintainer (our contact inbox included) or to the one
# person who just asked.
MAINTAINER = {"config.REVIEW_EMAIL", "config.ALERT_EMAIL", "config.MAINTAINER_EMAIL",
              "config.CONTACT_EMAIL"}
ASKER_ONLY = {
    # The address typed into the signup form a moment ago, nobody else.
    "server/routes.py::_send_welcome",
    "server/routes.py::_send_confirm",
    # Forwards its own ``to``; every caller is walked below and must pass a
    # maintainer address or hold.
    "ai_news/monitoring.py::send_checked",
}
# Calls named ``send`` that are not mail: httpx and ASGI, and the reconfirm
# script's own ``send`` (which holds before its first email).
NOT_MAIL = {
    "ai_news/webhooks.py::post_signed",
    "server/mcp_routes.py::_plain",
    "server/mcp_routes.py::__call__",
    "server/mcp_routes.py::send_with_cors",
    "scripts/reconfirm_subscribers.py::main",
}
HELD = {  # the sends that mail readers or third parties, each held
    "ai_news/digest.py::send_issue",
    "ai_news/raw_feed.py::send_raw_feed",
    "ai_news/reconfirm.py::send_reconfirmation",
    "ai_news/pipeline/author_notes.py::_apply_approval",
}


def unheld_sends(source: str, where: str) -> tuple[list[str], set[str]]:
    """(sends that skip the hold, functions holding a send) in one module."""
    bad, held = [], set()
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        holds = any(getattr(c.func, "id", getattr(c.func, "attr", None)) == "refuse_while_held"
                    for c in calls)
        key = f"{where}::{fn.name}"
        for c in calls:
            if getattr(c.func, "id", getattr(c.func, "attr", None)) not in ("send", "send_checked"):
                continue
            to = [ast.unparse(k.value) for k in c.keywords if k.arg == "to"]
            if any(k.arg is None for k in c.keywords) or not to:
                if key not in NOT_MAIL:
                    bad.append(f"{key}:{c.lineno} (no to=)")
            elif to[0] in MAINTAINER or key in ASKER_ONLY:
                continue
            elif to[0] == "RECIPIENT" and where.startswith("server/own_"):
                # A feature only the maintainer's own deployment has
                # (server/main.py) mails one inbox fixed in its code.
                continue
            elif holds:
                held.add(key)
            else:
                bad.append(f"{key}:{c.lineno} to={to[0]}")
    return bad, held


def _modules():
    for top in ("ai_news", "server", "scripts"):
        for p in sorted((ROOT / top).rglob("*.py")):
            if "tests" not in p.relative_to(ROOT).parts:
                yield p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")


def test_every_mail_send_holds_or_goes_only_to_the_maintainer_or_the_asker():
    bad, held, modules = [], set(), 0
    for where, source in _modules():
        modules += 1
        b, h = unheld_sends(source, where)
        bad += b
        held |= h
    assert modules > 100  # it read the tree
    assert held == HELD, "the held sends changed: update HELD and the restore_hold docstring"
    assert bad == [], "a send that mails readers must call refuse_while_held first"


def test_the_walker_catches_a_new_reader_send_that_skips_the_hold():
    planted = (
        "async def mail_everyone(session, client):\n"
        "    for sub in await active(session):\n"
        "        await client.send(to=sub.email, subject='s', text='t')\n"
        "async def mail_with_kwargs(client, kw):\n"
        "    await client.send(**kw)\n"
        "async def held_one(client, sub):\n"
        "    refuse_while_held('x')\n"
        "    await client.send(to=sub.email, subject='s', text='t')\n"
    )
    own = "async def f(client):\n    await client.send(to=RECIPIENT, subject='s', text='t')\n"
    assert unheld_sends(own, "server/own_x.py") == ([], set())
    assert unheld_sends(own, "server/x.py")[0] and unheld_sends(planted, "server/own_x.py")[0]
    bad, held = unheld_sends(planted, "ai_news/new.py")
    assert [b.split(":")[2] for b in bad] == ["mail_everyone", "mail_with_kwargs"]
    assert held == {"ai_news/new.py::held_one"}


def test_nothing_reaches_mailgun_but_through_the_shared_client():
    texts = [s for _, s in _modules()]
    assert len(texts) > 100
    # The API host, or an import of the client module past MailgunClient.
    assert not [s for s in texts if "mailgun.net" in s or "from integuide.email.client" in s]


@pytest.fixture
def held(tmp_path, monkeypatch):
    hold = tmp_path / "ainews-restore-hold"
    hold.touch()
    monkeypatch.setattr(restore_hold, "HOLD_FILE", hold)
    return hold


@pytest.fixture
def not_held(tmp_path, monkeypatch):
    monkeypatch.setattr(restore_hold, "HOLD_FILE", tmp_path / "ainews-restore-hold")


def test_the_hold_is_one_path_in_the_helper_the_units_the_script_and_the_doc():
    assert str(restore_hold.HOLD_FILE) == HELD_PATH
    units = ["ainews-preview", "ainews-finalize", "ainews-finalize-catchup", "ainews-daily"]
    for u in units:
        text = (ROOT / "deploy" / "systemd" / f"{u}.service").read_text()
        assert f"ConditionPathExists=!{HELD_PATH}" in text, u
    for p in (ROOT / "deploy" / "systemd").glob("ainews-*.service"):
        if "run_daily.py" in p.read_text():
            assert p.stem in units, p.name  # a second layer on every pipeline unit
    if not (ROOT / "deploy" / "env.production.template").exists():
        return  # the public copy: mono's restore runbook (docs/) is private
    doc = (ROOT.parent / "docs" / "offline-backup.md").read_text()
    assert f"touch {HELD_PATH}" in doc and f"rm {HELD_PATH}" in doc
    assert "restore_leavers.py" in doc


async def _edition(session):
    from tests.test_digest import _issue_with_items

    from ai_news.models import ItemStatus

    issue, items = _issue_with_items()
    issue.item_count = len(items)
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id, it.status = issue.id, ItemStatus.INCLUDED
        session.add(it)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()
    return issue


async def test_send_issue_sends_nothing_while_held_test_sends_included(session, held):
    from ai_news import digest
    from tests.test_digest import _FakeMailgun

    issue = await _edition(session)
    fake = _FakeMailgun()
    with pytest.raises(RestoreHoldError, match="NOT SENT"):
        await digest.send_issue(session, issue, client=fake)
    with pytest.raises(RestoreHoldError):
        await digest.send_issue(session, issue, client=fake, recipient_override="me@x.com",
                                mark_sent=False)
    assert fake.sent == [] and issue.status == IssueStatus.ASSEMBLED
    assert await digest.send_issue(session, issue, client=fake, dry_run=True) == 1
    assert fake.sent == []  # a dry run renders and sends nothing, held or not


async def test_send_issue_is_unchanged_on_a_normal_host(session, not_held):
    from ai_news import digest
    from tests.test_digest import _FakeMailgun

    issue = await _edition(session)
    fake = _FakeMailgun()
    assert await digest.send_issue(session, issue, client=fake) == 1
    assert [m["to"] for m in fake.sent] == ["a@x.com"] and issue.status == IssueStatus.SENT


def test_a_dangling_link_or_an_unreadable_path_counts_as_held(tmp_path, monkeypatch):
    """Review 5, finding 4: fail closed. Only "no such file" means no hold;
    Path.exists() returns False for some errors on Python 3.13+."""
    import os

    link = tmp_path / "hold-link"
    link.symlink_to(tmp_path / "nowhere")
    monkeypatch.setattr(restore_hold, "HOLD_FILE", link)
    assert not link.exists() and restore_hold.is_held()
    with pytest.raises(RestoreHoldError):
        restore_hold.refuse_while_held("x")
    if os.geteuid() != 0:  # root reads through mode 000
        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0)
        try:
            monkeypatch.setattr(restore_hold, "HOLD_FILE", locked / "ainews-restore-hold")
            assert restore_hold.is_held()
            with pytest.raises(RestoreHoldError):
                restore_hold.refuse_while_held("x")
        finally:
            locked.chmod(0o700)
    monkeypatch.setattr(restore_hold, "HOLD_FILE", tmp_path / "absent")
    assert not restore_hold.is_held()  # planted: a plain missing file is no hold


def test_the_check_costs_one_stat_on_a_normal_host(not_held):
    start = time.perf_counter()
    for _ in range(10_000):
        restore_hold.refuse_while_held("x")
    per_call = (time.perf_counter() - start) / 10_000
    print(f"refuse_while_held with no hold: {per_call * 1e6:.1f} µs a call")
    assert per_call < 1e-3  # once per send call, not per reader


async def test_the_raw_feed_and_reconfirmation_send_nothing_while_held(session, held):
    from ai_news.raw_feed import send_raw_feed
    from ai_news.reconfirm import send_reconfirmation
    from tests.test_raw_feed import _FakeMailgun, _sub

    sub = _sub("raw@x.com")
    session.add(sub)
    await session.flush()
    fake = _FakeMailgun()
    with pytest.raises(RestoreHoldError):
        await send_raw_feed(session, client=fake)
    with pytest.raises(RestoreHoldError):
        await send_reconfirmation(sub, client=fake)
    assert fake.sent == [] and sub.confirm_token is None and sub.confirm_sent_at is None


async def test_a_pipeline_run_stops_at_the_raw_feed_and_fails(session, monkeypatch, held):
    """A preview by hand would otherwise mail the raw list (run.py swallows
    any other raw-feed failure); held, the run raises, so the command exits
    non-zero."""
    from ai_news.pipeline.run import run_daily
    from tests.test_raw_feed import _run_daily_setup, _sub

    await _run_daily_setup(session, monkeypatch)
    session.add(_sub("raw@x.com"))
    await session.flush()
    with pytest.raises(RestoreHoldError):
        await run_daily(session, preview=True)


async def test_the_reconfirm_script_refuses_before_its_first_email(session, held, monkeypatch):
    from scripts import reconfirm_subscribers as script

    async def boom(*a, **k):
        raise AssertionError("send_reconfirmation reached")

    monkeypatch.setattr(script.reconfirm, "send_reconfirmation", boom)
    with pytest.raises(RestoreHoldError):
        await script.send(session, [object()])


async def test_the_panel_buttons_say_why_nothing_went(session, held):
    """send_test, send_all (and finalize, which sends through send_issue)
    fail with the hold's own message, which the panel shows as the run's
    error (RunManager: "<type>: <message>")."""
    from server import admin

    issue = await _edition(session)
    await session.commit()
    for override, mark in (("me@x.com", False), (None, True)):
        with pytest.raises(RestoreHoldError) as err:
            await admin._send_latest(recipient_override=override, mark_sent=mark,
                                     subject_prefix="")
        assert "restore hold" in str(err.value) and "NOT SENT" in str(err.value)
    row = (await session.scalars(select(Issue).where(Issue.run_date == date(2026, 5, 31)))).one()
    await session.refresh(row)
    assert row.status == IssueStatus.ASSEMBLED and issue.id == row.id
