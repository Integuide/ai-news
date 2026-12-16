"""The ops panel as a rescue tool: the Today card and what hangs off it.

Two layers, both hermetic:
- the real handlers on SQLite (``/admin/api/today`` and the issue detail), one
  test per state an edition can be in on a bad morning: none yet, in review
  with no reply, a reply queued, held, sent;
- the panel's own inline script, run under ``node`` against a stub DOM, so
  what the page does with those payloads (and that the script parses at all:
  a syntax error there is a blank page with no report) is pinned too. Those
  tests skip where ``node`` is not installed.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

import server.admin as admin
from ai_news import config
from ai_news import anomalies
from ai_news.llm.provider import ReviseResult, RevisedItem, StubProvider
from ai_news.models import (
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    ReviewComment,
    ReviewCommentKind,
    Subscriber,
    SubscriberStatus,
)
from ai_news.pipeline import review
from server import STATIC_DIR

DAY = date(2026, 11, 11)


def _syd(hh: int, mm: int, day: date = DAY) -> datetime:
    """A Sydney wall-clock time on ``day`` as a UTC instant."""
    return datetime(
        day.year, day.month, day.day, hh, mm, tzinfo=config.EDITORIAL_TZ
    ).astimezone(timezone.utc)


@pytest.fixture
def morning(monkeypatch):
    """Prod's review clock (60 min window, 08:30 replied / 09:30 silent
    floors, 2 min reply grace) and a settable "now" for the panel."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "08:30")
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "09:30")
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 2)

    def set_now(hh: int, mm: int, day: date = DAY) -> datetime:
        now = _syd(hh, mm, day)
        monkeypatch.setattr(admin, "_utcnow", lambda: now)
        return now

    set_now(7, 30)
    return set_now


async def _edition(session, *, status=IssueStatus.IN_REVIEW, day: date = DAY, **kw) -> Issue:
    issue = Issue(
        run_date=day, status=status, subject="Digest: the lead story", item_count=3,
        review_sent_at=_syd(6, 50, day) if status != IssueStatus.ASSEMBLED else None,
        review_token=None, **kw,
    )
    session.add(issue)
    await session.flush()
    return issue


async def _reply(session, issue, body, at: datetime, *, processed=False,
                 kind=ReviewCommentKind.REVIEW) -> ReviewComment:
    c = ReviewComment(issue_id=issue.id, sender="hunter@example.com", body=body,
                      processed=processed, kind=str(kind), created_at=at)
    session.add(c)
    await session.flush()
    return c


async def _today(session) -> dict:
    return await admin.today(_=None, session=session)


# --- /admin/api/today, state by state ---------------------------------------


async def test_today_with_no_edition_says_so(session, morning):
    """The honest empty state: no row for the day is "no edition yet", with
    the day and the clock it was read on; nothing is invented."""
    # Yesterday's sent edition is not today's.
    await _edition(session, status=IssueStatus.SENT, day=DAY - timedelta(days=1),
                   sent_at=_syd(9, 1, DAY - timedelta(days=1)), recipient_count=40)
    out = await _today(session)
    assert out["run_date"] == "2026-11-11"
    assert out["timezone"] == config.EDITORIAL_TIMEZONE
    assert out["now_local"] == "07:30"
    assert out["edition"] is None
    assert out["unreviewed"] is None
    assert out["other_in_review"] == []


async def test_today_names_an_assembled_issue_that_never_reached_review(session, morning):
    """A run mid-flight (or crashed before the preview email) has an issue
    but no edition: the card can say which of the two "nothing yet"s it is."""
    husk = await _edition(session, status=IssueStatus.ASSEMBLED)
    out = await _today(session)
    assert out["edition"] is None
    assert out["unreviewed"]["id"] == str(husk.id)
    assert out["unreviewed"]["status"] == "assembled"
    assert out["unreviewed"]["item_count"] == 3


async def test_today_in_review_with_no_reply_shows_the_silent_deadline(session, morning):
    issue = await _edition(session)
    out = await _today(session)
    e = out["edition"]
    assert e["id"] == str(issue.id) and e["status"] == "in_review"
    assert e["subject"] == "Digest: the lead story"
    assert e["preview_local"] == "06:50"
    # No reply: the later, no-reply floor (not 07:50, not 08:30).
    assert e["deadline_local"] == "09:30" and e["has_reply"] is False
    assert e["deadline_passed"] is False
    assert e["replies"] == [] and e["replies_queued"] == 0
    assert e["held"] is False and e["held_why"] is None
    assert e["sent_local"] is None and e["recipient_count"] is None

    morning(9, 31)
    assert (await _today(session))["edition"]["deadline_passed"] is True


async def test_today_shows_a_queued_reply_and_the_deadline_it_pulled_forward(session, morning):
    issue = await _edition(session)
    await _reply(session, issue, "Swap the lead for the Anthropic post.", _syd(7, 40))
    morning(7, 41)
    e = (await _today(session))["edition"]
    assert e["has_reply"] is True
    # The reply waives the floors: last reply + the 2-minute grace.
    assert e["deadline_local"] == "07:42" and e["deadline_passed"] is False
    assert e["replies_queued"] == 1 and e["replies_applied"] == 0
    r = e["replies"][0]
    assert r["state"] == "queued" and r["at_local"] == "07:40"
    assert r["body"] == "Swap the lead for the Anthropic post."
    assert r["sender"] == "hunter@example.com"


async def test_the_panels_deadline_is_the_instant_finalize_starts_sending(session, morning):
    """The card must not promise a time the timers don't keep: its deadline is
    the one ``finalize_issue`` enforces, for the same reply state."""
    issue = await _edition(session)
    await _reply(session, issue, "first", _syd(7, 10))
    last = await _reply(session, issue, "a follow-up", _syd(7, 44))
    e = (await _today(session))["edition"]
    deadline = datetime.fromisoformat(e["deadline_at"])
    reply_state = dict(has_reply=True, last_reply_at=review._as_aware(last.created_at))
    assert not review.review_window_elapsed(
        issue, now=deadline - timedelta(seconds=1), **reply_state)
    assert review.review_window_elapsed(issue, now=deadline, **reply_state)
    assert e["deadline_local"] == "07:46"  # the LATEST reply + grace


async def test_today_held_says_since_when_and_why(session, morning):
    issue = await _edition(
        session, revise_alert_sent_at=_syd(8, 14),
        ops_notes=[{"stage": "editorial-model", "count": 2,
                    "message": "primary refused; failed over",
                    "at": "2026-11-10 21:12 UTC"}],
    )
    await _reply(session, issue, "Add https://example.com/essay as a story", _syd(8, 2))
    morning(8, 40)
    e = (await _today(session))["edition"]
    assert e["status"] == "in_review" and e["held"] is True
    assert e["held_since_local"] == "08:14"
    assert "could not apply the queued reply" in e["held_why"]
    # The reply is still queued, not lost and not applied.
    assert e["replies_queued"] == 1 and e["replies"][0]["state"] == "queued"
    # The run's ledger, on the Sydney clock (21:12 UTC = 08:12 AEDT).
    assert e["ops_notes"] == [{
        "stage": "editorial-model", "message": "primary refused; failed over",
        "count": 2, "at_local": "08:12",
    }]


async def test_today_sent_shows_when_and_to_how_many(session, morning):
    issue = await _edition(
        session, status=IssueStatus.SENT, sent_at=_syd(8, 5), recipient_count=412,
        revise_note="Swapped the lead as asked; the essay had already run on 9 Nov.",
        # A latch left over from a hold that a later reply cleared by sending.
        revise_alert_sent_at=_syd(7, 50),
    )
    await _reply(session, issue, "Swap the lead.", _syd(7, 58), processed=True)
    await _reply(session, issue, "Also cut item 3", _syd(8, 20))  # after the send
    await _reply(session, issue, "Good edition", _syd(9, 0), processed=True,
                 kind=ReviewCommentKind.RETRO)
    morning(9, 30)
    e = (await _today(session))["edition"]
    assert e["status"] == "sent"
    assert e["sent_local"] == "08:05" and e["recipient_count"] == 412
    assert e["revise_note"].startswith("Swapped the lead")
    # Nothing is waiting to send, and a SENT edition is never "held".
    assert e["deadline_local"] is None and e["deadline_passed"] is False
    assert e["held"] is False and e["held_since_local"] is None
    # One applied, one that missed the send; the retro reply is not an edit.
    assert [(r["state"], r["body"]) for r in e["replies"]] == [
        ("applied", "Swap the lead."), ("not_applied", "Also cut item 3"),
    ]
    assert (e["replies_queued"], e["replies_applied"], e["replies_not_applied"]) == (0, 1, 1)


async def test_today_lists_another_days_edition_still_in_review(session, morning):
    """Yesterday's held edition is the timers' business too (finalize acts on
    every IN_REVIEW row), so the card shows it, dated."""
    yesterday = DAY - timedelta(days=1)
    stuck = await _edition(session, day=yesterday,
                           revise_alert_sent_at=_syd(8, 30, yesterday))
    await _reply(session, stuck, "cut the second story", _syd(8, 20, yesterday))
    today_issue = await _edition(session)
    out = await _today(session)
    assert out["edition"]["id"] == str(today_issue.id)
    [other] = out["other_in_review"]
    assert other["id"] == str(stuck.id) and other["held"] is True
    assert other["run_date"] == "2026-11-10"
    assert other["held_since_local"] == "08:30"  # its own day: bare clock
    assert other["replies_queued"] == 1
    assert out["expired"] == []


async def test_today_lists_an_edition_that_expired_unsent(session, morning):
    """A hold nobody released ends when a newer edition goes out
    (``review.expire_superseded_hold``). It is no longer in review, so it
    would vanish from the card: it is listed instead, for a week, with the
    note that says what happened and the reply that was never applied."""
    yesterday = DAY - timedelta(days=1)
    gone = await _edition(
        session, day=yesterday, status=IssueStatus.EXPIRED,
        revise_alert_sent_at=_syd(8, 30, yesterday),
        ops_notes=[{"stage": "review", "count": 1, "at": "2026-11-10 22:01 UTC",
                    "message": "held and not released; expired unsent once the "
                               "2026-11-11 edition had gone out"}])
    await _reply(session, gone, "cut the second story", _syd(8, 20, yesterday))
    long_gone = await _edition(session, day=DAY - timedelta(days=8), status=IssueStatus.EXPIRED)
    today_issue = await _edition(session, status=IssueStatus.SENT, sent_at=_syd(7, 10),
                                 recipient_count=3)
    out = await _today(session)
    assert out["edition"]["id"] == str(today_issue.id) and out["other_in_review"] == []
    [x] = out["expired"]
    assert x["id"] == str(gone.id) and x["id"] != str(long_gone.id)
    assert x["status"] == "expired" and x["run_date"] == "2026-11-10"
    # Not held any more, nothing scheduled, and its reply reads as unapplied.
    assert x["held"] is False and x["deadline_at"] is None
    assert x["replies_queued"] == 0 and x["replies_not_applied"] == 1
    assert "expired unsent" in x["ops_notes"][0]["message"]
    # send-to-all never targets it: the newest day is today's, already sent.
    assert "already SENT" in out["send_all"]["refused"]


async def test_a_time_on_another_day_carries_its_date(session, morning):
    """A reply that lands the day after its edition must not read as this
    morning's."""
    issue = await _edition(session, status=IssueStatus.SENT, sent_at=_syd(9, 0),
                           recipient_count=5)
    await _reply(session, issue, "late thought", _syd(7, 15, DAY + timedelta(days=1)))
    e = (await _today(session))["edition"]
    assert e["replies"][0]["at_local"] == "2026-11-12 07:15"


def test_today_endpoint_is_token_gated(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    assert client.get("/admin/api/today").status_code == 401
    r = client.get("/admin/api/today", headers={"X-Admin-Token": "secret"})
    assert r.status_code == 200
    body = r.json()
    assert body["edition"] is None and body["run_date"] == config.editorial_today().isoformat()


# --- the panel's own script, under node --------------------------------------

_STUB_DOM = r"""
const __els = {}, __calls = [], __confirms = [], __routes = {};
let __confirmAnswer = true;
const __el = (id) => (__els[id] ||= {
  id, value: "", textContent: "", innerHTML: "", className: "", disabled: false,
  style: {}, dataset: {}, onclick: null, scrollTop: 0, clientHeight: 0, scrollHeight: 0,
  classList: {_s: new Set(), add(c){ this._s.add(c); }, remove(c){ this._s.delete(c); },
              toggle(c, on){ on ? this._s.add(c) : this._s.delete(c); },
              contains(c){ return this._s.has(c); }},
  addEventListener(){}, select(){}, scrollIntoView(){}, querySelectorAll(){ return []; },
});
globalThis.document = {getElementById: __el, querySelectorAll: () => [], createElement: () => __el("__new")};
Object.defineProperty(globalThis, "localStorage", {configurable: true, writable: true,
  value: {getItem: () => "", setItem(){}, removeItem(){}}});
globalThis.window = globalThis;
globalThis.confirm = (text) => { __confirms.push(text); return __confirmAnswer; };
globalThis.setInterval = () => 1;   // the poller never ticks: only forced polls run
globalThis.clearInterval = () => {};
globalThis.fetch = async (path, opts) => {
  __calls.push([(opts && opts.method) || "GET", path, opts && opts.body ? JSON.parse(opts.body) : null]);
  const known = path in __routes;   // anything else is a 404 the loaders skip
  return {status: known ? 200 : 404, ok: known, headers: {get: () => "application/json"},
          json: async () => (known ? __routes[path] : {}), text: async () => ""};
};
"""


def _panel_script() -> str:
    html = Path(STATIC_DIR, "admin.html").read_text()
    scripts = re.findall(r"<script>\n(.*?)</script>", html, re.S)
    assert len(scripts) == 1, "admin.html is expected to carry one inline script"
    return scripts[0]


def _run_panel_js(tmp_path, snippet: str) -> dict:
    """Run the panel's inline script against a stub DOM, then ``snippet`` (the
    body of an async function that returns a JSON-able value)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    src = tmp_path / "panel.js"
    src.write_text(
        _STUB_DOM + _panel_script()
        + "\n(async () => {" + snippet + "})().then(v => console.log(JSON.stringify(v)))"
        + ".catch(e => { console.error(e); process.exit(1); });\n"
    )
    done = subprocess.run([node, str(src)], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_panel_script_parses(tmp_path):
    """A syntax error in the inline script is a blank panel and no report."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    src = tmp_path / "panel.js"
    src.write_text(_panel_script())
    done = subprocess.run([node, "--check", str(src)], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr


def _edition_payload(**over) -> dict:
    base = {
        "id": "i-1", "run_date": "2026-11-11", "status": "in_review",
        "subject": "Digest: the lead story", "item_count": 3,
        "preview_local": "06:50", "deadline_local": "09:00", "deadline_passed": False,
        "has_reply": False, "held": False, "held_since_local": None, "held_why": None,
        "replies": [], "replies_queued": 0, "replies_applied": 0, "replies_not_applied": 0,
        "revise_note": None, "ops_notes": [], "sent_local": None, "recipient_count": None,
    }
    return {**base, **over}


def _today_payload(edition, **over) -> dict:
    return {"run_date": "2026-11-11", "timezone": "Australia/Sydney", "now_local": "07:30",
            "edition": edition, "unreviewed": None, "other_in_review": [], **over}


def test_today_card_renders_each_state(tmp_path):
    states = {
        "empty": _today_payload(None),
        "husk": _today_payload(None, unreviewed={
            "id": "h", "status": "assembled", "subject": None, "item_count": 4,
            "created_local": "06:48"}),
        "waiting": _today_payload(_edition_payload()),
        "due": _today_payload(_edition_payload(deadline_passed=True)),
        "held": _today_payload(_edition_payload(
            held=True, held_since_local="08:14", held_why="The editor pass could not apply it.",
            has_reply=True, replies_queued=1,
            replies=[{"at_local": "08:02", "state": "queued", "sender": "h@x.com",
                      "body": "Add the essay"}],
            ops_notes=[{"stage": "editorial-model", "message": "failed over", "count": 2,
                        "at_local": "08:12"}])),
        "expired": _today_payload(
            _edition_payload(status="sent", sent_local="08:05", recipient_count=412,
                             deadline_local=None),
            expired=[_edition_payload(
                run_date="2026-11-10", status="expired", deadline_local=None,
                subject="Digest: yesterday's lead", replies_not_applied=1,
                ops_notes=[{"stage": "review", "count": 1, "at_local": "09:01",
                            "message": "held and not released; expired unsent"}])]),
        "sent": _today_payload(_edition_payload(
            status="sent", sent_local="08:05", recipient_count=412, deadline_local=None,
            revise_note="Swapped the lead.", replies_applied=1,
            replies=[{"at_local": "07:58", "state": "applied", "sender": None,
                      "body": "Swap the lead."}])),
    }
    out = _run_panel_js(tmp_path, f"""
      const states = {json.dumps(states)};
      const html = {{}};
      for(const k in states) html[k] = todayHtml(states[k]);
      renderToday(states.sent);
      return {{html, date: $("today-date").textContent, body: $("today-body").innerHTML}};
    """)
    html = out["html"]
    assert "No edition for <b>2026-11-11</b> yet" in html["empty"]
    assert "Nothing is assembled for today" in html["empty"]
    assert "has not reached review" in html["husk"] and "06:48" in html["husk"]
    assert "sends after <b>09:00</b> (no reply yet)" in html["waiting"]
    assert "preview out 06:50" in html["waiting"]
    assert "due since <b>09:00</b>" in html["due"]
    assert "held</span> since <b>08:14</b>" in html["held"] and "NOT sent" in html["held"]
    assert "The editor pass could not apply it." in html["held"]
    assert "Add the essay" in html["held"] and "queued, not applied yet" in html["held"]
    assert "<b>editorial-model</b>: failed over (x2)" in html["held"]
    assert "at <b>08:05</b> to <b>412</b> recipients" in html["sent"]
    assert "Expired unsent: 2026-11-10" in html["expired"]
    assert "Digest: yesterday's lead" in html["expired"].replace("&#39;", "'")
    assert 'class="tag expired">expired</span>' in html["expired"]
    assert "NOT sent, and it will not be" in html["expired"]
    assert "<b>review</b>: held and not released; expired unsent" in html["expired"]
    assert "1 reply NOT applied" in html["expired"]
    assert "Expired unsent" not in html["sent"]
    assert "Swapped the lead." in html["sent"] and "Swap the lead." in html["sent"]
    # Every surface says whose clock the times are on.
    assert all("Australia/Sydney wall clock" in h for h in html.values())
    assert out["date"] == "2026-11-11" and out["body"] == html["sent"]


def test_today_card_escapes_every_server_string(tmp_path):
    """Reply text, subjects and notes are free text: none of it may reach the
    DOM as markup."""
    evil = '<img src=x onerror="alert(1)">'
    payload = _today_payload(
        _edition_payload(
            subject=evil, held=True, held_since_local=evil, held_why=evil,
            revise_note=evil, replies_queued=1,
            replies=[{"at_local": evil, "state": evil, "sender": evil, "body": evil}],
            ops_notes=[{"stage": evil, "message": evil, "count": 2, "at_local": evil}]),
        timezone=evil, now_local=evil, run_date=evil,
        other_in_review=[_edition_payload(subject=evil, run_date=evil, status=evil)],
        expired=[_edition_payload(subject=evil, run_date=evil, status="expired",
                                  ops_notes=[{"stage": evil, "message": evil, "count": 1}])],
    )
    out = _run_panel_js(tmp_path, f"""
      const d = {json.dumps(payload)};
      const empty = Object.assign({{}}, d, {{edition: null, unreviewed:
        {{status: {json.dumps(evil)}, created_local: {json.dumps(evil)}, item_count: 1}}}});
      return {{full: todayHtml(d), empty: todayHtml(empty)}};
    """)
    for html in out.values():
        assert "<img" not in html and 'onerror="' not in html
        assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html


# --- the issue detail pane ----------------------------------------------------


async def test_issue_detail_carries_the_review_story(session, morning):
    """The preview email and the ack were the only places these lived; the
    detail pane now shows them for any issue, past ones included."""
    issue = await _edition(
        session, status=IssueStatus.SENT, sent_at=_syd(8, 5), recipient_count=412,
        revise_note="Couldn't source the second link.",
        ops_notes=[{"stage": "x-api", "message": "402 from the X API", "count": 1,
                    "at": "2026-11-10 20:01 UTC"}],
    )
    await _reply(session, issue, "Add these two links", _syd(7, 58), processed=True)
    data = await admin.issue_detail(str(issue.id), _=None, session=session)
    rv = data["review"]
    assert rv["revise_note"] == "Couldn't source the second link."
    assert rv["ops_notes"] == [{"stage": "x-api", "message": "402 from the X API",
                                "count": 1, "at_local": "07:01"}]
    assert [(r["state"], r["body"], r["at_local"]) for r in rv["replies"]] == [
        ("applied", "Add these two links", "07:58")]
    assert rv["sent_local"] == "08:05" and rv["recipient_count"] == 412


def test_issue_detail_pane_shows_notes_and_replies(tmp_path):
    evil = "<script>alert(1)</script>"
    detail = {
        "id": "i-1", "run_date": "2026-11-11", "status": "sent", "subject": "Digest: lead",
        "intro": None, "item_count": 1,
        "items": [{"position": 0, "title": "A story", "url": "javascript:alert(1)",
                   "blurb": "Why it matters.", "source": "Example", "relevance_score": 90,
                   "relevance_reason": None}],
        "review": _edition_payload(
            status="sent", sent_local="08:05", recipient_count=412, deadline_local=None,
            revise_note="Couldn't source the second link. " + evil, replies_applied=1,
            replies=[{"at_local": "07:58", "state": "applied", "sender": "h@x.com",
                      "body": "Add these two links " + evil}],
            ops_notes=[{"stage": "x-api", "message": "402 from the X API " + evil,
                        "count": 1, "at_local": "07:01"}]),
    }
    out = _run_panel_js(tmp_path, f"""
      const d = {json.dumps(detail)};
      const bare = Object.assign({{}}, d); delete bare.review;   // an older server
      return {{html: issueDetailHtml(d), bare: issueDetailHtml(bare)}};
    """)
    html = out["html"]
    assert "Couldn&#39;t source the second link." in html   # esc() covers the apostrophe
    assert "Add these two links" in html and "· applied ·" in html
    assert "[07:01] <b>x-api</b>: 402 from the X API" in html
    assert "at <b>08:05</b> to <b>412</b> recipients" in html
    assert "<script>" not in html and 'href="#"' in html  # escaped; no javascript: href
    assert "A story" in html and "A story" in out["bare"]
    assert "Operational notes" not in out["bare"]


# --- send to all, over queued replies ----------------------------------------


async def test_today_says_what_send_all_would_ship_over(session, morning):
    """A broadcast over queued replies ships without them, and the reviewer
    was only told afterwards by email. The payload counts them first."""
    issue = await _edition(session, revise_alert_sent_at=_syd(8, 14))
    await _reply(session, issue, "an applied one", _syd(7, 0), processed=True)
    await _reply(session, issue, "swap the lead", _syd(8, 2))
    await _reply(session, issue, "and cut item 3", _syd(8, 3))
    await _reply(session, issue, "retro feedback", _syd(8, 4), processed=True,
                 kind=ReviewCommentKind.RETRO)
    s = (await _today(session))["send_all"]
    assert s == {"issue_id": str(issue.id), "run_date": "2026-11-11",
                 "status": "in_review", "subject": issue.subject, "queued_replies": 2}


async def test_today_send_all_names_the_edition_it_would_really_send(session, morning):
    """send_all ships the newest day's edition, which is not always today's:
    before today's run, that is yesterday's held one."""
    yesterday = DAY - timedelta(days=1)
    stuck = await _edition(session, day=yesterday)
    await _reply(session, stuck, "cut the second story", _syd(8, 20, yesterday))
    out = await _today(session)
    assert out["edition"] is None
    assert out["send_all"]["issue_id"] == str(stuck.id)
    assert out["send_all"]["run_date"] == "2026-11-10"
    assert out["send_all"]["queued_replies"] == 1


async def test_today_send_all_gives_the_reason_a_send_would_be_refused(session, morning):
    assert "No issue assembled yet" in (await _today(session))["send_all"]["refused"]
    await _edition(session, status=IssueStatus.SENT, sent_at=_syd(7, 0), recipient_count=9)
    assert "already SENT" in (await _today(session))["send_all"]["refused"]


def _send_all_js(tmp_path, send_all, *, answer=True) -> dict:
    today = _today_payload(_edition_payload(), send_all=send_all) if send_all is not None else None
    return _run_panel_js(tmp_path, f"""
      lastOverview = {{counts: {{active_subscribers: 412}}, env: {{maintainer_email: "h@x.com"}}}};
      const today = {json.dumps(today)};
      if(today) __routes["/admin/api/today"] = today;
      else globalThis.fetch = async () => ({{status: 500, ok: false, headers: {{get: () => ""}},
                                            text: async () => ""}});
      __routes["/admin/api/run"] = {{run_id: 7, run: {{state: "running", mode: "send_all"}}}};
      __confirmAnswer = {json.dumps(answer)};
      await startRun("send_all");
      return {{confirms: __confirms, posts: __calls.filter(c => c[0] === "POST"),
               msg: $("run-msg").textContent}};
    """)


def test_send_all_confirm_says_queued_replies_will_not_be_applied(tmp_path):
    target = {"issue_id": "i-1", "run_date": "2026-11-11", "status": "in_review",
              "subject": "s"}
    out = _send_all_js(tmp_path, {**target, "queued_replies": 2}, answer=False)
    [text] = out["confirms"]
    assert "2 queued replies will NOT be applied" in text
    assert "the 2026-11-11 edition" in text and "ALL 412 active subscriber" in text
    assert out["posts"] == []  # declined: nothing was started

    one = _send_all_js(tmp_path, {**target, "queued_replies": 1})
    assert "1 queued reply will NOT be applied" in one["confirms"][0]
    assert one["posts"] == [["POST", "/admin/api/run", {"mode": "send_all"}]]

    none = _send_all_js(tmp_path, {**target, "queued_replies": 0})
    assert "NOT be applied" not in none["confirms"][0]
    assert len(none["posts"]) == 1


def test_send_all_confirm_is_cautious_when_the_check_failed(tmp_path):
    out = _send_all_js(tmp_path, None, answer=False)
    assert "Could not check for queued replies" in out["confirms"][0]
    assert "NOT be applied" in out["confirms"][0]


def test_send_all_shows_a_refusal_instead_of_a_confirm(tmp_path):
    out = _send_all_js(tmp_path, {"refused": "Latest issue (2026-11-11) is already SENT"})
    assert out["confirms"] == [] and out["posts"] == []
    assert "already SENT" in out["msg"]


# --- the first status poll ------------------------------------------------------


def test_connecting_polls_run_status_at_once(tmp_path):
    """The overview's ``run`` is the panel's own manager, which reads idle
    right through a scheduled run, and the idle poller waits ~10 s before its
    first status read: so a morning run in progress opened as "idle". The
    stub's interval never fires, so any status read here is the forced one."""
    out = _run_panel_js(tmp_path, """
      TOKEN = "secret";
      __routes["/admin/api/overview"] = {env: {}, counts: {}, manifold: null,
                                         run: {state: "idle", logs: []}};
      __routes["/admin/api/status"] = {state: "running", source: "scheduled", mode: "preview",
                                       stage: "scoring", started_at: null, logs: []};
      const ok = await connect();
      await new Promise(r => setTimeout(r, 20));
      return {ok, paths: __calls.map(c => c[1]), state: $("r-state").textContent,
              stage: $("r-stage").textContent, mode: $("r-mode").textContent};
    """)
    assert out["ok"] is True
    assert "/admin/api/status" in out["paths"]
    assert out["state"] == "running" and out["stage"] == "stage: scoring"
    assert out["mode"] == "mode: preview (scheduled)"


# --- "Retry my reply and send": the finalize run mode ------------------------


class _FakeMailgun:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        self.sent.append({"to": to, "subject": subject, "text": text})
        return {"id": "fake"}


class _FailingReviseProvider(StubProvider):
    """ClaudeProvider.revise's failure shape: the issue unchanged, ``failed``."""

    async def revise(self, data, *, toolkit=None):
        return ReviseResult(
            subject=data.subject,
            items=[RevisedItem(item_id=str(it["item_id"]), blurb=it.get("blurb") or "")
                   for it in data.current_items],
            note="Couldn't apply your reply automatically (simulated).", failed=True,
        )


async def _reviewable(session, *, previewed_minutes_ago: int, reply: str | None,
                      held: bool = False, days_ago: int = 0,
                      replied_minutes_ago: int = 10) -> Issue:
    """A committed IN_REVIEW edition on the real clock (finalize reads it),
    with two placed items, one subscriber and optionally a queued reply.
    ``days_ago`` makes it an earlier day's edition still in review."""
    now = datetime.now(timezone.utc)
    issue = Issue(
        run_date=config.editorial_today() - timedelta(days=days_ago),
        status=IssueStatus.IN_REVIEW,
        subject="Digest: the lead story", intro="Intro.", item_count=2,
        review_sent_at=now - timedelta(minutes=previewed_minutes_ago),
        review_token=f"tok{days_ago or ''}", revise_alert_sent_at=now if held else None,
    )
    session.add(issue)
    await session.flush()
    for i in range(2):
        session.add(Item(url=f"https://e.com/{days_ago}/{i}", title=f"Item {i}",
                         blurb=f"Blurb {i}",
                         relevance_score=90 - i, status=ItemStatus.INCLUDED,
                         issue_id=issue.id, position=i, categories={}))
    if not days_ago:
        session.add(Subscriber(email="sub@x.com", email_normalized="sub@x.com",
                               status=SubscriberStatus.ACTIVE))
    if reply:
        session.add(ReviewComment(issue_id=issue.id, body=reply,
                                  created_at=now - timedelta(minutes=replied_minutes_ago)))
    await session.commit()
    return issue


def _through_the_real_finalize(monkeypatch, *, provider=None):
    """Route the panel's finalize through ``review.finalize_due_reviews``
    itself, adding only a fake mail client (and optionally a provider), and
    record the arguments the panel passed."""
    fake, seen = _FakeMailgun(), []

    async def finalize(**kwargs):
        seen.append(kwargs)
        return await review.finalize_due_reviews(client=fake, provider=provider, **kwargs)

    monkeypatch.setattr(admin, "finalize_due_reviews", finalize)
    monkeypatch.setattr(config, "REVIEW_EMAIL", "hunter@example.com")
    return fake, seen


async def _reload(session, issue) -> Issue:
    """The row as the finalize's own session committed it."""
    return await session.get(Issue, issue.id, populate_existing=True)


async def test_panel_finalize_applies_the_queued_reply_and_sends(engine, session, monkeypatch):
    issue = await _reviewable(session, previewed_minutes_ago=120, reply="cut item 2")
    fake, seen = _through_the_real_finalize(monkeypatch)

    out = await admin._build_action("finalize")()

    # The timers' own call: no force, not a catch-up tick, not a dry run;
    # only never the send hold (the maintainer asking for the send now).
    assert seen == [{"may_hold": False}]
    assert out["sent_to"] == 1 and out["run_date"] == issue.run_date.isoformat()
    issue = await _reload(session, issue)
    assert issue.status == IssueStatus.SENT and issue.recipient_count == 1
    [comment] = (await session.execute(
        review.select(ReviewComment).where(ReviewComment.issue_id == issue.id)
        .execution_options(populate_existing=True)
    )).scalars().all()
    assert comment.processed is True
    # The subscriber got the edition and the reviewer the ack.
    assert "sub@x.com" in [m["to"] for m in fake.sent]
    assert any("Editor's note" in m["subject"] for m in fake.sent)


async def test_panel_finalize_never_forces_an_open_review_window(engine, session, monkeypatch):
    """It is the timers' finalize, not --force: a silent edition whose window
    is still open is not sent, and the panel says so as an error."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    issue = await _reviewable(session, previewed_minutes_ago=5, reply=None)
    fake, _ = _through_the_real_finalize(monkeypatch)

    with pytest.raises(RuntimeError, match="review window is still open"):
        await admin._build_action("finalize")()
    assert (await _reload(session, issue)).status == IssueStatus.IN_REVIEW
    assert fake.sent == []


async def test_panel_finalize_retries_a_held_edition_and_reports_a_second_failure(
    engine, session, monkeypatch,
):
    """The catch-up ticks skip a held edition; this is the retry. If the
    reply still can't be applied nothing is sent, the reply stays queued,
    and the run ends as an error that says so."""
    issue = await _reviewable(session, previewed_minutes_ago=120, reply="add the essay",
                              held=True)
    fake, _ = _through_the_real_finalize(monkeypatch, provider=_FailingReviseProvider())
    with pytest.raises(RuntimeError, match="still could not be applied"):
        await admin._build_action("finalize")()
    issue = await _reload(session, issue)
    assert issue.status == IssueStatus.IN_REVIEW and issue.revise_alert_sent_at is not None
    assert "sub@x.com" not in [m["to"] for m in fake.sent]
    assert (await admin.today(_=None, session=session))["edition"]["replies_queued"] == 1

    # The same press once the editor can apply it: the held edition goes out.
    fake, _ = _through_the_real_finalize(monkeypatch)
    out = await admin._build_action("finalize")()
    assert out["sent_to"] == 1
    assert (await _reload(session, issue)).status == IssueStatus.SENT


async def test_panel_finalize_that_sent_one_edition_and_left_one_open_is_not_an_error(
    engine, session, monkeypatch,
):
    """The case the button exists for: yesterday's held edition with its queued
    reply, beside today's preview, silent and inside its window. The pass
    revises and broadcasts yesterday's; today's open window is not this
    button's failure. The run used to end as an error naming only today's
    edition, with no word of the broadcast."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    today = await _reviewable(session, previewed_minutes_ago=5, reply=None)
    yesterday = await _reviewable(session, previewed_minutes_ago=26 * 60, reply="cut item 2",
                                  held=True, days_ago=1)
    fake, _ = _through_the_real_finalize(monkeypatch)

    out = await admin._build_action("finalize")()

    assert (await _reload(session, yesterday)).status == IssueStatus.SENT
    assert (await _reload(session, today)).status == IssueStatus.IN_REVIEW
    assert [m["to"] for m in fake.sent].count("sub@x.com") == 1
    # The summary is about the edition that went out, and says the other waits.
    assert out["sent_to"] == 1 and out["run_date"] == yesterday.run_date.isoformat()
    sent_line = f"{yesterday.run_date.isoformat()}: sent to 1 subscriber."
    assert out["message"].startswith(sent_line)
    assert f"{today.run_date.isoformat()}: still in review" in out["message"]
    assert "no reply is queued" in out["message"]


_STUB_ASSEMBLY_NOTE = {
    "stage": "assembly", "count": 1, "at": "2026-11-09 20:31 UTC",
    "message": "assembly call failed; today's issue was assembled by the "
               "deterministic fallback (top-N by score, stub blurbs)",
}


async def test_panel_finalize_beside_a_held_stub_edition_says_why_it_waits(
    engine, session, monkeypatch,
):
    """Today's edition was assembled by the stub fallback, nobody replied,
    and it was held; yesterday's has a queued reply. The pass sends
    yesterday's and re-reads today's without sending or mailing: that hold is
    waiting on him, not a failure of this button, and the summary says what
    it is (the panel used to have one sentence for a -2, "the reply could not
    be applied", and here there is no reply). An OLDER edition going out does
    not expire it: nothing newer has been sent."""
    yesterday = await _reviewable(session, previewed_minutes_ago=26 * 60, reply="cut item 2",
                                  days_ago=1)
    today = await _reviewable(session, previewed_minutes_ago=120, reply=None, held=True)
    today.ops_notes = [_STUB_ASSEMBLY_NOTE]
    await session.commit()
    fake, _ = _through_the_real_finalize(monkeypatch)

    out = await admin._build_action("finalize")()

    assert out["sent_to"] == 1 and out["run_date"] == yesterday.run_date.isoformat()
    assert (await _reload(session, yesterday)).status == IssueStatus.SENT
    assert (await _reload(session, today)).status == IssueStatus.IN_REVIEW
    assert f"{today.run_date.isoformat()}: held, NOT sent" in out["message"]
    assert "automatic fallback" in out["message"]
    assert "could not be applied" not in out["message"] and "expired" not in out["message"]
    assert not any("HELD" in m["subject"] for m in fake.sent)   # alerted once, earlier


async def test_panel_finalize_says_when_it_expired_a_superseded_hold(
    engine, session, monkeypatch,
):
    """The other way round: YESTERDAY's stub edition is the held one and
    today's has a queued reply. The pass sends today's, which ends
    yesterday's hold (``review.expire_superseded_hold``): the summary says it
    expired, the run is a green "done" (nothing is left unsent), and the
    Today card lists it."""
    today = await _reviewable(session, previewed_minutes_ago=120, reply="cut item 2")
    yesterday = await _reviewable(session, previewed_minutes_ago=26 * 60, reply=None,
                                  held=True, days_ago=1)
    yesterday.ops_notes = [_STUB_ASSEMBLY_NOTE]
    await session.commit()
    fake, _ = _through_the_real_finalize(monkeypatch)

    out = await admin._build_action("finalize")()

    assert out["sent_to"] == 1 and out["run_date"] == today.run_date.isoformat()
    assert (await _reload(session, today)).status == IssueStatus.SENT
    assert (await _reload(session, yesterday)).status == IssueStatus.EXPIRED
    day = yesterday.run_date.isoformat()
    assert f"{day}: expired unsent (superseded by the {today.run_date} edition)" in out["message"]
    assert "held, NOT sent" not in out["message"]
    assert [m["subject"] for m in fake.sent if "EXPIRED" in m["subject"]] == [
        f"[AI News review] EXPIRED: the {day} digest was never sent [ai-news#tok1]"]
    session.expire_all()
    card = await admin.today(_=None, session=session)
    assert [x["run_date"] for x in card["expired"]] == [day]
    assert card["other_in_review"] == []


async def test_panel_finalize_error_leads_with_what_was_sent(engine, session, monkeypatch):
    """One edition sent, another still unsent WITH a queued reply: that is a
    failure of this button, so the run is an error, but one that says first
    that a broadcast happened (so he does not press again to get it)."""
    today = await _reviewable(session, previewed_minutes_ago=120, reply="add the essay")
    yesterday = await _reviewable(session, previewed_minutes_ago=26 * 60, reply=None,
                                  days_ago=1)
    fake, _ = _through_the_real_finalize(monkeypatch, provider=_FailingReviseProvider())

    with pytest.raises(RuntimeError) as err:
        await admin._build_action("finalize")()

    text = str(err.value)
    assert text.startswith(f"{yesterday.run_date.isoformat()}: sent to 1 subscriber.")
    assert f"{today.run_date.isoformat()}: the reply still could not be applied" in text
    assert (await _reload(session, yesterday)).status == IssueStatus.SENT
    assert (await _reload(session, today)).status == IssueStatus.IN_REVIEW


async def test_panel_finalize_is_an_error_while_a_queued_reply_waits_out_its_grace(
    engine, session, monkeypatch,
):
    """An open window is only "not this button's failure" when no reply is
    queued. A reply still inside its grace is the thing he pressed for: the
    run is an error (try again shortly), led by what did go out."""
    monkeypatch.setattr(config, "REVIEW_WINDOW_MINUTES", 60)
    monkeypatch.setattr(config, "REVIEW_REPLY_GRACE_MINUTES", 2)
    today = await _reviewable(session, previewed_minutes_ago=5, reply="cut item 2",
                              replied_minutes_ago=0)
    yesterday = await _reviewable(session, previewed_minutes_ago=26 * 60, reply=None,
                                  days_ago=1)
    _through_the_real_finalize(monkeypatch)

    with pytest.raises(RuntimeError) as err:
        await admin._build_action("finalize")()

    text = str(err.value)
    assert text.startswith(f"{yesterday.run_date.isoformat()}: sent to 1 subscriber.")
    assert f"{today.run_date.isoformat()}: NOT sent" in text and "Try again shortly" in text
    assert (await _reload(session, today)).status == IssueStatus.IN_REVIEW


def test_run_status_shows_a_finalize_summarys_message(tmp_path):
    """The run card prints the summary's message (which edition went out, which
    still waits), escaped like every other server string."""
    out = _run_panel_js(tmp_path, """
      renderRun({state: "done", mode: "finalize", run_id: 3, summary: {
        sent_to: 412, run_date: "2026-11-10",
        message: "2026-11-10: sent to 412 subscribers. <b>2026-11-11</b>: still in review."}});
      return {html: $("r-summary").innerHTML};
    """)
    assert "sent to <b>412</b>" in out["html"]
    assert "2026-11-10: sent to 412 subscribers." in out["html"]
    assert "&lt;b&gt;2026-11-11&lt;/b&gt;" in out["html"]


async def test_panel_finalize_with_nothing_in_review_says_so(engine, session, monkeypatch):
    _through_the_real_finalize(monkeypatch)
    with pytest.raises(RuntimeError, match="Nothing is in review"):
        await admin._build_action("finalize")()


async def test_panel_finalize_keeps_strangers_notes_off_the_edition(engine, session, monkeypatch):
    """OPS-4: the web process's anomaly ledger is shared with webhooks; a note
    recorded before this run must not land on the edition it sends."""
    issue = await _reviewable(session, previewed_minutes_ago=120, reply="cut item 2")
    _through_the_real_finalize(monkeypatch)
    anomalies.drain_anomalies()
    anomalies.note_anomaly("author-notes", "a webhook's note from an hour ago")
    await admin._build_action("finalize")()
    notes = (await _reload(session, issue)).ops_notes or []
    assert not any(n.get("stage") == "author-notes" for n in notes)


def test_finalize_is_a_run_mode_and_takes_no_recipient(client, monkeypatch):
    import time

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    hdr = {"X-Admin-Token": "secret"}
    bad = client.post("/admin/api/run", headers=hdr,
                      json={"mode": "finalize", "recipient": "x@example.net"})
    assert bad.status_code == 400

    r = client.post("/admin/api/run", headers=hdr, json={"mode": "finalize"})
    assert r.status_code == 200 and r.json()["mode"] == "finalize"
    st = {}
    for _ in range(100):
        st = client.get("/admin/api/status", headers=hdr).json()
        if st["state"] in ("done", "error"):
            break
        time.sleep(0.05)
    # An empty database: the run ends as an error that names the reason.
    assert st["state"] == "error" and "Nothing is in review" in st["error"], st


def _finalize_js(tmp_path, today: dict, *, answer=True) -> dict:
    return _run_panel_js(tmp_path, f"""
      lastOverview = {{counts: {{active_subscribers: 412}}, env: {{maintainer_email: "h@x.com"}}}};
      __routes["/admin/api/run"] = {{run_id: 8, run: {{state: "running", mode: "finalize"}}}};
      __routes["/admin/api/today"] = {json.dumps(today)};   // re-read at the click
      __confirmAnswer = {json.dumps(answer)};
      renderToday({json.dumps(today)});
      const shown = !$("b-finalize").classList.contains("hidden");
      if(shown) await $("b-finalize").onclick();
      return {{shown, confirms: __confirms, posts: __calls.filter(c => c[0] === "POST")}};
    """)


def test_retry_button_shows_only_when_a_reply_is_queued(tmp_path):
    queued = _edition_payload(has_reply=True, replies_queued=2, held=True,
                              held_since_local="08:14", held_why="why")
    out = _finalize_js(tmp_path, _today_payload(queued))
    assert out["shown"] is True
    [text] = out["confirms"]
    assert "Apply 2 queued replies" in text and "ALL 412 active subscriber" in text
    assert "nothing is sent" in text
    assert out["posts"] == [["POST", "/admin/api/run", {"mode": "finalize"}]]

    declined = _finalize_js(tmp_path, _today_payload(queued), answer=False)
    assert declined["posts"] == []

    # A reply queued on yesterday's edition counts too: finalize acts on it.
    other = _finalize_js(tmp_path, _today_payload(None, other_in_review=[
        _edition_payload(run_date="2026-11-10", replies_queued=1)]))
    assert other["shown"] is True and "Apply 1 queued reply" in other["confirms"][0]

    for quiet in (_today_payload(None), _today_payload(_edition_payload()),
                  _today_payload(_edition_payload(status="sent", replies_not_applied=1))):
        assert _finalize_js(tmp_path, quiet)["shown"] is False


def test_retry_does_not_start_when_the_reply_was_applied_meanwhile(tmp_path):
    """The card can be a minute stale: a tick may have applied the reply and
    sent. The click re-reads today's state before it confirms anything."""
    stale = _today_payload(_edition_payload(has_reply=True, replies_queued=1))
    fresh = _today_payload(_edition_payload(status="sent", sent_local="08:05",
                                            recipient_count=412, replies_applied=1))
    out = _run_panel_js(tmp_path, f"""
      lastOverview = {{counts: {{active_subscribers: 412}}, env: {{}}}};
      renderToday({json.dumps(stale)});
      __routes["/admin/api/today"] = {json.dumps(fresh)};
      await $("b-finalize").onclick();
      return {{confirms: __confirms, posts: __calls.filter(c => c[0] === "POST"),
               msg: $("run-msg").textContent,
               hidden: $("b-finalize").classList.contains("hidden")}};
    """)
    assert out["confirms"] == [] and out["posts"] == []
    assert "No reply is queued any more" in out["msg"] and out["hidden"] is True


# --- card order ---------------------------------------------------------------


def test_the_run_cards_sit_right_under_today():
    """On a phone the audience, costs and timing tables are several screens
    long; what a bad morning needs (today's state, the buttons, the run in
    progress) comes before them."""
    html = Path(STATIC_DIR, "admin.html").read_text()
    order = [html.index(f'id="{card}"') for card in (
        "today-card", "run-card", "status-card", "env-card", "audience-card",
        "costs-card", "timing-card")]
    assert order == sorted(order)


def test_the_panel_escaper_covers_the_apostrophe():
    """An address may carry an apostrophe since today (o'hara@…); the panel's
    esc() was safe only because every use sat in a text node or a
    double-quoted attribute."""
    html = Path(STATIC_DIR, "admin.html").read_text()
    line = next(ln for ln in html.splitlines() if ln.startswith("const esc = "))
    assert '''[&<>"']''' in line and '''"'":"&#39;"''' in line
