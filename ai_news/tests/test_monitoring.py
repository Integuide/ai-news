"""Heartbeat (dead-man's-switch) + failure-alert helpers.

Both must be best-effort: never raise, never block the daily run. We monkeypatch
the HTTP client (no network) and assert the ping URL convention.
"""

import argparse
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_news import config, monitoring


class _FakeResp:
    def __init__(self, status: int = 200):
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeClient:
    calls: list[str] = []
    status: int = 200
    raise_on_get: bool = False

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url):
        _FakeClient.calls.append(url)
        if _FakeClient.raise_on_get:
            raise RuntimeError("connection refused")
        return _FakeResp(_FakeClient.status)


def _patch(monkeypatch, *, url="https://hc/uuid", status=200, raise_on_get=False):
    _FakeClient.calls = []
    _FakeClient.status = status
    _FakeClient.raise_on_get = raise_on_get
    monkeypatch.setattr(monitoring.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(config, "HEARTBEAT_URL", url, raising=False)


async def test_heartbeat_noop_when_unset(monkeypatch):
    _patch(monkeypatch, url=None)
    assert await monitoring.ping_heartbeat(success=True) is False
    assert _FakeClient.calls == []


async def test_heartbeat_success_pings_base_url(monkeypatch):
    _patch(monkeypatch, url="https://hc/uuid")
    assert await monitoring.ping_heartbeat(success=True) is True
    assert _FakeClient.calls == ["https://hc/uuid"]


async def test_heartbeat_failure_pings_fail_suffix(monkeypatch):
    _patch(monkeypatch, url="https://hc/uuid")
    assert await monitoring.ping_heartbeat(success=False) is True
    assert _FakeClient.calls == ["https://hc/uuid/fail"]


async def test_heartbeat_swallows_errors(monkeypatch):
    # A monitor that's down / 5xx must never propagate out of the run.
    _patch(monkeypatch, raise_on_get=True)
    assert await monitoring.ping_heartbeat(success=True) is False
    _patch(monkeypatch, status=503)
    assert await monitoring.ping_heartbeat(success=True) is False


# --- notify_failure ---------------------------------------------------------

_NF_SPEC = importlib.util.spec_from_file_location(
    "notify_failure",
    Path(__file__).resolve().parent.parent / "scripts" / "notify_failure.py",
)
notify_failure = importlib.util.module_from_spec(_NF_SPEC)
_NF_SPEC.loader.exec_module(notify_failure)


def test_journal_tail_returns_a_string():
    # Whatever journalctl does in the sandbox, we must get a non-crashing string.
    out = notify_failure._journal_tail("ainews-daily.service", lines=5)
    assert isinstance(out, str) and out


async def test_notify_failure_logs_when_no_alert_email(monkeypatch):
    # No ALERT_EMAIL → it logs instead of emailing, and returns 0 (safe to run).
    monkeypatch.setattr(notify_failure.config, "ALERT_EMAIL", "", raising=False)
    rc = await notify_failure._send("ainews-daily.service")
    assert rc == 0


# --- OnFailure alert cooldown (2026-09-05) -----------------------------------
# The finalize catch-up timer ticks EVERY MINUTE through the review window, so a
# deterministically-failing unit would otherwise email ~180 identical alerts
# before 10:00. The cooldown de-duplicates without hiding: repeats are counted
# and folded into the next alert that is actually DELIVERED.

def _cooldown_env(monkeypatch, tmp_path, minutes=30):
    monkeypatch.setattr(
        notify_failure.config, "ALERT_COOLDOWN_MINUTES", minutes, raising=False
    )
    monkeypatch.setattr(
        notify_failure.config, "ALERT_STATE_FILE",
        str(tmp_path / "alert-state.json"), raising=False,
    )


T0 = datetime(2026, 9, 5, 21, 0, tzinfo=timezone.utc)


def _fail(unit, at, *, delivered=True):
    """One failure: check, and (when it clears) report the send outcome."""
    cd = notify_failure._cooldown_check(unit, at)
    if cd.send:
        notify_failure._cooldown_commit(unit, at, cd, delivered=delivered)
    return cd


def test_alert_cooldown_first_sends_then_folds(monkeypatch, tmp_path):
    _cooldown_env(monkeypatch, tmp_path)
    unit = "ainews-finalize-catchup.service"

    # First failure always emails, with no repeat line.
    first = _fail(unit, T0)
    assert (first.send, first.suppressed, first.streak_since) == (True, 0, None)

    # Every tick inside the window is counted, not emailed.
    for i, minutes in enumerate([1, 2, 3, 10, 29], start=1):
        cd = _fail(unit, T0 + timedelta(minutes=minutes))
        assert (cd.send, cd.suppressed) == (False, i)

    # Once the cooldown lapses the next failure sends AND reports the backlog,
    # anchored to when the streak started — a persistent break must read as
    # louder than a one-off, never quieter.
    cd = _fail(unit, T0 + timedelta(minutes=31))
    assert (cd.send, cd.suppressed) == (True, 5)
    assert cd.streak_since == T0.isoformat(timespec="seconds")
    # ...and that send re-arms the cooldown with a cleared per-window counter.
    assert _fail(unit, T0 + timedelta(minutes=32)).send is False


def test_alert_cooldown_total_keeps_growing_across_windows(monkeypatch, tmp_path):
    """The per-window count resets on every send; the streak total must not.

    Reporting only the per-window number understates a long outage by more and
    more each cycle — 07:30 says "+29", and so would 08:00 and 08:30, while 60
    and 90 failures have actually happened. ``total`` is what makes the second
    and later alerts honest.
    """
    _cooldown_env(monkeypatch, tmp_path)
    unit = "ainews-daily.service"
    sends = []
    # Two hours of once-a-minute failures with a 30-min cooldown.
    for minute in range(0, 121):
        cd = _fail(unit, T0 + timedelta(minutes=minute))
        if cd.send:
            sends.append(cd)

    # One at 00:00, then one per cooldown window.
    assert [s.total for s in sends] == [1, 31, 61, 91, 121]
    # The per-window count resets each time (29, not 30: the failure that
    # clears the cooldown is the one being reported, not a folded one)...
    assert [s.suppressed for s in sends] == [0, 29, 29, 29, 29]
    # ...while the streak anchor stays pinned to the first failure, so
    # "total since streak_since" is arithmetically true on every alert.
    assert all(
        s.streak_since == T0.isoformat(timespec="seconds") for s in sends[1:]
    )


def test_alert_cooldown_total_restarts_with_a_new_streak(monkeypatch, tmp_path):
    """A fresh outage reports its own count, not the unit's lifetime tally.

    A send with nothing folded since the previous alert means the earlier
    outage ended; the streak anchor restarts there, and ``total`` must restart
    with it or the next "(still failing, N since <today>)" overstates a
    one-morning break by every failure the unit ever had.
    """
    _cooldown_env(monkeypatch, tmp_path)
    unit = "ainews-preview.service"
    # Yesterday: a 30-minute outage, 31 failures across two alerts — the second
    # (at minute 30) reports the 29 folded ones, so nothing is left unreported.
    for minute in range(0, 31):
        _fail(unit, T0 + timedelta(minutes=minute))

    # Today: the first failure is a new streak of one.
    day2 = T0 + timedelta(days=1)
    cd = _fail(unit, day2)
    assert (cd.send, cd.suppressed, cd.streak_since, cd.total) == (True, 0, None, 1)
    # Folded repeats count from that anchor, not from yesterday's tally.
    for minutes in (1, 2):
        _fail(unit, day2 + timedelta(minutes=minutes))
    cd = _fail(unit, day2 + timedelta(minutes=31))
    assert (cd.send, cd.suppressed, cd.total) == (True, 2, 4)
    assert cd.streak_since == day2.isoformat(timespec="seconds")


def test_alert_cooldown_not_armed_by_an_undelivered_alert(monkeypatch, tmp_path):
    """A Mailgun failure must not open a silent 30-minute window.

    ``send_checked`` returns False on an API error and ``_send`` logs the body
    to the journal — but nothing reached the inbox, and a droplet that can't
    reach Mailgun is often why the pipeline failed in the first place. So the
    cooldown is armed by a DELIVERED email only: the next tick tries again, and
    the backlog rolls forward into whichever alert finally lands.
    """
    _cooldown_env(monkeypatch, tmp_path)
    unit = "ainews-preview.service"

    assert _fail(unit, T0, delivered=False).send is True
    # Undelivered → the very next failure a minute later still tries.
    assert _fail(unit, T0 + timedelta(minutes=1), delivered=False).send is True
    # A third attempt gets through; it carries everything since the streak began.
    cd = _fail(unit, T0 + timedelta(minutes=2), delivered=True)
    assert cd.send is True and cd.total == 3
    # NOW the cooldown is armed.
    assert _fail(unit, T0 + timedelta(minutes=3)).send is False


def test_alert_cooldown_is_per_unit(monkeypatch, tmp_path):
    # One noisy unit must never mute a different unit's first failure.
    _cooldown_env(monkeypatch, tmp_path)
    assert _fail("ainews-finalize.service", T0).send is True
    assert _fail("ainews-finalize.service", T0).send is False
    assert _fail("ainews-preview.service", T0).send is True


def test_alert_cooldown_fails_open(monkeypatch, tmp_path):
    """Every failure mode of the state file must still let the alert through —
    a lost alert is far worse than a duplicate one."""
    unit = "ainews-daily.service"

    # Disabled by config (0 = the pre-2026-09-05 every-failure-emails behaviour).
    _cooldown_env(monkeypatch, tmp_path, minutes=0)
    assert _fail(unit, T0).send is True
    for _ in range(3):
        assert _fail(unit, T0).send is True

    # Corrupt state file.
    _cooldown_env(monkeypatch, tmp_path)
    state = tmp_path / "alert-state.json"
    state.write_text("{not json")
    assert notify_failure._cooldown_check(unit, T0).send is True

    # A state file that is a list, not an object.
    state.write_text("[1, 2]")
    assert notify_failure._cooldown_check(unit, T0).send is True

    # An unwritable directory (the missing `chown /var/lib/ainews` case, which
    # has silently no-op'd a state write on this box before). Both halves must
    # cope — and _cooldown_commit must not raise either.
    monkeypatch.setattr(
        notify_failure.config, "ALERT_STATE_FILE",
        "/proc/definitely-not-writable/alert-state.json", raising=False,
    )
    cd = notify_failure._cooldown_check(unit, T0)
    assert cd.send is True
    notify_failure._cooldown_commit(unit, T0, cd, delivered=True)


def test_a_corrupt_alert_state_file_is_rewritten_so_the_cooldown_rearms(monkeypatch, tmp_path):
    """OPS-7 (2026-11-07 audit): a corrupt file made the check send (right)
    and the commit return without writing (wrong) — it stayed corrupt, and
    every failure after it emailed: ~180 on a broken morning."""
    _cooldown_env(monkeypatch, tmp_path)
    unit = "ainews-finalize-catchup.service"
    state = tmp_path / "alert-state.json"
    state.write_text("{not json")

    assert _fail(unit, T0).send is True
    assert json.loads(state.read_text())[unit]["last_sent"] == T0.isoformat(timespec="seconds")
    folded = _fail(unit, T0 + timedelta(minutes=1))
    assert (folded.send, folded.suppressed) == (False, 1)

    # An undelivered first alert rewrites it too, without arming the window.
    state.write_text("{not json")
    assert _fail(unit, T0, delivered=False).send is True
    assert json.loads(state.read_text())[unit]["last_sent"] is None
    assert _fail(unit, T0 + timedelta(minutes=1)).send is True


def test_alert_cooldown_survives_a_backwards_clock(monkeypatch, tmp_path):
    # A last_sent stamped in the future (clock jump / a restored state file)
    # must not mute alerts until real time catches up.
    _cooldown_env(monkeypatch, tmp_path)
    (tmp_path / "alert-state.json").write_text(
        json.dumps({"u": {"last_sent": (T0 + timedelta(hours=6)).isoformat(), "suppressed": 0}})
    )
    assert notify_failure._cooldown_check("u", T0).send is True
    # A junk timestamp is treated as "never sent", not as a live cooldown.
    (tmp_path / "alert-state.json").write_text(
        json.dumps({"u": {"last_sent": "not-a-date", "suppressed": 0}})
    )
    assert notify_failure._cooldown_check("u", T0).send is True


def test_alert_cooldown_survives_junk_field_values(monkeypatch, tmp_path):
    """Valid JSON is not valid STATE. A hand-edit or a schema change can leave
    a string where a count was, and an exception here would take down the
    alerter along with whatever it was trying to report — so every field is
    coerced defensively and anything unparseable degrades to "send"."""
    _cooldown_env(monkeypatch, tmp_path)
    state = tmp_path / "alert-state.json"
    for entry in (
        {"last_sent": T0.isoformat(), "suppressed": "not-a-number"},
        {"last_sent": T0.isoformat(), "suppressed": None, "streak_since": 17},
        {"last_sent": 12345, "suppressed": 1},          # non-string timestamp
        {"last_sent": ["a"], "suppressed": [], "total": {}},
        {"suppressed": -4, "total": -9},                 # negative counts
        "a string, not an object",                       # entry isn't a dict
    ):
        state.write_text(json.dumps({"u": entry}))
        cd = notify_failure._cooldown_check("u", T0)
        assert isinstance(cd.suppressed, int) and cd.suppressed >= 0
        assert isinstance(cd.total, int) and cd.total >= 1
    # The one entry with a live, parseable last_sent still suppresses — the
    # hardening must not accidentally disable the cooldown wholesale.
    state.write_text(json.dumps({"u": {"last_sent": T0.isoformat(), "suppressed": 0}}))
    assert notify_failure._cooldown_check("u", T0).send is False


def test_alert_state_write_leaves_no_temp_files(monkeypatch, tmp_path):
    """A mid-write failure must not litter. The failure this feature exists for
    fires every minute, so a full disk would otherwise drop ~180 stray
    `.alert-state-*` files a day into the directory the ops panel reads."""
    _cooldown_env(monkeypatch, tmp_path)
    path = tmp_path / "alert-state.json"

    def boom(*a, **kw):
        raise OSError("No space left on device")

    monkeypatch.setattr(notify_failure.json, "dump", boom)
    assert notify_failure._write_state(path, {"u": {}}) is False
    assert list(tmp_path.glob(".alert-state-*")) == []


# --- run_daily heartbeat wiring ----------------------------------------------

_RD_SPEC = importlib.util.spec_from_file_location(
    "run_daily_script",
    Path(__file__).resolve().parent.parent / "scripts" / "run_daily.py",
)
run_daily_script = importlib.util.module_from_spec(_RD_SPEC)
_RD_SPEC.loader.exec_module(run_daily_script)


def test_configure_logging_quiets_httpx():
    """The daily entrypoint keeps httpx at WARNING (a slow batch poll otherwise
    floods the journal with one INFO request line every 30s); --verbose restores
    inheritance from the root logger for wire-level debugging."""
    import logging

    # httpx2 is the Anthropic SDK's client (1.x), and the batch poll goes through it.
    loggers = [logging.getLogger(name) for name in ("httpx", "httpx2")]
    before = [lg.level for lg in loggers]
    try:
        run_daily_script._configure_logging(verbose=False)
        assert [lg.level for lg in loggers] == [logging.WARNING] * 2
        run_daily_script._configure_logging(verbose=True)
        assert [lg.level for lg in loggers] == [logging.NOTSET] * 2
    finally:
        for lg, level in zip(loggers, before):
            lg.setLevel(level)


def test_unsent_count_flags_held_skipped_and_early():
    """Any finalize result that didn't cleanly send must read as a failure: a
    held reply (-2), an early window (-1), or a duplicate-run_date hold
    (sent_to == 0 + skipped). A clean 0-subscriber send stays a success."""
    assert run_daily_script._unsent_count([]) == 0
    assert run_daily_script._unsent_count([{"sent_to": 3}, {"sent_to": 0}]) == 0
    assert run_daily_script._unsent_count([
        {"sent_to": -2},
        {"sent_to": -1},
        {"sent_to": 0, "skipped": "duplicate run_date"},
        {"sent_to": 1},
    ]) == 3
    # A hold that expired this pass (a newer edition went out) is not a digest
    # anyone still owes: review.expire_superseded_hold.
    assert run_daily_script._unsent_count([
        {"sent_to": 1}, {"sent_to": 0, "expired": "superseded by the 2026-11-15 edition"},
    ]) == 0


async def test_an_expiry_alone_does_not_make_a_tick_ping(monkeypatch):
    """A catch-up tick pings only when it acts on a digest. Expiring a hold
    sends nothing, so it must not paint the day green ahead of the primary;
    the primary, with today's edition out, pings success."""
    expired = [{"sent_to": 0, "status": "expired", "expired": "superseded by the 2026-11-15 edition"}]
    assert await _run_main(monkeypatch, _args(finalize=True, catchup=True), expired) == []
    assert await _run_main(monkeypatch, _args(finalize=True), expired) == [True]
    # Still red while the hold is waiting on him and nothing newer is out.
    assert await _run_main(monkeypatch, _args(finalize=True), [{"sent_to": -2}]) == [False]


def _args(**kw):
    base = dict(send=False, dry_run=False, preview=False, finalize=False, force=False,
                catchup=False)
    base.update(kw)
    return argparse.Namespace(**base)


async def _run_main(monkeypatch, args, results, *, today_sent=True):
    """Drive the script's _main with the DB/pipeline stubbed; return the pings."""
    pings: list[bool] = []

    async def fake_ping(success):
        pings.append(success)
        return True

    async def fake_finalize(**kw):
        return results

    async def fake_today_sent():
        return today_sent

    async def fake_dispose():
        return None

    monkeypatch.setattr(run_daily_script, "ping_heartbeat", fake_ping)
    monkeypatch.setattr(run_daily_script, "finalize_due_reviews", fake_finalize)
    monkeypatch.setattr(run_daily_script, "today_edition_sent", fake_today_sent)
    monkeypatch.setattr(run_daily_script, "init_db", lambda: None)
    monkeypatch.setattr(run_daily_script, "dispose_db", fake_dispose)
    assert await run_daily_script._main(args) == 0
    return pings


async def test_scheduled_finalize_that_sends_nothing_pings_failure(monkeypatch):
    # The duplicate-run_date hold reports sent_to=0 + skipped — without the
    # broader check the dead-man's-switch would read it as a healthy morning.
    pings = await _run_main(
        monkeypatch, _args(finalize=True),
        [{"sent_to": 0, "skipped": "duplicate run_date"}],
    )
    assert pings == [False]


async def test_scheduled_finalize_clean_send_pings_success(monkeypatch):
    pings = await _run_main(monkeypatch, _args(finalize=True), [{"sent_to": 2}])
    assert pings == [True]


async def test_dry_run_finalize_never_pings_heartbeat(monkeypatch):
    """--finalize --dry-run is a manual check, not the daily obligation — it
    must not feed the dead-man's-switch at all (a success ping would mask a
    missed scheduled run)."""
    pings = await _run_main(
        monkeypatch, _args(finalize=True, dry_run=True), [{"sent_to": 1}]
    )
    assert pings == []


async def test_finalize_with_nothing_in_review_and_no_edition_pings_failure(monkeypatch):
    """The 2026-07-02 silent day-slip: the preview run overran, so the 08:50
    finalize found nothing IN_REVIEW and pinged GREEN while no digest went out.
    An empty scheduled finalize must check that today's edition is actually
    SENT before calling the morning healthy."""
    pings = await _run_main(monkeypatch, _args(finalize=True), [], today_sent=False)
    assert pings == [False]


async def test_finalize_with_nothing_to_do_but_edition_sent_pings_success(monkeypatch):
    # E.g. the maintainer force-finalized early by hand: the scheduled firing
    # finds nothing IN_REVIEW, but today's digest IS out — a healthy morning.
    pings = await _run_main(monkeypatch, _args(finalize=True), [], today_sent=True)
    assert pings == [True]


async def test_catchup_idle_tick_never_pings(monkeypatch):
    """Catch-up ticks fire every min 07:00-09:59, then every 5 min to 15:55
    Sydney. When idle — nothing in review, or a
    window still open (-1) — they must not ping at all: a stream of idle
    success pings would repaint a missed morning green, and idle failure pings
    would flap the monitor all morning."""
    assert await _run_main(monkeypatch, _args(finalize=True, catchup=True), []) == []
    assert await _run_main(
        monkeypatch, _args(finalize=True, catchup=True), [{"sent_to": -1}],
        today_sent=False,
    ) == []


async def test_catchup_tick_that_sends_pings_success(monkeypatch):
    # The late-morning send — the recovery signal the monitor should see.
    pings = await _run_main(
        monkeypatch, _args(finalize=True, catchup=True), [{"sent_to": 3}]
    )
    assert pings == [True]


async def test_catchup_tick_with_held_reply_pings_failure(monkeypatch):
    # A newly-held revise failure (-2) surfaced by a catch-up tick is a real
    # failure, not idleness.
    pings = await _run_main(
        monkeypatch, _args(finalize=True, catchup=True), [{"sent_to": -2}]
    )
    assert pings == [False]


async def _run_state_outcome(monkeypatch, args, results, *, today_sent=True) -> str:
    """Which run-state call closed the run: ``abandon`` (hand back the record
    this run displaced) or ``finish`` (keep its own)."""
    calls: list[str] = []
    monkeypatch.setattr(run_daily_script.run_state, "begin", lambda mode: True)
    monkeypatch.setattr(run_daily_script.run_state, "abandon", lambda: calls.append("abandon"))
    monkeypatch.setattr(
        run_daily_script.run_state, "finish",
        lambda state, **kw: calls.append(f"finish:{state}"))
    await _run_main(monkeypatch, args, results, today_sent=today_sent)
    (outcome,) = calls
    return outcome


async def test_noop_primary_finalize_hands_the_run_state_record_back(monkeypatch):
    """Since the primary finalize WAITS for the shared flock (2026-09-18) it
    runs every morning — and on a replied morning the catch-up tick sent hours
    earlier, so the primary finds nothing IN_REVIEW and today's edition SENT.
    That is as idle as an idle tick: finishing its own empty record would
    displace the tick's send summary from the ops panel at 10:00 every replied
    day (the thing ``run_state.abandon`` exists to prevent). A send keeps its
    record; so does the slow-morning MISS, which is not idle."""
    assert await _run_state_outcome(
        monkeypatch, _args(finalize=True), [], today_sent=True) == "abandon"
    assert await _run_state_outcome(
        monkeypatch, _args(finalize=True), [{"sent_to": 2}]) == "finish:done"
    assert await _run_state_outcome(
        monkeypatch, _args(finalize=True), [], today_sent=False) == "finish:done"
    assert await _run_state_outcome(
        monkeypatch, _args(finalize=True), [{"sent_to": -1}]) == "finish:done"
    # The catch-up predicate is unchanged: idle hands back, acting keeps.
    assert await _run_state_outcome(
        monkeypatch, _args(finalize=True, catchup=True), []) == "abandon"
    assert await _run_state_outcome(
        monkeypatch, _args(finalize=True, catchup=True), [{"sent_to": 3}]) == "finish:done"


async def test_scheduled_preview_account_error_pings_failure_and_exits_nonzero(monkeypatch):
    """The 2026-08-31 morning: the Anthropic credit balance ran out mid-run,
    assembly stubbed, and the preview run pinged GREEN. An account-level
    rejection now propagates out of the pipeline as ``LLMAccountError`` — and
    the entrypoint's crash path must turn that into a fail ping + a non-zero
    exit (so ``OnFailure=ainews-alert@`` emails the journal tail)."""
    import pytest

    from ai_news.llm.provider import LLMAccountError

    pings: list[bool] = []

    async def fake_ping(success):
        pings.append(success)
        return True

    async def fake_run_daily(**kw):
        raise LLMAccountError("Anthropic account cannot serve requests (HTTP 400)")

    async def fake_dispose():
        return None

    monkeypatch.setattr(run_daily_script, "ping_heartbeat", fake_ping)
    monkeypatch.setattr(run_daily_script, "run_daily", fake_run_daily)
    monkeypatch.setattr(run_daily_script, "init_db", lambda: None)
    monkeypatch.setattr(run_daily_script, "dispose_db", fake_dispose)

    with pytest.raises(LLMAccountError):
        await run_daily_script._main(_args(preview=True))
    assert pings == [False]


async def test_scheduled_runs_wait_for_the_pipeline_lock_and_manual_ones_do_not(monkeypatch):
    """ITEM-3: the scheduled preview queues behind a test run started just
    before 06:30 instead of failing the morning; a dry run fails fast."""
    from types import SimpleNamespace as NS

    waits: list[float] = []

    async def fake_run_daily(**kw):
        waits.append(kw["lock_wait_s"])
        return NS(as_dict=lambda: {})

    async def fake_ping(success):
        return True

    async def fake_dispose():
        return None

    monkeypatch.setattr(run_daily_script, "ping_heartbeat", fake_ping)
    monkeypatch.setattr(run_daily_script, "run_daily", fake_run_daily)
    monkeypatch.setattr(run_daily_script, "init_db", lambda: None)
    monkeypatch.setattr(run_daily_script, "dispose_db", fake_dispose)
    await run_daily_script._main(_args(preview=True))
    await run_daily_script._main(_args(send=True))
    await run_daily_script._main(_args(dry_run=True))
    assert waits == [run_daily_script.SCHEDULED_LOCK_WAIT_S] * 2 + [0]
