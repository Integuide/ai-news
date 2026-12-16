"""The cross-process run record the ops panel reads.

The behaviour that matters: a run started by a systemd timer must be visible
to the web service (a different process), a run that died without saying so
must not look like it's still going, and none of this may ever raise into the
pipeline.
"""

from __future__ import annotations

import json
import os

import pytest

from ai_news import config, run_state


@pytest.fixture
def state_file(tmp_path, monkeypatch):
    path = tmp_path / "run-state.json"
    monkeypatch.setattr(config, "RUN_STATE_FILE", str(path))
    return path


def test_begin_stage_finish_round_trip(state_file):
    run_state.begin("preview")
    got = run_state.read()
    assert got["state"] == "running"
    assert got["mode"] == "preview"
    assert got["pid"] == os.getpid()
    assert got["started_at"] and got["stale"] is False

    run_state.stage("ingest")
    assert run_state.read()["stage"] == "ingest"

    run_state.finish("done", summary={"ingested": 5})
    got = run_state.read()
    assert got["state"] == "done"
    assert got["summary"] == {"ingested": 5}
    assert got["finished_at"]
    # A finished run is never stale — staleness is only about a *running*
    # record whose process vanished.
    assert got["stale"] is False


def test_no_record_reads_as_none(state_file):
    assert run_state.read() is None


def test_running_record_with_a_dead_process_is_stale(state_file):
    """An OOM-killed run never reaches finish(); it must not read as running.

    Otherwise the panel shows a run that never ends — worse than idle, because
    it looks like progress.
    """
    run_state.begin("preview")
    raw = json.loads(state_file.read_text())
    # A pid that cannot be alive: PID 0 is never a real user process, and
    # run_state treats <= 0 as dead without signalling anything.
    raw["pid"] = 0
    state_file.write_text(json.dumps(raw))

    got = run_state.read()
    assert got["state"] == "running"
    assert got["stale"] is True


def test_stage_and_finish_ignore_another_process_record(state_file):
    """A run may only update its own record.

    Both units run as `ainews`, so nothing but this check stops a panel run
    from stamping its stage onto the scheduled run's record.
    """
    run_state.begin("preview")
    raw = json.loads(state_file.read_text())
    raw["pid"] = os.getpid() + 999_000  # somebody else's run
    raw["stage"] = "ingest"
    state_file.write_text(json.dumps(raw))

    run_state.stage("assembly")
    run_state.finish("done")

    got = run_state.read()
    assert got["stage"] == "ingest"      # untouched
    assert got["state"] == "running"     # untouched


def test_unknown_schema_is_ignored(state_file):
    state_file.write_text(json.dumps({"schema": 999, "state": "running"}))
    assert run_state.read() is None


def test_corrupt_file_is_ignored_not_raised(state_file):
    state_file.write_text("{not json")
    assert run_state.read() is None


def test_empty_path_disables_tracking(monkeypatch):
    monkeypatch.setattr(config, "RUN_STATE_FILE", "")
    run_state.begin("preview")
    run_state.stage("ingest")
    run_state.finish("done")
    assert run_state.read() is None


def test_unwritable_path_never_raises(monkeypatch, tmp_path):
    """Observability must degrade to silence, never take down the digest."""
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    # A path *under a regular file* can't be created, so makedirs/open fail.
    monkeypatch.setattr(config, "RUN_STATE_FILE", str(blocker / "nope" / "state.json"))
    run_state.begin("preview")
    run_state.stage("ingest")
    run_state.finish("done")
    assert run_state.read() is None


def test_write_leaves_no_temp_files_behind(state_file, tmp_path):
    """The panel polls this path; writes are rename-atomic, not in-place."""
    run_state.begin("preview")
    run_state.stage("ingest")
    run_state.finish("done")
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != state_file.name]
    assert leftovers == []


def test_begin_does_not_evict_a_live_run(state_file):
    """The timers overlap: a catch-up tick must not displace a slow preview.

    On 2026-09-04 a finalize catch-up tick ran at 22:10 UTC while the preview
    run went on until 22:47. Letting the two-second tick take the record would
    hide exactly the two-hour run the panel exists to show — and silently, as
    the preview's own stage()/finish() would then no-op on the pid guard.
    """
    import json

    run_state.begin("preview")
    run_state.stage("scoring")
    raw = json.loads(state_file.read_text())
    raw["pid"] = 1  # a live process that isn't us — the "other" run
    raw["pid_start"] = run_state._start_ticks(1)  # ...with its own start time
    state_file.write_text(json.dumps(raw))

    assert run_state.begin("finalize-catchup") is False

    got = run_state.read()
    assert got["mode"] == "preview"     # the long run still owns the record
    assert got["stage"] == "scoring"


def test_begin_takes_over_from_a_dead_run(state_file):
    """A record left behind by a killed run must not block the next one."""
    import json

    run_state.begin("preview")
    raw = json.loads(state_file.read_text())
    raw["pid"] = 0  # never a live process
    state_file.write_text(json.dumps(raw))

    assert run_state.begin("finalize") is True
    assert run_state.read()["mode"] == "finalize"


def test_begin_takes_over_from_a_finished_run(state_file):
    run_state.begin("preview")
    run_state.finish("done")
    assert run_state.begin("finalize") is True
    assert run_state.read()["mode"] == "finalize"


def test_summary_with_odd_values_still_writes(state_file):
    """A stray date in a summary must not strand the record as "running".

    _write swallows failures, so a raising json.dump would leave the run
    looking live forever — and read() would then report it as a process that
    died, which is a monitoring feature crying wolf.
    """
    from datetime import date

    run_state.begin("preview")
    run_state.finish("done", summary={"run_date": date(2026, 9, 4), "sent_to": 3})

    got = run_state.read()
    assert got["state"] == "done"
    assert got["stale"] is False
    assert got["summary"]["run_date"] == "2026-09-04"


def test_idle_tick_hands_back_the_record_it_displaced(state_file):
    """The catch-up timer ticks ~250 times a day and is idle on a normal day.
    Each tick begin()s, so without abandon() the morning run's summary was on
    the panel for five minutes and "finalize-catchup / done" for the rest of
    the day."""
    run_state.begin("preview")
    run_state.stage("send")
    run_state.finish("done", summary={"sent_to": 110})

    assert run_state.begin("finalize-catchup") is True
    assert run_state.read()["mode"] == "finalize-catchup"

    run_state.abandon()
    got = run_state.read()
    assert got["mode"] == "preview"
    assert got["state"] == "done"
    assert got["summary"] == {"sent_to": 110}


def test_idle_tick_with_nothing_before_it_leaves_no_record(state_file):
    assert run_state.read() is None
    run_state.begin("finalize-catchup")
    run_state.abandon()
    assert run_state.read() is None
    assert not state_file.exists()


def test_abandon_never_touches_another_process_record(state_file):
    import json

    run_state.begin("preview")
    raw = json.loads(state_file.read_text())
    raw["pid"] = 1
    state_file.write_text(json.dumps(raw))

    run_state.abandon()
    assert run_state.read()["mode"] == "preview"


def test_a_tick_that_acted_keeps_its_record(state_file):
    """abandon() is the idle path only; finish() still records a real send."""
    run_state.begin("preview")
    run_state.finish("done")
    run_state.begin("finalize-catchup")
    run_state.finish("done", summary={"finalized": [{"sent_to": 110}]})
    got = run_state.read()
    assert got["mode"] == "finalize-catchup"
    assert got["summary"] == {"finalized": [{"sent_to": 110}]}


# --- OPS-5 (2026-11-07 audit): a pid is not a process ------------------------


def _record_for_pid_1(state_file, **fields):
    """Make the file a ``running`` record owned by pid 1 (always alive)."""
    run_state.begin("preview")
    raw = json.loads(state_file.read_text())
    raw.update(pid=1, **fields)
    state_file.write_text(json.dumps(raw))


def test_a_reused_pid_is_not_the_run_that_wrote_the_record(state_file):
    """After a reboot or a pid wrap the number belongs to another process. A
    pid-only check read that ghost as live for good: the panel showed a run
    that never ends, and every later begin() refused, untracked."""
    real = run_state._start_ticks(1)
    if real is None:
        pytest.skip("needs /proc")
    _record_for_pid_1(state_file, pid_start=real + 1)
    assert run_state.read()["stale"] is True
    assert run_state.begin("finalize") is True
    assert run_state.read()["mode"] == "finalize"


def test_a_record_from_an_earlier_boot_is_dead(state_file, monkeypatch):
    monkeypatch.setattr(run_state, "_boot_id", lambda: "this-boot")
    monkeypatch.setattr(run_state, "_start_ticks", lambda pid: None)
    _record_for_pid_1(state_file, boot_id="an-earlier-boot")
    assert run_state.read()["stale"] is True
    _record_for_pid_1(state_file, boot_id="this-boot")
    assert run_state.read()["stale"] is False


def test_begin_records_what_identifies_the_process(state_file, monkeypatch):
    monkeypatch.setattr(run_state, "_boot_id", lambda: "boot-1")
    monkeypatch.setattr(run_state, "_start_ticks", lambda pid: 4242 if pid == os.getpid() else None)
    run_state.begin("preview")
    raw = json.loads(state_file.read_text())
    assert (raw["boot_id"], raw["pid_start"]) == ("boot-1", 4242)
    assert run_state.read()["stale"] is False


def test_without_proc_liveness_falls_back_to_the_pid(state_file, monkeypatch):
    """A non-Linux dev box (or an old record without the fields): pid-only."""
    monkeypatch.setattr(run_state, "_boot_id", lambda: None)
    monkeypatch.setattr(run_state, "_start_ticks", lambda pid: None)
    _record_for_pid_1(state_file, boot_id="whatever", pid_start=7)
    assert run_state.read()["stale"] is False
    raw = json.loads(state_file.read_text())
    del raw["boot_id"], raw["pid_start"]
    state_file.write_text(json.dumps(raw))
    assert run_state.read()["stale"] is False


def test_start_ticks_parses_this_process_and_never_raises():
    if not os.path.exists("/proc/self/stat"):
        pytest.skip("needs /proc")
    assert isinstance(run_state._start_ticks(os.getpid()), int)
    assert run_state._start_ticks(0) is None
    assert run_state._start_ticks(2**31 - 1) is None
