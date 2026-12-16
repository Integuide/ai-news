"""Cross-process record of the pipeline run that is happening right now.

The ops panel's :class:`~server.admin.RunManager` only knows about runs the
panel itself started — it's in-process state on the single uvicorn worker.
The runs that actually matter are started by systemd timers in a *separate*
process, so through an entire scheduled morning the panel read ``idle`` while
the pipeline was an hour into ingest. On 2026-09-04 that was actively
misleading: a run was blocked on a stalled scoring batch and the panel said
nothing was happening, so the only way to see the truth was to SSH in and read
the journal.

So the pipeline publishes its progress to a small JSON file that the web
service reads. A file rather than a table because the two processes are
co-located by design (DEPLOY.md — one droplet, every unit running as
``ainews``), which is the same reason ``AINEWS_VERSION_FILE`` works; it needs
no migration, and it cannot drag a monitoring concern into the pipeline's
transaction.

Everything here is **best-effort and never raises into the caller**. This is
observability: a full disk or a bad path must degrade to "the panel doesn't
know", never take down the digest.

Liveness is by pid, checked against the boot and the process's start time.
A run killed outright never gets to write its finish — an OOM kill, for one:
the kernel's on the droplet, or a dev machine's cgroup memory limit, which
leaves no
traceback — so a ``running`` record whose process is gone is reported
``stale`` rather than believed forever. That is a signal worth having: it's
exactly the shape of a failure that leaves no other trace. A pid
alone isn't the process: after a reboot (or a wrap) the number belongs to
someone else, and a pid-only check read that ghost as live for good — the
panel showed a run that never ends and every later ``begin`` refused, so no
run was tracked again (2026-11-07 audit, OPS-5). So ``begin`` also records
the kernel's boot id and its own start time (``/proc``), and a record whose
boot or start time doesn't match is dead. Where ``/proc`` is missing (a
non-Linux dev box) the check is pid-only, as before.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import tempfile
from datetime import datetime, timezone

from ai_news import config

logger = logging.getLogger(__name__)

# Bumped if the on-disk shape ever changes incompatibly; a reader that doesn't
# recognise the version ignores the file rather than guessing at its fields.
_SCHEMA = 1


# The record begin() replaced, so abandon() can put it back. In-process only:
# it is the one thing about the previous run this process needs to remember.
_displaced: dict | None = None


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(payload: dict) -> None:
    """Atomically replace the state file. Swallows every failure."""
    path = config.RUN_STATE_FILE
    if not path:
        return
    try:
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)
        # Write-then-rename: the panel polls this file every couple of seconds
        # and must never catch a half-written object.
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".run-state-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                # default=str: a summary is caller-supplied, and one stray
                # date in it must not make the write raise. A swallowed
                # failure here would strand the record as "running", which
                # read() would later report as a process that died — a
                # monitoring feature crying wolf is worse than a coarse field.
                json.dump(payload, fh, default=str)
            # mkstemp is 0600; publish 0644 like VERSION_FILE so the read-only
            # `monitor` user can see run progress without repo or DB access.
            os.chmod(tmp, 0o644)
            os.replace(tmp, path)
        except BaseException:
            # A failed write must not leave the temp file behind to accumulate.
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except Exception as exc:  # observability must never break the run
        logger.debug("could not write run state (%s): %s", path, exc)


def _read_raw() -> dict | None:
    path = config.RUN_STATE_FILE
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return None
    except Exception as exc:
        logger.debug("could not read run state (%s): %s", path, exc)
        return None
    if not isinstance(data, dict) or data.get("schema") != _SCHEMA:
        return None
    return data


def _boot_id() -> str | None:
    """This boot's id (a fresh UUID every boot); None without /proc."""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as fh:
            return fh.read().strip() or None
    except Exception:
        return None


def _start_ticks(pid: int) -> int | None:
    """When ``pid`` started, in clock ticks since boot (``/proc/<pid>/stat``
    field 22); None when it can't be read (no /proc, no such process)."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read()
        # Field 2 (the command) is parenthesised and may hold spaces or ")":
        # the fields after the LAST ")" start at field 3, so 22 is index 19.
        return int(stat[stat.rindex(b")") + 2:].split()[19])
    except Exception:
        return None


def _alive(record: dict) -> bool:
    """Is the process that wrote ``record`` still running? Same-box only,
    which is the deployment. The pid must exist AND, when the record carries
    them, be from this boot and have the start time the writer recorded — a
    reused pid is someone else's process (OPS-5)."""
    pid = record.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    boot, this_boot = record.get("boot_id"), _boot_id()
    if boot and this_boot and boot != this_boot:
        return False
    started = record.get("pid_start")
    if isinstance(started, int):
        now = _start_ticks(pid)
        if now is not None and now != started:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists, owned by someone else. Under the deployment both units run as
        # `ainews` so this shouldn't happen, but "exists" is the safe reading.
        return True
    except Exception:
        return False
    return True


def begin(mode: str) -> bool:
    """Record that a run just started. Call once, at the top of the run.

    Refuses to displace a record that is still ``running`` under a live pid.
    The timers overlap by design: the finalize catch-up tick fires every 5
    minutes from 07:00 and a slow preview run can still be going (on
    2026-09-04 a tick ran at 22:10 UTC while the preview ran until 22:47). A
    two-second tick must not evict the two-hour run the panel exists to show
    — and it would, silently: the preview's own stage()/finish() would then
    no-op on the pid guard and its record would never be corrected.

    Returns whether this process now owns the record. A caller that doesn't
    simply goes untracked, which is the right trade: the run that most needs
    to be visible is the one already in flight.

    The record this displaces (a finished run's) is kept in memory so an
    idle catch-up tick can hand it back — see :func:`abandon`.
    """
    global _displaced
    current = _read_raw()
    if (
        current
        and current.get("state") == "running"
        and current.get("pid") != os.getpid()
        and _alive(current)
    ):
        logger.debug(
            "not publishing run state for %s: a %s run (pid %s) is still going",
            mode, current.get("mode"), current.get("pid"),
        )
        return False
    _displaced = current
    _write({
        "schema": _SCHEMA,
        "state": "running",
        "mode": mode,
        "stage": None,
        "pid": os.getpid(),
        # What makes the pid THIS process for a reader in another process:
        # the boot and the start time (OPS-5). None where /proc is missing.
        "boot_id": _boot_id(),
        "pid_start": _start_ticks(os.getpid()),
        "host": socket.gethostname(),
        "started_at": _utcnow_iso(),
        "updated_at": _utcnow_iso(),
        "finished_at": None,
        "summary": None,
        "error": None,
    })
    return True


def stage(name: str) -> None:
    """Record which stage the run is entering.

    This is the field that answers "where is it?" — the question that cost a
    round of SSH on 2026-09-04, when the run was an hour into a stalled batch.
    A stage update for a run this process didn't start is ignored, so a stray
    call can't overwrite somebody else's record.
    """
    current = _read_raw()
    if not current or current.get("pid") != os.getpid():
        return
    current["stage"] = name
    current["updated_at"] = _utcnow_iso()
    _write(current)


def finish(state: str, *, summary: dict | None = None, error: str | None = None) -> None:
    """Record the run's outcome (``state`` is ``done`` or ``error``)."""
    current = _read_raw()
    if not current or current.get("pid") != os.getpid():
        return
    current.update({
        "state": state,
        "updated_at": _utcnow_iso(),
        "finished_at": _utcnow_iso(),
        "summary": summary,
        "error": error,
    })
    _write(current)


def abandon() -> None:
    """This run turned out to be an idle tick: restore the record it displaced.

    The catch-up timer fires every minute 07:00-09:59 then every 5 min to
    15:55 (~250 ticks a day), and on a normal day every one of them is idle — nothing IN_REVIEW, or a
    window still open. Each still calls :func:`begin`, so without this the
    morning run's ``done`` record (mode, stages, summary — what the panel
    exists to show) survived for at most a minute before a
    ``finalize-catchup / done`` record replaced it, and the panel read that
    all day. Same predicate as the heartbeat: a tick that acted keeps its
    record (it is the finalize that mattered), a crash keeps its ``error``
    (a crash is never idle), an idle tick leaves no trace. With nothing to
    restore the file is removed, so "no record" stays "no record".
    """
    global _displaced
    current = _read_raw()
    if not current or current.get("pid") != os.getpid():
        return
    previous, _displaced = _displaced, None
    if previous is not None:
        _write(previous)
        return
    try:
        os.unlink(config.RUN_STATE_FILE)
    except Exception as exc:  # observability must never break the run
        logger.debug("could not clear run state (%s): %s", config.RUN_STATE_FILE, exc)


def read() -> dict | None:
    """The current record, annotated for a reader, or None if there is none.

    Adds ``stale``: a run still marked ``running`` whose process is gone (a
    kill -9 or an OOM kill never reaches :func:`finish`). Callers should
    present a stale record as "this run died", not as "still running".
    """
    data = _read_raw()
    if data is None:
        return None
    data["stale"] = data.get("state") == "running" and not _alive(data)
    return data
