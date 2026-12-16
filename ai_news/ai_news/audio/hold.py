"""The send hold: the morning email waits, briefly, for its podcast episode.

The maintainer, 2026-11-23: "could we make them come out simultaneously to
the email ones? Maybe by holding the email until we get a thumbs up from the
podcast version?" An episode can only be built from the edition as it will be
sent, and a reply revises it minutes before nearly every send, so the email
waits for the build: at most ``config.AUDIO_SEND_HOLD_MINUTES`` (0, the
default, is no hold at all). ``docs/audio.md`` "The send hold" has the design,
and ``docs/state-machines.md`` the table of who may send when.

The finalize pass and the audio tick talk only through two small files in
``AUDIO_DIR/hold``: never a lock, never the database, never a call.

    <issue id>.json        written once, by the finalize that begins the
                           hold: {"started", "until"}. Only that pass waits;
                           any later pass for the edition (a resume after a
                           kill, a retry after a failed send, another
                           finalize) finds the file and sends at once.
    <issue id>.audio.json  written by the audio tick: {"state", "at", "why"},
                           state "started" (before anything is bought), then
                           "ready" (the episode is built and staged, unserved)
                           or "failed"; "skipped" when there was nothing to do.

The pass that begins the hold waits, on the monotonic clock, until the audio
says ready, failed or skipped, until nobody has picked the hold up within
``PICKUP_S``, or for the limit; then it sends. A file it can't read or write
ends the hold at once (or never starts one): the email never waits on a doubt.
``until`` in the file is for the audio side (how long to watch for the send).

This module imports nothing but the standard library and ``config``: the send
path imports it, and no audio code runs there (``tests/test_send_hold.py``
pins that).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

from ai_news import config

logger = logging.getLogger(__name__)

# The audio tick runs every minute through the send window
# (ainews-audio.timer): a hold nobody has started on after three is not
# going to be met, and a tick that hasn't run in three is busy or stopped.
PICKUP_S = 180
TICK_FRESH_S = 180
POLL_S = 5
# What the audio tick touches on every pass (audio/alerts.py LAST_TICK; a test
# keeps the two in step). Read here by path, not by import.
LAST_TICK = Path("alerts") / "last-tick"
# Hold files are kept this long, then pruned by the audio tick.
KEEP_DAYS = 3

READY, FAILED, SKIPPED, STARTED = "ready", "failed", "skipped", "started"
# The audio's answers that end a hold at once.
_DONE = (READY, FAILED, SKIPPED)


class Hold(NamedTuple):
    issue_id: str
    started: datetime
    until: datetime


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# How the waits sleep and measure time, read at each call: tests replace them.
_sleep = asyncio.sleep
_clock = time.monotonic


def hold_dir() -> Path:
    return Path(config.AUDIO_DIR) / "hold"


def _hold_path(issue_id) -> Path:
    return hold_dir() / f"{issue_id}.json"


def _audio_path(issue_id) -> Path:
    return hold_dir() / f"{issue_id}.audio.json"


def _limit() -> timedelta:
    return timedelta(minutes=config.AUDIO_SEND_HOLD_MINUTES)


def _why_not(now: datetime) -> str | None:
    """Why there is to be no hold, or None if there may be one."""
    if config.AUDIO_SEND_HOLD_MINUTES <= 0:
        return "the send hold is off"
    if not config.AUDIO_PUBLIC:
        return "the audio edition is not public"
    if not config.audio_enabled():
        return "the audio tick can make no speech (no key, no tone backend)"
    try:
        age = now.timestamp() - (Path(config.AUDIO_DIR) / LAST_TICK).stat().st_mtime
    except OSError:
        return "the audio tick has never run"
    if age > TICK_FRESH_S:
        return f"the audio tick last ran {int(age // 60)} min ago"
    return None


def _write_new(path: Path, record: dict) -> bool:
    """Create ``path`` holding ``record``, whole or not at all. False if it
    exists already: the first writer wins."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record))
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def _read_hold(path: Path) -> Hold:
    record = json.loads(path.read_text())
    started = datetime.fromisoformat(record["started"])
    until = datetime.fromisoformat(record["until"])
    if started.tzinfo is None or until.tzinfo is None:
        raise ValueError("a hold's times carry their zone")
    return Hold(str(record["issue"]), started, until)


def start(issue_id, *, now: datetime | None = None) -> Hold | None:
    """Begin this edition's hold, or None: send now. Never raises.

    **Only the pass that begins a hold waits** (the rule that bounds the
    email's delay: one waiter, one monotonic budget, no clock arithmetic). A
    hold already begun for this edition, by an earlier pass that was killed,
    a send that failed and is retried, or another finalize, means send now:
    the first writer of the file wins, every later one is None."""
    now = now or _utcnow()
    path = _hold_path(issue_id)
    try:
        if path.exists():
            logger.info("Send hold for %s: none (already begun for this edition: "
                        "only its first pass waits)", issue_id)
            return None
        why = _why_not(now)
        if why:
            logger.info("Send hold for %s: none (%s)", issue_id, why)
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        hold = Hold(str(issue_id), now, now + _limit())
        if not _write_new(path, {"issue": hold.issue_id, "started": now.isoformat(),
                                 "until": hold.until.isoformat()}):
            logger.info("Send hold for %s: none (another pass began it first)", issue_id)
            return None
    except Exception as exc:  # noqa: BLE001: a doubt is a send
        logger.warning("Send hold for %s: none (its file: %s: %s)", issue_id,
                       type(exc).__name__, exc)
        return None
    logger.info("Send hold for %s: begun, %d min at most", issue_id,
                config.AUDIO_SEND_HOLD_MINUTES)
    return hold


def begun(issue_id) -> bool:
    """Has a hold been begun for this edition? (Its first pass may still be
    waiting.) Never raises."""
    try:
        return _hold_path(issue_id).exists()
    except Exception:  # noqa: BLE001
        return False


def audio_state(issue_id) -> str | None:
    """What the audio tick last said about this hold: None before it has said
    anything, "unreadable" when what it said can't be read."""
    path = _audio_path(issue_id)
    try:
        return str(json.loads(path.read_text())["state"])
    except FileNotFoundError:
        return None
    except Exception:  # noqa: BLE001
        return "unreadable"


async def wait(hold: Hold) -> str:
    """Wait for the audio: at most the hold's length, measured on the
    monotonic clock from now (``start`` was just called), so no step of the
    wall clock can lengthen it. Returns why the wait ended: "ready", "failed",
    "skipped", "unreadable", "not picked up", "limit" or "error". Never raises
    (a cancelled task still is cancelled)."""
    sleep, clock = _sleep, _clock
    try:
        t0 = clock()
        budget = max(0.0, (hold.until - hold.started).total_seconds())
        while True:
            state = audio_state(hold.issue_id)
            if state in _DONE or state == "unreadable":
                return state
            elapsed = clock() - t0
            if elapsed >= budget:
                return "limit"
            if state is None and elapsed >= PICKUP_S:
                return "not picked up"
            await sleep(min(POLL_S, budget - elapsed))
    except Exception:  # noqa: BLE001: the email never waits on a fault here
        logger.exception("Send hold for %s: the wait failed; sending now", hold.issue_id)
        return "error"


# --- the audio tick's side ----------------------------------------------------


def waiting(*, now: datetime | None = None) -> list[Hold]:
    """Holds the audio has said nothing about yet and whose time is not up,
    oldest first. A file that can't be read is passed over (finalize treats
    it the same way: no hold)."""
    now = now or _utcnow()
    out: list[Hold] = []
    try:
        paths = sorted(hold_dir().glob("*.json"))
    except OSError:
        return out
    for path in paths:
        if path.name.endswith(".audio.json"):
            continue
        try:
            hold = _read_hold(path)
        except Exception:  # noqa: BLE001
            continue
        if hold.until > now and not _audio_path(hold.issue_id).exists():
            out.append(hold)
    return sorted(out, key=lambda h: h.started)


def mark(issue_id, state: str, why: str = "") -> None:
    """Say where the audio is with this hold. Raises OSError: the caller must
    not spend on a hold it couldn't mark as started."""
    path = _audio_path(issue_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"state": state, "at": _utcnow().isoformat(), "why": why[:500]}))
    tmp.replace(path)


def prune(*, now: datetime | None = None) -> int:
    """Delete hold files older than ``KEEP_DAYS``. Returns how many."""
    cutoff = (now or _utcnow()).timestamp() - KEEP_DAYS * 86400
    n = 0
    try:
        for path in hold_dir().iterdir():
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    n += 1
            except OSError:
                continue
    except OSError:
        pass
    return n
