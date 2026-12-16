#!/usr/bin/env python
"""Email an alert when a systemd unit fails — wired via ``OnFailure=``.

Invoked by ``ainews-alert@.service`` with the failed unit name as its only
argument (systemd's ``%n``). Captures that unit's recent journal lines
(best-effort — needs journal read access; if the ``ainews`` user can't read it,
the alert still goes out, just without the tail) and emails ``ALERT_EMAIL`` via
the shared MailgunClient. With Mailgun unconfigured or no ``ALERT_EMAIL`` it logs
instead (dev fallback), so this is always safe to run and never raises.
"""

import asyncio
import fcntl
import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_news import config  # noqa: E402
from integuide.privacy import mask_email

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("ai_news.notify_failure")


class _Cooldown(NamedTuple):
    """The cooldown's verdict for one failure.

    ``suppressed`` counts the failures folded since the last alert that was
    actually DELIVERED; ``total`` counts every failure in the current streak,
    including this one. Both are needed: the first says what this email is
    standing in for, the second says how bad the outage is. They diverge as
    soon as a streak outlives one cooldown window, which is exactly when the
    number starts mattering.
    """

    send: bool
    suppressed: int
    streak_since: str | None
    total: int


@contextmanager
def _state_lock(path: Path):
    """Serialise the state file's read-modify-write across concurrent handlers.

    Several units can fail at once (the timers overlap by design), and each
    gets its own ``ainews-alert@`` process. Without this, two handlers that
    both read before either writes would drop one unit's entry — an extra
    email, never a missing one, but easy enough to just not have. Fail-open:
    if the lock can't be taken (unwritable directory, no fcntl), we proceed
    unlocked rather than lose the alert.
    """
    fh = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(f"{path}.lock", "w")
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    except Exception as exc:
        logger.debug("Alert state lock unavailable (%s); proceeding unlocked", exc)
        if fh is not None:
            fh.close()
        fh = None
    try:
        yield
    finally:
        if fh is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            fh.close()


def _read_state(path: Path) -> dict | None:
    """The whole state file, or None if it can't be trusted (→ send, no cooldown)."""
    try:
        state = json.loads(path.read_text())
        return state if isinstance(state, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        logger.warning("Alert state unreadable (%s); sending without cooldown", exc)
        return None


def _write_state(path: Path, state: dict) -> bool:
    """Atomically replace the state file. False if it couldn't be written."""
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".alert-state-")
        with os.fdopen(fd, "w") as fh:
            json.dump(state, fh)
        os.replace(tmp, path)
        return True
    except Exception as exc:
        logger.warning("Alert state unwritable (%s); cooldown not persisted", exc)
        # os.replace never ran (or failed), so the temp file is still there.
        # Left behind, these accrete: the failure this whole feature exists for
        # is deterministic and fires every minute, so a full disk would drop
        # ~180 stray files a day into the same directory the ops panel reads.
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False


def _entry_fields(entry: object, now: datetime) -> tuple[datetime | None, int, str, int]:
    """(last_sent, suppressed, streak_since, total), each read defensively.

    The file is valid JSON by this point, but that says nothing about the
    VALUES — a hand-edit, a half-rolled-back deploy or a future schema change
    can leave a string where a count was, and an exception here would take the
    alerter down with the thing it exists to report. Anything unparseable
    degrades towards "never sent", i.e. send.
    """
    entry = entry if isinstance(entry, dict) else {}
    now_iso = now.isoformat(timespec="seconds")

    last_sent = None
    raw = entry.get("last_sent")
    if raw:
        try:
            last_sent = datetime.fromisoformat(raw)
            if last_sent.tzinfo is None:
                last_sent = last_sent.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            last_sent = None

    def _count(key: str) -> int:
        try:
            return max(0, int(entry.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    streak_since = entry.get("streak_since")
    if not isinstance(streak_since, str) or not streak_since:
        streak_since = now_iso
    return last_sent, _count("suppressed"), streak_since, _count("total")


def _cooldown_check(unit: str, now: datetime) -> _Cooldown:
    """Should we email for ``unit`` now?

    A deterministically-failing unit fires ``OnFailure`` on every tick, and the
    finalize catch-up ticks every minute through the review window — without a
    cooldown one broken morning is ~180 identical emails, which buries the
    alert instead of delivering it. The FIRST failure always emails; a repeat
    inside ``ALERT_COOLDOWN_MINUTES`` is counted instead, and the counts ride
    along on the next alert that goes out, so a persistent failure reads as
    LOUDER than a one-off rather than quieter.

    This only DECIDES. When it says send, the caller must report the outcome
    through :func:`_cooldown_commit` — the cooldown is armed by a delivered
    email, never by an attempted one, so a Mailgun outage can't open a silent
    window on the one path where the alert was most needed.

    Two limits worth knowing. This only runs on FAILURE, so a streak never
    ends on recovery — it ends at the next alert that sends with nothing folded
    since the last one (that alert starts a fresh streak). And folding
    de-duplicates the COUNT, not the content: a different failure mode inside
    the window is counted, but only the tick that finally sends has its
    journal tail in the email — the journal itself stays the record.

    Best-effort throughout: any error READING the state file returns "send"
    (and the commit that follows rewrites the file from scratch). A write
    error returns "send" too, except for a repeat inside a window armed
    before the file became unwritable: that one is still folded, but its
    count is lost, so the next alert under-reports the streak. A lost alert
    is far worse than a duplicate one, so this function must never be the
    reason an alert doesn't go out.
    """
    if config.ALERT_COOLDOWN_MINUTES <= 0 or not config.ALERT_STATE_FILE:
        return _Cooldown(True, 0, None, 0)

    path = Path(config.ALERT_STATE_FILE)
    with _state_lock(path):
        state = _read_state(path)
        if state is None:
            return _Cooldown(True, 0, None, 0)
        last_sent, suppressed, streak_since, total = _entry_fields(state.get(unit), now)
        total += 1  # this failure

        cooldown = timedelta(minutes=config.ALERT_COOLDOWN_MINUTES)
        # A last_sent in the FUTURE means a clock jump wrote nonsense; treat the
        # cooldown as elapsed rather than muting alerts until the clock catches up.
        within = (
            last_sent is not None
            and last_sent <= now
            and now - last_sent < cooldown
        )
        if not within:
            # Don't persist anything yet — _cooldown_commit owns that, once the
            # send outcome is known. Nothing folded since the last alert means
            # that outage ended and this failure STARTS a streak, so the anchor
            # and the total both restart — otherwise total would carry every
            # failure the unit has ever had into the next "(still failing, N)".
            if not suppressed:
                return _Cooldown(True, 0, None, 1)
            return _Cooldown(True, suppressed, streak_since, total)

        state[unit] = {
            "last_sent": last_sent.isoformat(timespec="seconds"),
            "suppressed": suppressed + 1,
            "streak_since": streak_since,
            "total": total,
        }
        _write_state(path, state)
        return _Cooldown(False, suppressed + 1, streak_since, total)


def _cooldown_commit(unit: str, now: datetime, cd: _Cooldown, *, delivered: bool) -> None:
    """Record what happened to the alert ``cd`` cleared to send.

    Takes the verdict rather than re-deriving it: ``_cooldown_check``
    deliberately doesn't persist when it says send, so the file still holds the
    PRE-send counts — recomputing here would drop this failure from the streak
    total and quietly understate the next email.

    Delivered → arm the cooldown (``last_sent = now``) and clear the folded
    per-window count, keeping ``streak_since``/``total`` so a continuing streak
    still reports its true age and size.

    NOT delivered → leave ``last_sent`` untouched, so the cooldown stays open
    and the next tick tries again. ``send_checked`` returns False on a Mailgun
    API error, and ``_send`` then logs the body to the journal as the record of
    record — but the inbox got nothing, and arming a 30-minute window off that
    would be a hole in the alerting precisely when egress is broken (a droplet
    that can't reach Mailgun is often the reason the pipeline failed too).
    """
    if config.ALERT_COOLDOWN_MINUTES <= 0 or not config.ALERT_STATE_FILE:
        return
    now_iso = now.isoformat(timespec="seconds")
    path = Path(config.ALERT_STATE_FILE)
    with _state_lock(path):
        # An unreadable file starts over from this entry. Returning here left
        # a corrupt file corrupt for good, so every later failure emailed —
        # the flood the cooldown exists to stop (2026-11-07 audit, OPS-7).
        # The other units' entries were unreadable anyway; each re-arms on
        # its own next alert.
        state = _read_state(path)
        if state is None:
            state = {}
        prev_last_sent, _, _, _ = _entry_fields(state.get(unit), now)
        state[unit] = {
            "last_sent": (
                now_iso if delivered
                else (prev_last_sent.isoformat(timespec="seconds") if prev_last_sent else None)
            ),
            # An undelivered attempt is itself a failure nobody saw, so it joins
            # the folded count and rolls forward into whichever alert lands.
            "suppressed": 0 if delivered else cd.suppressed + 1,
            "streak_since": cd.streak_since or now_iso,
            "total": max(cd.total, 1),
        }
        _write_state(path, state)


def _journal_tail(unit: str, lines: int = 40) -> str:
    """Best-effort recent journal for ``unit`` (a note instead, if unreadable)."""
    try:
        result = subprocess.run(
            ["journalctl", "-u", unit, "-n", str(lines), "--no-pager"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return (
            result.stderr.strip()
            or "(no journal output — the ainews user may lack journal read access; "
            "add it to the systemd-journal group to include the tail)"
        )
    except Exception as exc:  # journalctl missing / sandboxed — degrade gracefully
        return f"(could not read journal: {exc})"


def _body(unit: str, host: str, when: str, repeat: str = "") -> str:
    return (
        "A systemd unit failed.\n\n"
        f"Unit:        {unit}\n"
        f"Host:        {host}\n"
        f"Environment: {config.ENVIRONMENT}\n"
        f"Detected at: {when} UTC\n"
        f"{repeat}\n"
        f"--- Recent journal (last 40 lines) ---\n{_journal_tail(unit)}\n"
    )


async def _send(unit: str) -> int:
    host = socket.gethostname()
    now = datetime.now(timezone.utc)
    when = now.isoformat(timespec="seconds")

    # The config guards come BEFORE the cooldown on purpose. When we can't
    # email, the journal IS the alert's record of record (see below), and that
    # record must not be rate-limited — nor should a non-email path spend the
    # cooldown budget and mute the next alert that could actually be sent.
    if not config.ALERT_EMAIL:
        logger.warning(
            "No ALERT_EMAIL configured — alert for %s not emailed:\n%s",
            unit, _body(unit, host, when),
        )
        return 0
    if not config.has_mailgun():
        # The dev fallback the docstring promises: MailgunClient would only log
        # "would send to ..." and drop the body, so put the body in the journal
        # here instead of claiming it was emailed.
        logger.warning(
            "Mailgun not configured — alert for %s not emailed:\n%s",
            unit, _body(unit, host, when),
        )
        return 0

    cd = _cooldown_check(unit, now)
    if not cd.send:
        # Deliberately a plain INFO: the failure itself is already a journal
        # WARNING from the unit that failed, and /health + the heartbeat still
        # see it. This line only records that the EMAIL was folded.
        logger.info(
            "Alert for %s suppressed (%d within the %d-min cooldown, %d in "
            "this streak); the next alert that sends will report them",
            unit, cd.suppressed, config.ALERT_COOLDOWN_MINUTES, cd.total,
        )
        return 0

    repeat = ""
    if cd.suppressed:
        # Two numbers, because after the first cooldown window they diverge and
        # only reporting the per-window one would UNDERSTATE a long outage by
        # more and more each time (07:00 fails, 07:30 says "+29", 08:00 would
        # also say "+29" while 60 have actually happened).
        repeat = (
            f"Repeats:     {cd.suppressed} further failure(s) since the last "
            f"alert were folded into this email; {cd.total} in this streak, "
            f"which began {cd.streak_since} (per-unit cooldown: "
            f"{config.ALERT_COOLDOWN_MINUTES} min)\n"
        )
    body = _body(unit, host, when, repeat)
    # A repeat says more than a first failure — put it in the subject so a
    # persistent break is visible without opening the mail.
    flag = f" (still failing, {cd.total} since {cd.streak_since})" if cd.suppressed else ""
    subject = f"[ai_news ALERT] {unit} failed on {host}{flag}"

    from integuide.email import MailgunClient

    from ai_news.monitoring import send_checked

    # send_checked never raises and reads MailgunClient's None-on-API-error
    # signal — this is the last-resort alert, so a false "emailed" log is the
    # worst possible lie. On non-delivery, the body lands in the journal as
    # the record of record.
    delivered = await send_checked(
        MailgunClient(), to=config.ALERT_EMAIL, subject=subject, text=body,
        what=f"failure alert for {unit}",
        reply_to=config.ALERT_EMAIL,
    )
    # The cooldown is armed by a DELIVERED email, never an attempted one — see
    # _cooldown_commit. On a failed send the window stays open so the next tick
    # retries, and this alert's backlog rolls forward into whichever one lands.
    _cooldown_commit(unit, now, cd, delivered=delivered)
    if delivered:
        logger.info("Failure alert for %s emailed to %s", unit, mask_email(config.ALERT_EMAIL))
    else:
        logger.error("Alert email for %s not delivered; body follows:\n%s", unit, body)
    return 0


def main() -> int:
    unit = sys.argv[1] if len(sys.argv) > 1 else "(unknown unit)"
    return asyncio.run(_send(unit))


if __name__ == "__main__":
    raise SystemExit(main())
