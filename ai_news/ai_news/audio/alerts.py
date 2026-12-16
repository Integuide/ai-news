"""One email per event, when the audio edition needs a person.

The audio tick's only alert was its unit failing on the attempt that gives up
(``OnFailure``). These are the things that leave no failed unit: an episode
that was published with its quotes rebuilt, an edition whose episode nothing is
building, a correction no rebuild will read. ``docs/audio.md`` ("What can reach
you") lists them.

An event is **recorded** first (``record``: one file under ``AUDIO_DIR/alerts``,
created exclusively, and a journal line) and **sent** at the end of the run
(``send_pending``), outside any database session, so that nothing here can slow
or fail a build. The file then stays, which is what makes it one email; an
outage's file goes when the outage ends (``over``). Only production sends.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from sqlalchemy import func, select

from ai_news import config
from ai_news.db import session_scope
from ai_news.digest import _issue_quick_takes, issue_corrections
from ai_news.models import AudioEpisode, Issue
from ai_news.sources.base import to_utc
from ai_news.visibility import visible_conditions

logger = logging.getLogger(__name__)

# An event has one key, whatever it is about, and the key is its file's name.
_SAFE = re.compile(r"[^a-z0-9.-]+")
# An outage is one event until it ends (``over``).
NO_KEY, TIMER = "no-key", "timer"
LAST_TICK = "last-tick"  # not an event: when a tick last looked for work
# A send Mailgun refuses, or that never reached it, is tried on this many runs.
_TRIES = 5


def _mark(key: str) -> Path:
    return Path(config.AUDIO_DIR) / "alerts" / _SAFE.sub("-", key.lower())


def _write(mark: Path, event: dict, *, new: bool) -> bool:
    """The event's file, whole or not at all. False when ``new`` and there is one."""
    tmp = mark.with_name(f".{mark.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(event))
        if not new:
            tmp.replace(mark)
            return True
        os.link(tmp, mark)  # fails if another runner's is there
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def record(key: str, subject: str, details: str) -> bool:
    """Note an event, the first time only: True when this call did. Never
    raises: an alert must not break what it is about. (With the disk full or
    ``AUDIO_DIR`` unwritable there is the journal line and no email; the build
    itself fails there too, and the unit's failure mails.)"""
    mark = _mark(key)
    try:
        if mark.exists():
            return False
        mark.parent.mkdir(parents=True, exist_ok=True)
        if not _write(mark, {"subject": subject, "details": details, "tries": 0}, new=True):
            return False
    except OSError:
        logger.exception("audio alert (%s): %s (it could not be recorded)", key, subject)
        return False
    logger.warning("audio alert (%s): %s: %s", key, subject, details.splitlines()[0] if details else "")
    return True


def over(key: str) -> None:
    """What ``key`` was about has ended: the next time is a new event."""
    try:
        _mark(key).unlink(missing_ok=True)
    except OSError:
        logger.exception("audio alert %s: its mark could not be removed (continuing)", key)


async def send_pending(only: str | None = None) -> None:
    """Email what has been recorded and not sent. A send that failed (Mailgun
    answered with an error, or was not reached) is tried again on the next run,
    ``_TRIES`` times in all; one that may have arrived (a timeout after the
    request went, a run killed while it was going) is not, because a second email
    is worse than a missing one here: the journal has it. Never raises."""
    try:
        marks = [_mark(only)] if only else sorted((Path(config.AUDIO_DIR) / "alerts").glob("[!.]*"))
    except OSError:
        return
    for mark in marks:
        try:
            event = json.loads(mark.read_text())
            pending = "done" not in event and event["subject"]
        except (OSError, ValueError, KeyError, TypeError):  # ended meanwhile, or not an event's file
            continue
        if not pending:
            continue
        try:
            event["tries"] += 1
            _write(mark, {**event, "done": "unsure"}, new=False)  # true from here until the answer
            done = await _send(event)
            if not done and event["tries"] >= _TRIES:
                logger.error("audio alert (%s) failed %d times; giving up on it", mark.name, event["tries"])
                done = "gave up"
            _write(mark, {**event, "done": done} if done else event, new=False)
        except Exception:
            logger.exception("audio alert %s failed (continuing)", mark.name)


async def _send(event: dict) -> str:
    """"sent", "logged" (no email goes from here) or "unsure"; "" to try again."""
    if not (config.IS_PRODUCTION and config.ALERT_EMAIL and config.has_mailgun()):
        return "logged"
    from integuide.email import MailgunClient

    from ai_news.monitoring import delivery_failed

    client = MailgunClient()
    body = (
        f"{event['details']}\n\n"
        f"Host:        {socket.gethostname()}\n"
        f"Environment: {config.ENVIRONMENT}\n"
        f"Detected at: {datetime.now(timezone.utc).isoformat(timespec='seconds')} UTC\n\n"
        "This is the only email about this. The journal has the rest: "
        "journalctl -u ainews-audio -u ainews-preview -n 60 --no-pager\n"
    )
    try:
        result = await client.send(to=config.ALERT_EMAIL, subject=f"[ai_news ALERT] {event['subject']}",
                                   text=body, reply_to=config.ALERT_EMAIL)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        logger.warning("audio alert NOT delivered (%s); it is tried again", type(exc).__name__)
        return ""
    except Exception as exc:
        logger.warning("audio alert may not have been delivered (%s); it is not sent again", type(exc).__name__)
        return "unsure"
    if delivery_failed(client, result):
        logger.warning("audio alert NOT delivered (Mailgun answered with an error); it is tried again")
        return ""
    return "sent"


# --- the events -----------------------------------------------------------------


def tick_ran() -> None:
    """A tick got as far as looking for work: the timer is alive, which ends any
    alert that it isn't."""
    over(TIMER)
    try:
        path = _mark(LAST_TICK)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    except OSError:
        logger.exception("audio: the last tick could not be noted (continuing)")


def _last_tick() -> datetime | None:
    try:
        return datetime.fromtimestamp(_mark(LAST_TICK).stat().st_mtime, timezone.utc)
    except OSError:
        return None


async def in_use(session) -> bool:
    """The podcast has published an episode: before that, silence is normal."""
    return bool((await session.execute(
        select(func.count()).select_from(AudioEpisode).where(AudioEpisode.audio_file.is_not(None))
    )).scalar_one())


def key_missing(waiting: int) -> None:
    """The speech key has gone while an edition waits. Once, until a tick finds
    a key again."""
    record(
        NO_KEY, "audio: no speech key, no episode",
        "ELEVENLABS_API_KEY is not set, so the audio tick builds nothing, and "
        f"{waiting} edition(s) are owed an episode or a rebuild. Put the key back with "
        "`scripts/set_audio_key.py` (DEPLOY.md Part 14); the next tick builds them.")


def quotes_rebuilt(run_date, issue_id, why: list[str]) -> None:
    """An episode is out whose quotes were rebuilt from the cards: the words are
    the cards', under the authors' names, but a quote was dropped, added or
    moved, so it isn't quite what was written. Worth a listen."""
    record(
        f"quotes-{issue_id}", f"audio: {run_date}'s quotes were rebuilt from the cards",
        f"The {run_date} episode is published, but the script writer's repair reply had a quote missing, doubled, in "
        "the wrong place or with another card's words, so the quotes were rebuilt from the cards. Each is the card's own words after its "
        "author's name. Please listen to the quick takes. What was wrong:\n" + "\n".join(f"- {w}" for w in why))


async def corrections_not_read() -> None:
    """A published episode doesn't include a correction its edition shows, and
    its rebuilds are used up: it says what the edition no longer does. Once per
    correction."""
    async with session_scope() as session:
        rows = (await session.execute(
            select(AudioEpisode.issue_id, AudioEpisode.corrections_seen, Issue.run_date, Issue.corrections)
            .join(Issue, AudioEpisode.issue_id == Issue.id)
            .where(*visible_conditions(), AudioEpisode.audio_file.is_not(None),
                   AudioEpisode.builds > config.AUDIO_MAX_REBUILDS, Issue.corrections.is_not(None))
        )).all()
    for row in rows:
        shown = len(issue_corrections(row))
        unread = shown - (row.corrections_seen or 0)
        if unread > 0:
            record(
                f"cap-{row.issue_id}-{shown}", f"audio: {row.run_date} has corrections its episode doesn't read",
                f"The {row.run_date} edition has {unread} correction(s) its podcast episode doesn't include, and the "
                f"limit of {config.AUDIO_MAX_REBUILDS} rebuilds is used up. To rebuild it anyway: "
                f"`scripts/run_audio.py --date {row.run_date} --force`.")


async def timer_looks_dead(now: datetime | None = None) -> None:
    """Called by the daily run, not the tick: a timer that has stopped can't say
    so. The newest edition that should have an episode, and was sent long enough
    ago, has no row at all (one that gave up has), and no tick has looked since
    it was sent (one that fails before it can build, with no ffmpeg say, mails by
    itself). Once, until a tick runs. In production only: staging's timer is off."""
    now = now or datetime.now(timezone.utc)
    if not (config.IS_PRODUCTION and config.audio_enabled()):
        return
    async with session_scope() as session:
        if not await in_use(session):
            return
        rows = (await session.execute(
            select(Issue).outerjoin(AudioEpisode, AudioEpisode.issue_id == Issue.id)
            .where(*visible_conditions(), Issue.sent_at.is_not(None), AudioEpisode.id.is_(None),
                   Issue.sent_at < now - timedelta(hours=config.AUDIO_TIMER_DEAD_HOURS),
                   Issue.sent_at >= now - timedelta(days=config.AUDIO_LOOKBACK_DAYS))
            .order_by(Issue.sent_at.desc())
        )).scalars().all()
        owed = next(((i.run_date, to_utc(i.sent_at)) for i in rows
                     if i.item_count or _issue_quick_takes(i)), None)
    last = _last_tick()
    if owed and not (last and last > owed[1]):
        run_date, sent_at = owed
        record(
            TIMER, f"audio: no episode tick has run for {run_date}",
            f"The {run_date} edition was sent at {sent_at.isoformat(timespec='minutes')} and "
            "nothing has tried to build its episode. Is ainews-audio.timer running? "
            "`systemctl status ainews-audio.timer`; a tick now: `systemctl start ainews-audio.service`.")
    await send_pending(TIMER)
