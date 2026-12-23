"""The audio tick: which editions are owed an episode, and the build.

Run by its own timer (``scripts/run_audio.py``; ``ainews-audio.timer``) every
minute through the morning, apart from the send: an audio failure never
touches the edition, and the email waits on audio only under the send hold
(``audio/hold.py``), for a bounded time, through a file. A held edition's
episode is built before the send and staged (``prebuild``), and published by
the ordinary build once the edition is sent (the end of this module).

An edition is owed an episode when it is publicly visible, was sent within
``AUDIO_LOOKBACK_DAYS``, and has none; or when it has one and has been
corrected since (the published audio says something the edition no longer
does). ``owed`` is the whole rule. The lifecycle is in
``docs/state-machines.md`` ("Audio episode"); the short form:

    (no row) --claim--> BUILDING --ok--> READY (audio published)
                           |  ^              |  a correction lands
                         fail |  retry       v
                           v  |          BUILDING (the old audio stays up)
                         FAILED

Four rules the lifecycle rests on:

- **One runner at a time.** Every run, the timer's or a by-hand one, holds
  ``AUDIO_DIR/build.lock`` for its whole pass (``_run_lock``); a second run
  says so and leaves. So a BUILDING row a runner finds is always a dead
  runner's, never a live one's.
- **Claim before spend.** The attempt is counted and COMMITTED before the
  script call or any speech is bought, so a crash or a kill costs an attempt,
  never an uncounted render. (A held edition's build before its send has no
  row yet: the hold's "started" file is its claim, one build per edition.)
- **A failed script is a failed build.** A script that still breaks a
  validation rule after its one repair turn is never rendered: the tick
  retries later (``AUDIO_RETRY_MINUTES``, at most ``AUDIO_MAX_ATTEMPTS``),
  then gives up and says so (the unit fails once; OnFailure emails). Only an
  outage, which ends by itself, is then tried a few more times, hours apart
  (``_outage``, ``AUDIO_SLOW_RETRIES``).
- **The published audio changes only when a build finishes.** A rebuild in
  flight, or failing, leaves the last good episode in the feed.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import shutil
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ai_news import config
from ai_news.audio import alerts, assemble, listen, tts
from ai_news.audio import hold as send_hold
from ai_news.audio.edition import spoken_edition
from ai_news.db import session_scope
from ai_news.digest import _issue_quick_takes, _ordered_items, issue_corrections
from ai_news.models import AudioEpisode, AudioEpisodeStatus, Issue, IssueStatus, LlmUsage
from ai_news.sources.base import to_utc
from ai_news.visibility import visible_conditions

logger = logging.getLogger(__name__)


# How a row's ``error`` begins when waiting may fix what failed (``_outage``).
_OUTAGE = "Outage: "


class BuildError(RuntimeError):
    """This build cannot produce an episode (our own composed text)."""


@dataclass
class TickResult:
    built: list[str] = field(default_factory=list)      # run dates published this tick
    failed: list[str] = field(default_factory=list)     # failed, and the unit doesn't
    gave_up: list[str] = field(default_factory=list)    # used up their attempts: the unit fails, once
    skipped: str = ""                                    # why the tick did nothing

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def episodes_dir() -> Path:
    return Path(config.AUDIO_DIR) / "episodes"


@contextmanager
def _run_lock():
    """Hold ``AUDIO_DIR/build.lock`` for the pass; yields False when another
    run has it. In the code, not only in the unit's ``flock``, so a by-hand
    ``run_audio.py --date … --force`` beside a tick cannot buy a second
    render of the edition the tick is building."""
    root = Path(config.AUDIO_DIR)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "build.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def owed(ep: AudioEpisode | None, n_corrections: int, now: datetime) -> str | None:
    """Why this edition should be built now ("new", "retry", "rebuild", or
    "slow": a retry after its attempts were used up), or None. ``ep`` is its episode row if it has one; ``n_corrections`` is how
    many corrections the edition shows readers.

    Asked only by a runner that holds the run lock, so a BUILDING row is a
    dead runner's claim: it is retried like a failed one."""
    if ep is None:
        return "new"
    stale = ep.audio_file is not None and n_corrections > (ep.corrections_seen or 0)
    if ep.audio_file is not None and not stale:
        return None
    if stale and n_corrections > (ep.corrections_claimed or 0):
        # A correction no build has been tried for yet: a fresh set of
        # attempts, whatever became of the last correction's.
        return "rebuild" if (ep.builds or 0) - 1 < config.AUDIO_MAX_REBUILDS else None
    # A first build or a rebuild that failed, or died mid-flight. Once the
    # attempts are used up (which emails), a few slow ones wait out an outage.
    # Anything else, a killed run included (it has no error), is left.
    tried = ep.attempts or 0
    last = to_utc(ep.last_attempt_at)
    slow = tried >= config.AUDIO_MAX_ATTEMPTS
    if slow and (tried >= config.AUDIO_MAX_ATTEMPTS + config.AUDIO_SLOW_RETRIES
                 or not (ep.error or "").startswith(_OUTAGE)):
        return None
    wait = timedelta(hours=config.AUDIO_SLOW_RETRY_HOURS) if slow else timedelta(minutes=config.AUDIO_RETRY_MINUTES)
    if last and now - last < wait:
        return None
    return "slow" if slow else "retry"


async def _candidates(session, run_date: date | None, now: datetime) -> list[tuple]:
    """``(issue id, why)`` for every edition owed a build, oldest first, and the
    slow retries after the rest: yesterday's must not go ahead of today's."""
    out: list[tuple] = []
    seen: set = set()
    # Recently sent editions (or the one day asked for) with or without a row.
    stmt = (
        select(Issue, AudioEpisode)
        .outerjoin(AudioEpisode, AudioEpisode.issue_id == Issue.id)
        .where(*visible_conditions(), Issue.sent_at.is_not(None))
        .order_by(Issue.sent_at)
    )
    if run_date is not None:
        stmt = stmt.where(Issue.run_date == run_date)
    else:
        stmt = stmt.where(
            Issue.sent_at >= now - timedelta(days=config.AUDIO_LOOKBACK_DAYS))
    for issue, ep in (await session.execute(stmt)).all():
        seen.add(issue.id)
        if not (issue.item_count or _issue_quick_takes(issue)):
            # A morning with nothing to report still sends an (empty) edition.
            # There is nothing to read aloud: no episode, and no failure.
            continue
        why = owed(ep, len(issue_corrections(issue)), now)
        if why:
            out.append((issue.id, why))
    if run_date is None:
        # Any published episode, however old, whose edition has been
        # corrected. Only the corrected editions are read (a handful), and
        # ``owed`` decides from the counts: never from timestamps, which a
        # correction landing mid-build would slip between.
        stmt = (
            select(AudioEpisode, Issue.id, Issue.corrections)
            .join(Issue, AudioEpisode.issue_id == Issue.id)
            .where(*visible_conditions(), AudioEpisode.audio_file.is_not(None),
                   Issue.corrections.is_not(None))
            .order_by(Issue.sent_at)
        )
        for ep, issue_id, corrections in (await session.execute(stmt)).all():
            if issue_id in seen:
                continue
            why = owed(ep, _n_corrections(corrections), now)
            if why:
                out.append((issue_id, why))
    return sorted(out, key=lambda c: c[1] == "slow")


def _n_corrections(corrections) -> int:
    """Reader-visible corrections in a raw ``Issue.corrections`` value."""

    class _Row:
        pass

    row = _Row()
    row.corrections = corrections
    return len(issue_corrections(row))


async def _claim(issue_id, why: str, *, force: bool) -> bool:
    """Count this attempt and commit it. False when the row moved under us."""
    now = _now()
    async with session_scope() as session:
        issue = await session.get(Issue, issue_id)
        if issue is None:
            return False
        n_corrections = len(issue_corrections(issue))
        ep = (await session.execute(
            select(AudioEpisode).where(AudioEpisode.issue_id == issue_id).with_for_update()
        )).scalar_one_or_none()
        if ep is None:
            ep = AudioEpisode(issue_id=issue_id, attempts=0, builds=0, corrections_seen=0,
                              corrections_claimed=0)
            session.add(ep)
            try:
                # The unique index on issue_id backs the run lock for a first build.
                async with session.begin_nested():
                    await session.flush()
            except IntegrityError:
                return False
        elif not force and owed(ep, n_corrections, now) != why:
            return False
        # A rebuild starts its own count; so does a forced run.
        ep.attempts = 1 if (why == "rebuild" or force) else (ep.attempts or 0) + 1
        ep.corrections_claimed = n_corrections
        ep.status = AudioEpisodeStatus.BUILDING
        ep.last_attempt_at = now
        ep.error = None
    return True


async def _ledger_speech(rendered: list, settings, engine_name: str) -> float:
    """Record what this render BOUGHT, as soon as it is bought: in its own
    transaction, whether or not the build goes on to publish. A retry finds
    these segments in the cache and buys none of them, so waiting for the
    publish would lose the spend of every build that fails after its render."""
    if engine_name != "elevenlabs":
        return 0.0
    fresh = [r for r in rendered if not r.cached]
    spent = tts.cost_usd(fresh, settings)
    if not spent:
        return 0.0
    try:
        async with session_scope() as session:
            session.add(LlmUsage(
                run_date=config.editorial_today(), stage="audio_tts",
                # "vendor/model": llm.pricing.charged_upstream leaves the row
                # alone when the Claude price table is re-derived.
                model=f"elevenlabs/{fresh[0].model_id}", batch=False,
                cost_usd=round(spent, 4),
            ))
    except Exception:  # telemetry never fails a build
        logger.exception("audio: failed to ledger $%.2f of speech (continuing)", spent)
    return spent


def _render(script, settings, work: Path):
    """Speech for every segment (blocking: runs in a worker thread).
    Returns (rendered, engine name); a failure carries what was bought before
    it on ``exc.rendered`` and the engine's name on ``exc.engine_name``."""
    engine = tts.backend(settings)
    try:
        return tts.render(script, settings, work / "segments", engine,
                          Path(config.AUDIO_DIR) / "cache"), engine.name
    except BaseException as exc:
        exc.engine_name = engine.name
        raise
    finally:
        engine.close()


def _script_key(digest) -> str:
    """What a script was written for: the edition as the writer is sent it, the
    prompts and the model. A correction, a deploy that changes a prompt or a model
    swap is another key. Not when it was sent (``Digest.published``, which no
    script, chapter or show note reads): an episode built while its send was held
    (``prebuild``) has the same key as the edition once it has gone."""
    from ai_news.llm import prompts

    parts = (prompts.format_audio_script_user_prompt(digest),
             digest.model_dump_json(exclude={"published"}),
             prompts.AUDIO_SCRIPT_SYSTEM_PROMPT, prompts.AUDIO_SCRIPT_REPAIR_PROMPT,
             config.AUDIO_SCRIPT_MODEL, config.AUDIO_SCRIPT_EFFORT)
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _saved_script(issue_id) -> Path:
    return Path(config.AUDIO_DIR) / "scripts" / f"{issue_id}.json"


def _load_script(path: Path, key: str, digest):
    """``(script, report)`` of the last attempt if it was written for this very
    edition and still passes today's checks, else ``(None, None)``: a retry then
    buys no second script and finds its speech in the cache."""
    from ai_news.audio import script as audio_script

    try:
        saved = json.loads(path.read_text())
        if saved.get("key") != key:
            return None, None
        script = audio_script.Script.model_validate(saved["script"])
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("audio: the saved script can't be used (%s: %s); writing a new one", type(exc).__name__, exc)
        return None, None
    report = audio_script.validate(script, digest, config.AUDIO_MAX_SCRIPT_CHARS)
    report.rebuilt = [str(n) for n in saved.get("rebuilt") or []]  # what its first attempt was told
    return (script, report) if report.ok else (None, None)


def _discard(path: Path) -> None:
    """Remove a saved script. A file that can't be is no reason to fail a build."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("audio: could not remove %s (continuing)", path.name)


def _save_script(path: Path, key: str, script, rebuilt: list[str]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"key": key, "script": script.model_dump(), "rebuilt": rebuilt}))
        tmp.replace(path)
    except OSError:  # a retry then writes a new script, as it did before
        logger.exception("audio: could not save the script for a retry (continuing)")
        _discard(path.with_suffix(f".{os.getpid()}.tmp"))


async def _script_for(issue_id, run_date, digest, *, fresh: bool):
    """``(script, report, reused)``: the script the last attempt wrote, if it was
    written for this very edition and still passes today's checks (a retry, or
    the build after a held send), else a new one from the writer, saved for the
    next attempt. ``fresh`` always asks the writer. Raises ``BuildError`` when
    the writer's script still fails after its repair turn."""
    from ai_news.llm.provider import get_provider
    from ai_news.llm.usage import flush_llm_usage

    saved = _saved_script(issue_id)
    if fresh:
        _discard(saved)
    key = _script_key(digest)
    script, report = (None, None) if fresh else _load_script(saved, key, digest)
    if script is not None:
        logger.info("audio %s: reusing the validated script of the last attempt, %d segments, %d chars",
                    run_date, len(script.segments), script.char_count())
        return script, report, True
    provider = get_provider()
    try:
        script, report = await provider.audio_script(digest)
    finally:
        async with session_scope() as session:
            await flush_llm_usage(session, provider)
    if script is None or not report.ok:
        raise BuildError("the script failed validation after its repair turn: "
                         + "; ".join(report.errors[:6]))
    _save_script(saved, key, script, report.rebuilt)
    logger.info("audio %s: script ok, %d segments, %d chars", run_date,
                len(script.segments), script.char_count())
    return script, report, False


def _script_at_fault(exc: Exception, reused: bool) -> bool:
    """After a failed render or assembly: is the saved script to blame, so the
    next attempt should write another? Its words were refused, or the same
    script has now failed twice (a bad cached segment, or one segment
    ElevenLabs can't speak when it spoke every other). A key or voice the check
    refused, and ElevenLabs down, busy or out of our credit, are not."""
    return isinstance(exc, tts.TTSRefused) or (
        reused and (not isinstance(exc, tts.TTSUnavailable) or getattr(exc, "alone", False)))


async def build_episode(issue_id, *, fresh: bool = False) -> str:
    """Build and publish one claimed edition's episode. Returns its run date.
    Raises (``BuildError`` or the stage's own error) with nothing published.
    ``fresh`` writes a new script even if the last attempt left one, and
    ignores an episode staged while the send was held."""
    async with session_scope() as session:
        issue = (await session.execute(
            select(Issue).where(Issue.id == issue_id, *visible_conditions())
        )).scalar_one_or_none()
        if issue is None:
            raise BuildError("the edition is no longer publicly visible")
        digest = spoken_edition(issue, await _ordered_items(session, issue))
        run_date = issue.run_date
    if not digest.stories and not digest.quick_takes:
        raise BuildError("the edition has no stories and no quick takes to read")

    saved = _saved_script(issue_id)
    script, report, reused = await _script_for(issue_id, run_date, digest, fresh=fresh)
    for w in report.warnings:
        logger.warning("audio %s: script warning: %s", run_date, w)

    staged = None if fresh else _staged(issue_id, _script_key(digest), script)
    if staged is not None:
        # Built while the send was held (prebuild), of this edition word for
        # word: publish it now, with nothing more to buy or assemble.
        logger.info("audio %s: publishing the episode built while its send was held", run_date)
        published = await _publish(issue_id, run_date, digest, script, staged)
        _discard(saved)
        _unstage(issue_id)
    else:
        settings = tts.load_settings()
        work = Path(config.AUDIO_DIR) / "work" / str(issue_id)
        work.mkdir(parents=True, exist_ok=True)
        try:
            published = await _render_and_publish(issue_id, run_date, digest, script, settings, work)
            _discard(saved)
        except Exception as exc:
            if _script_at_fault(exc, reused):
                _discard(saved)
            raise
        finally:
            # Failed or not: a retry re-reads its segments from the cache, so
            # nothing in here is worth keeping (a given-up build used to leave
            # its ~13 MB behind for good).
            shutil.rmtree(work, ignore_errors=True)
        # A staged episode of words the edition no longer has is no use now.
        _unstage(issue_id)
    if report.rebuilt:
        alerts.quotes_rebuilt(run_date, issue_id, report.rebuilt)
    return published


class _Built(NamedTuple):
    """An assembled episode, not yet served."""
    mp3: Path
    chapters: list  # of assemble.Chapter
    duration: float
    notes: str
    spent: float


async def _render_and_publish(issue_id, run_date, digest, script, settings, work: Path) -> str:
    built = await _render_and_assemble(run_date, digest, script, settings, work)
    return await _publish(issue_id, run_date, digest, script, built)


async def _render_and_assemble(run_date, digest, script, settings, work: Path) -> _Built:
    """Speech for every segment (bought or from the cache, and ledgered as it is
    bought), joined into one MP3 with chapters, under ``work``."""
    try:
        rendered, engine_name = await asyncio.to_thread(_render, script, settings, work)
    except Exception as exc:
        await _ledger_speech(getattr(exc, "rendered", []), settings,
                             getattr(exc, "engine_name", ""))
        raise
    spent = await _ledger_speech(rendered, settings, engine_name)
    mp3 = work / "episode.mp3"
    manifest = [{"index": r.index, "file": r.file} for r in rendered]
    chapters, duration = await asyncio.to_thread(
        assemble.join, script, digest, work / "segments", manifest, mp3)
    notes = assemble.show_notes(
        digest, chapters,
        voice_credit="ElevenLabs" if engine_name == "elevenlabs" else "placeholder tones")
    return _Built(mp3, chapters, duration, notes, spent)


async def _publish(issue_id, run_date, digest, script, built: _Built) -> str:
    """Move ``built`` into the served episodes and point the row at it."""
    final = None
    try:
        async with session_scope() as session:
            ep = (await session.execute(
                select(AudioEpisode).where(AudioEpisode.issue_id == issue_id).with_for_update()
            )).scalar_one()
            builds = (ep.builds or 0) + 1
            # A new name for new audio: the file is served as immutable.
            day = run_date.isoformat()
            name = f"{day}.mp3" if builds == 1 else f"{day}-r{builds}.mp3"
            episodes_dir().mkdir(parents=True, exist_ok=True)
            final = episodes_dir() / name
            built.mp3.replace(final)
            old = ep.audio_file
            ep.status = AudioEpisodeStatus.READY
            ep.error = None
            ep.builds = builds
            ep.corrections_seen = len(digest.corrections)
            ep.audio_file = name
            ep.title = script.episode_title
            ep.duration_s = round(built.duration, 2)
            ep.size_bytes = final.stat().st_size
            ep.chapters = assemble.chapters_as_dicts(built.chapters)
            ep.notes_html = built.notes
            ep.script = script.model_dump()
            ep.published_at = _now()
    except Exception:
        if final is not None:
            await _drop_unpublished(issue_id, final)
        raise
    if old and old != name:
        (episodes_dir() / old).unlink(missing_ok=True)
    logger.info("audio %s: published %s (%.1f min, %d chapters, %.1f MB, speech $%.2f)",
                run_date, name, built.duration / 60, len(built.chapters),
                final.stat().st_size / 1e6, built.spent)
    return run_date.isoformat()


# --- The send hold: an episode built before its edition is sent --------------
#
# With AUDIO_SEND_HOLD_MINUTES set, finalize holds the broadcast of a final
# edition (audio/hold.py). The tick builds that edition's episode at once and
# STAGES it (AUDIO_DIR/staged: never served, in no feed), says "ready", and
# watches for the send; build_episode then publishes the staged episode in a
# second, provided it is of the sent edition word for word (the script key, the
# script and the speech engine all match). An edition read here is IN_REVIEW,
# not yet public: it is read outside the visibility rule, but nothing of it
# reaches a listener until the ordinary build, which reads through it.


def _staged_dir() -> Path:
    return Path(config.AUDIO_DIR) / "staged"


def _script_hash(script) -> str:
    return hashlib.sha256(json.dumps(script.model_dump(), sort_keys=True).encode()).hexdigest()


def _stage(issue_id, key: str, script, built: _Built) -> None:
    folder = _staged_dir()
    folder.mkdir(parents=True, exist_ok=True)
    built.mp3.replace(folder / f"{issue_id}.mp3")
    meta = {"key": key, "script": _script_hash(script), "engine": config.AUDIO_TTS_BACKEND,
            "chapters": assemble.chapters_as_dicts(built.chapters), "duration": built.duration,
            "notes": built.notes, "spent": built.spent}
    tmp = folder / f".{issue_id}.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(folder / f"{issue_id}.json")


def _staged(issue_id, key: str, script) -> _Built | None:
    """The episode staged while this edition's send was held, if it is of exactly
    this edition, this script and this speech engine; else None."""
    folder = _staged_dir()
    try:
        meta = json.loads((folder / f"{issue_id}.json").read_text())
        mp3 = folder / f"{issue_id}.mp3"
        if (meta.get("key") != key or meta.get("script") != _script_hash(script)
                or meta.get("engine") != config.AUDIO_TTS_BACKEND or not mp3.is_file()):
            return None
        chapters = [assemble.Chapter(**c) for c in meta["chapters"]]
        # What the staging build bought, so the "published" line says what this
        # episode's speech cost: the pass that publishes buys nothing, and with
        # 0.0 here every held morning's line read "speech $0.00" (25 Nov to
        # 4 Dec 2026). The log's figure only: the ledger row was written when
        # the speech was bought, and a file without it is still a good episode.
        # Anything that isn't a plain amount (absent, junk, NaN, an infinity, a
        # negative) reads as 0.0, so the line never says "speech $nan".
        try:
            spent = float(meta.get("spent") or 0.0)
        except (TypeError, ValueError):
            spent = 0.0
        if not 0.0 <= spent < float("inf"):
            spent = 0.0
        return _Built(mp3, chapters, float(meta["duration"]), str(meta["notes"]), spent)
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001: unusable means build it the ordinary way
        logger.warning("audio: the staged episode can't be used (%s: %s); building it",
                       type(exc).__name__, exc)
        return None


def _unstage(issue_id) -> None:
    for suffix in (".mp3", ".json"):
        try:
            (_staged_dir() / f"{issue_id}{suffix}").unlink(missing_ok=True)
        except OSError:
            logger.exception("audio: could not remove a staged file (continuing)")


async def prebuild(issue_id) -> str:
    """Build the episode of an edition whose send is held for it, and stage it.
    Returns its run date. Raises with nothing staged. Spends what a build does
    (the script and the speech), which the build after the send then reuses:
    the saved script, the speech cache and the staged MP3."""
    async with session_scope() as session:
        issue = (await session.execute(
            select(Issue).where(Issue.id == issue_id, Issue.status == IssueStatus.IN_REVIEW)
        )).scalar_one_or_none()
        if issue is None:
            raise BuildError("the edition is no longer waiting to be sent")
        digest = spoken_edition(issue, await _ordered_items(session, issue))
        run_date = issue.run_date
    if not digest.stories and not digest.quick_takes:
        raise BuildError("the edition has no stories and no quick takes to read")
    assemble.require_ffmpeg()
    script, report, reused = await _script_for(issue_id, run_date, digest, fresh=False)
    for w in report.warnings:
        logger.warning("audio %s: script warning: %s", run_date, w)
    settings = tts.load_settings()
    work = Path(config.AUDIO_DIR) / "work" / str(issue_id)
    work.mkdir(parents=True, exist_ok=True)
    try:
        built = await _render_and_assemble(run_date, digest, script, settings, work)
        _stage(issue_id, _script_key(digest), script, built)
    except Exception as exc:
        if _script_at_fault(exc, reused):
            _discard(_saved_script(issue_id))
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return run_date.isoformat()


def _say(issue_id, state: str, why: str = "") -> bool:
    try:
        send_hold.mark(issue_id, state, why)
        return True
    except OSError:
        logger.exception("audio: could not tell the held send '%s' (it goes at its limit)", state)
        return False


async def _issue_status(issue_id):
    async with session_scope() as session:
        return (await session.execute(
            select(Issue.status).where(Issue.id == issue_id))).scalar_one_or_none()


async def _warm_held() -> None:
    """Build the episode of every edition whose send is held for it, oldest
    first, then wait for each to go out so its episode is published with it.
    Never raises: whatever fails, the send hears "failed" (or, if even that
    can't be written, waits out its limit) and goes."""
    for held in send_hold.waiting():
        try:
            issue_id = uuid.UUID(held.issue_id)
            status = await _issue_status(issue_id)
        except Exception:  # noqa: BLE001
            logger.exception("audio: a held send's edition could not be read (passing it over)")
            continue
        if status != IssueStatus.IN_REVIEW:
            _say(held.issue_id, send_hold.SKIPPED, f"the edition is {status}")
            continue
        # Said before anything is bought: one build per held edition, ever. If
        # it can't be said, nothing is bought (the send goes at its pick-up time).
        if not _say(held.issue_id, send_hold.STARTED):
            continue
        try:
            day = await prebuild(issue_id)
        except Exception as exc:  # noqa: BLE001: the send must not wait on it
            why = str(exc) if isinstance(exc, (BuildError, tts.TTSError, assemble.AssemblyError)) \
                else f"{type(exc).__name__}: {exc}"
            _say(held.issue_id, send_hold.FAILED, why)
            logger.warning("audio: the episode for a held send failed (%s); the email goes now "
                           "and the episode is built after it, as without a hold", why)
            continue
        _say(held.issue_id, send_hold.READY)
        logger.info("audio %s: episode staged; its held send can go", day)
        await _await_send(issue_id, held)


async def _await_send(issue_id, held) -> bool:
    """Watch for the held edition to be sent, for at most what is left of its
    hold plus 5 minutes (a broadcast takes under one), so the ordinary pass
    that follows publishes its episode seconds after the email. False if it
    wasn't sent in that time: a later tick publishes it then."""
    sleep, clock = send_hold._sleep, send_hold._clock
    budget = max(0.0, (held.until - send_hold._utcnow()).total_seconds()) + 300
    t0 = clock()
    while True:
        try:
            status = await _issue_status(issue_id)
        except Exception:  # noqa: BLE001
            logger.exception("audio: could not read a held edition's status (not waiting for it)")
            return False
        if status == IssueStatus.SENT:
            return True
        if status != IssueStatus.IN_REVIEW or clock() - t0 >= budget:
            return False
        await sleep(send_hold.POLL_S)


def _prune_staged() -> int:
    """Staged episodes of editions never sent (expired, or sent after the
    lookback), after send_hold.KEEP_DAYS."""
    cutoff = time.time() - send_hold.KEEP_DAYS * 86400
    n = 0
    try:
        for path in _staged_dir().iterdir():
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    n += 1
            except OSError:
                continue
    except OSError:
        pass
    return n


async def _drop_unpublished(issue_id, path: Path) -> None:
    """The publish step failed after its MP3 was moved into ``episodes/``.
    The row still names the old file, so nothing serves the new one: delete
    it, unless the row names it after all (a commit that landed but reported
    an error). If that read fails too, the file stays: an orphan costs disk,
    a deleted live episode costs every listener."""
    try:
        async with session_scope() as session:
            current = (await session.execute(
                select(AudioEpisode.audio_file).where(AudioEpisode.issue_id == issue_id)
            )).scalar_one_or_none()
    except Exception:
        logger.exception("audio: publish failed and the row could not be re-read; "
                         "leaving %s in place", path.name)
        return
    if current != path.name:
        path.unlink(missing_ok=True)


def _outage(exc: Exception) -> bool:
    """Whether time alone could fix it, or nothing is bought by asking again:
    ElevenLabs or the model is down, busy or out of credit, or a key or a voice
    isn't usable. A script that breaks a rule, words ElevenLabs refuses or audio
    that won't assemble would only be bought again."""
    from ai_news.llm.provider import LLMAccountError, _is_poll_transient

    return isinstance(exc, (tts.TTSUnavailable, LLMAccountError)) or _is_poll_transient(exc)


class _Failure(NamedTuple):
    day: str
    gave_up: bool  # this attempt used up the edition's: the unit fails, and emails, once
    slow: bool     # a retry after that: nothing it does fails the unit
    then: str      # what happens next, for the journal


async def _record_failure(issue_id, message: str, *, outage: bool, give_back: bool = False) -> _Failure:
    """Mark the claimed attempt failed, and say what that leaves. ``give_back``
    returns the attempt (not a slow retry's: those have to run out)."""
    async with session_scope() as session:
        ep = (await session.execute(
            select(AudioEpisode).where(AudioEpisode.issue_id == issue_id).with_for_update()
        )).scalar_one()
        issue = await session.get(Issue, issue_id)
        tried, most = ep.attempts or 0, config.AUDIO_MAX_ATTEMPTS
        extra = config.AUDIO_SLOW_RETRIES if outage else 0
        slow = tried > most
        if give_back and not slow:
            tried = max(0, tried - 1)
        gave_up = tried == most
        ep.attempts = tried
        ep.status = AudioEpisodeStatus.FAILED
        ep.error = f"{_OUTAGE if outage else ''}{message}"[:1000]
        if tried < most:
            then = f"trying again in {config.AUDIO_RETRY_MINUTES} min"
        elif tried < most + extra:
            then = f"trying again in {config.AUDIO_SLOW_RETRY_HOURS} h, {most + extra - tried} more time(s)"
        else:
            then = "that was its last attempt"
        return _Failure(issue.run_date.isoformat(), gave_up, slow, then)


async def run_tick(*, run_date: date | None = None, force: bool = False) -> TickResult:
    """One pass: build every edition that is owed an episode.

    ``run_date`` builds that day's edition whatever its age (a backfill);
    ``force`` with it rebuilds an edition that already has an episode or has
    used up its attempts."""
    result = TickResult()
    if not config.audio_enabled():
        result.skipped = "no speech key (ELEVENLABS_API_KEY) and AINEWS_AUDIO_TTS is not tone"
        if run_date is None:
            await _best_effort("missing-key", _key_check)
        return result
    alerts.over(alerts.NO_KEY)
    with _run_lock() as mine:
        if not mine:
            result.skipped = "another audio run holds the lock"
            return result
        try:
            await _run_locked(result, run_date, force)
            if run_date is None:
                await _best_effort("corrections", alerts.corrections_not_read)
        finally:
            await alerts.send_pending()
    if run_date is None:
        # Last, and outside the lock: a by-hand build never waits on it.
        await _best_effort("listening", listen.check_newest)
    return result


async def _best_effort(what: str, check) -> None:
    """A check is never an episode's problem."""
    try:
        await check()
    except Exception:
        logger.exception("audio: the %s check failed (continuing)", what)


async def _key_check() -> None:
    async with session_scope() as session:
        waiting = len(await _candidates(session, None, _now()))
        used = await alerts.in_use(session)
    if waiting and used:
        alerts.key_missing(waiting)
    await alerts.send_pending()


async def _run_locked(result: TickResult, run_date: date | None, force: bool) -> None:
    from ai_news.llm.provider import LLMAccountError

    if run_date is None:
        # First: a send is waiting on these (audio/hold.py), and the ordinary
        # pass below then publishes each episode as its email goes. A fault
        # here costs the held send its wait, never this tick's other work.
        try:
            await _warm_held()
        except Exception:  # noqa: BLE001
            logger.exception("audio: the held sends' builds failed (continuing)")
    now = _now()
    async with session_scope() as session:
        todo = await _candidates(session, run_date, now)
        if run_date is None:
            alerts.tick_ran()
        if force and run_date is not None and not todo:
            issue = (await session.execute(
                select(Issue).where(Issue.run_date == run_date, *visible_conditions())
            )).scalar_one_or_none()
            todo = [(issue.id, "rebuild")] if issue is not None else []
    if todo:
        # Checked only when an episode is owed, and before any claim: an idle
        # tick on a box without ffmpeg is quiet, and a tick with work to do
        # fails the unit (OnFailure, folded by its cooldown) without spending
        # an attempt, so it recovers by itself once ffmpeg is installed. A slow
        # retry just waits for it: that edition's failure has been reported.
        try:
            assemble.require_ffmpeg()
        except assemble.AssemblyError as exc:
            if run_date is not None or any(why != "slow" for _, why in todo):
                raise
            logger.warning("audio: the slow retries wait: %s", exc)
            todo = []
    for issue_id, why in todo:
        if not await _claim(issue_id, why, force=force):
            continue
        try:
            result.built.append(await build_episode(issue_id, fresh=force))
        except LLMAccountError as exc:
            # The account, not this edition: give the attempt back and stop.
            message = f"model account rejected the call: {exc}"
            failure = await _record_failure(issue_id, message, outage=True, give_back=True)
            if not failure.slow:
                raise
            result.failed.append(failure.day)
            logger.error("audio %s: build failed (%s); %s", failure.day, message, failure.then)
            # Slow retries sort last, so all that is left is other slow retries,
            # each a spent attempt against the same account: leave them unclaimed.
            break
        except Exception as exc:
            message = str(exc) if isinstance(
                exc, (BuildError, tts.TTSError, assemble.AssemblyError)
            ) else f"{type(exc).__name__}: {exc}"
            failure = await _record_failure(issue_id, message, outage=_outage(exc))
            (result.gave_up if failure.gave_up else result.failed).append(failure.day)
            logger.error("audio %s: build failed (%s); %s", failure.day, message, failure.then)
    pruned = await asyncio.to_thread(tts.prune_cache, Path(config.AUDIO_DIR) / "cache")
    if pruned:
        logger.info("audio: pruned %d cached segment(s)", pruned)
    if run_date is None:
        _prune_staged()
        send_hold.prune()
