"""The listening check: one model hears each published episode against its script.

``script.validate`` reads the script before it is voiced; nothing heard what the
voices made of it. A trial (docs/audio.md, "The listening check") found that an
audio-reading model does: a whispered sign-off, a quote marker read out as
"greater than", a name said two ways. So the tick, once an episode is out, sends
it with its script to ``config.AUDIO_LISTEN_MODEL`` through OpenRouter, and
measures the one fault the model can't hear, a hissing voice.

What it finds goes to the journal and to ``AUDIO_DIR/listen/<file>.json``, for
the weekly check to read and propose from. It changes nothing else:

- **It never delays an episode or its email.** It runs last in the timer's tick,
  outside the run lock, never in the hours the tick runs every minute
  (``SEND_WINDOW``) and never while a send is held. Outside those hours ticks
  are 15 minutes apart and it gives up after ``BUDGET_S``.
- **One call an episode, ever.** The record is created before the call, so a
  failure or a kill is not tried again. A rebuilt episode is a new file, and is
  heard once too.
- **A failure is a log line.** Nothing here raises, alerts or fails the unit.

A finding is a model's claim about words that may be a stranger's: it is stored
and logged as short plain text, and whoever reads it treats it as data.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import subprocess
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select

from ai_news import config
from ai_news.audio import hold as send_hold
from ai_news.audio import tts
from ai_news.audio.models import Script
from ai_news.db import session_scope
from ai_news.models import AudioEpisode, Issue
from ai_news.visibility import visible_conditions
from integuide.privacy import mask_addresses

logger = logging.getLogger(__name__)

# The hours (Sydney) in which ainews-audio.timer ticks every minute.
SEND_WINDOW = range(7, 11)
# All of it, the re-encode and the call. A stuck ffmpeg outlives the budget (its
# thread can't be cancelled) until its own limit, so the longest a tick can last
# is the two together: well inside the 15 minutes between ticks. The re-encode
# of a 26 minute episode takes about 20 seconds, and the four hiss
# measurements run one after another, so at a third of the budget each they too
# end inside that.
BUDGET_S = 300
FFMPEG_S = 100
# Only episodes this new: the ticks after a deploy hear the last two days', not
# the back catalogue.
MAX_AGE = timedelta(days=2)
KINDS = ("misread", "differs", "direction", "unclear", "sound")
MAX_FINDINGS = 20
# A voice hisses when its 6-16 kHz band is louder than this against its
# 300-3000 Hz band. Over the 59 episodes to 2026-12-23 the retired essay voice
# ran -6.5 to -8.8 dB (-10.2 in the very first), every other -12.1 or lower.
HISS_DB = -11.0
_BANDS = ("highpass=f=6000:p=2,highpass=f=6000:p=2,lowpass=f=16000:p=2",
          "highpass=f=300:p=2,highpass=f=300:p=2,lowpass=f=3000:p=2,lowpass=f=3000:p=2")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _model() -> str:
    """The model to ask, or "" for no check: it is switched off, there is no
    OpenRouter key, or the speech is placeholder tones."""
    if config.AUDIO_TTS_BACKEND != "elevenlabs":
        return ""
    return config.openrouter_live(config.AUDIO_LISTEN_MODEL)


async def check_newest() -> str | None:
    """Hear the newest published episode nobody has heard. Returns its file
    name, or None when there was nothing to do."""
    model, now = _model(), _now().astimezone(config.EDITORIAL_TZ)
    # Its end as well as its start: a long build may have come first.
    busy = any(t.hour in SEND_WINDOW for t in (now, now + timedelta(seconds=BUDGET_S + FFMPEG_S)))
    if not model or busy or send_hold.waiting():
        return None
    async with session_scope() as session:
        rows = (await session.execute(
            select(AudioEpisode.audio_file, AudioEpisode.script, AudioEpisode.chapters, Issue.run_date)
            .join(Issue, Issue.id == AudioEpisode.issue_id)
            .where(AudioEpisode.audio_file.is_not(None), AudioEpisode.script.is_not(None),
                   AudioEpisode.published_at >= _now() - MAX_AGE, *visible_conditions())
            .order_by(AudioEpisode.published_at.desc())
        )).all()
    heard = Path(config.AUDIO_DIR) / "listen"
    # Not only the newest: a rebuild of yesterday's edition can come out after
    # today's episode and before either was heard.
    row = next((r for r in rows if not (heard / f"{Path(r.audio_file).stem}.json").exists()), None)
    if row is None:
        return None
    name, script, chapters, run_date = row
    record = heard / f"{Path(name).stem}.json"
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        with open(record, "x") as f:  # the claim, before anything is bought
            json.dump({"state": "started", "at": _now().isoformat()}, f)
    except FileExistsError:
        return None
    mp3 = Path(config.AUDIO_DIR) / "episodes" / name
    hiss: dict[str, float] = {}
    try:
        async with asyncio.timeout(BUDGET_S):
            hiss = await _measure(mp3, chapters or [], run_date)
            findings = await _listen(mp3, _as_voiced(Script.model_validate(script)), model)
    except Exception as exc:  # noqa: BLE001: a check that failed costs the check
        logger.info("audio %s: the listening check failed (%s); the episode is unaffected",
                    run_date, type(exc).__name__ if not str(exc) else _plain(f"{type(exc).__name__}: {exc}", 200))
        _write(record, {"state": "failed", "at": _now().isoformat(), "hiss_db": hiss})
        return name
    _write(record, {"state": "done", "at": _now().isoformat(), "model": model,
                    "hiss_db": hiss, "findings": findings})
    levels = ", ".join(f"{who} {db:.1f} dB" for who, db in hiss.items()) or "not measured"
    logger.info("audio %s: listened to %s: %d finding(s); top band: %s", run_date, name, len(findings), levels)
    for f in findings:
        logger.info('audio %s: heard at %s, %s (%s): script "%s", voice "%s": %s',
                    run_date, f["time"], f["kind"], f["sure"], f["script"], f["heard"], f["why"])
    return name


def _as_voiced(script: Script) -> Script:
    """The script as the voices are sent it, so a mark taken out or put in words
    on purpose is not heard as a fault. Names keep their
    own spelling: how they come out is what the check is for."""
    return script.model_copy(update={"segments": [
        s.model_copy(update={"text": tts.unmarked(s)}) for s in script.segments]})


async def _measure(mp3: Path, chapters: list[dict], run_date) -> dict[str, float]:
    """The hiss, said as soon as it is known: a call that then fails doesn't
    lose it, and a measurement that fails doesn't cost the call."""
    try:
        levels = await asyncio.to_thread(_hiss, mp3, chapters)
    except Exception as exc:  # noqa: BLE001
        logger.info("audio %s: the hiss was not measured (%s)", run_date, type(exc).__name__)
        return {}
    for who, db in levels.items():
        if db > HISS_DB:
            logger.info("audio %s: heard hiss on the %s's voice (top band %.1f dB, over %.0f)",
                        run_date, who, db, HISS_DB)
    return levels


def _write(record: Path, data: dict) -> None:
    try:
        record.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    except OSError:
        logger.exception("audio: could not save what the listening check found (continuing)")


async def _listen(mp3: Path, script: Script, model: str) -> list[dict]:
    from ai_news.llm import openrouter, prompts
    from ai_news.llm.provider import _extract_json

    audio = base64.b64encode(await asyncio.to_thread(_small, mp3)).decode()
    usage: dict = {}
    try:
        res = await openrouter.chat(
            model=model, system=prompts.AUDIO_LISTEN_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompts.format_audio_listen_user_prompt(script)},
                {"type": "input_audio", "input_audio": {"data": audio, "format": "mp3"}}]}],
            effort=config.AUDIO_LISTEN_EFFORT, max_tokens=30_000, timeout=BUDGET_S, retries=0)
        usage = res.usage
    except openrouter.OpenRouterError as exc:
        usage = exc.usage
        raise
    finally:
        await _ledger(usage, model)
    if res.finish_reason not in (None, "stop"):
        raise ValueError(f"the reply did not finish ({res.finish_reason})")
    found = _extract_json(res.text, want=dict).get("findings")
    if not isinstance(found, list):
        raise ValueError("the reply holds no list of findings")
    return [_finding(f) for f in found[:MAX_FINDINGS] if isinstance(f, dict)]


def _finding(f: dict) -> dict:
    def word(key: str, allowed: tuple, other: str) -> str:
        value = str(f.get(key) or "").strip().lower()
        return value if value in allowed else other

    time = str(f.get("time") or "").strip()
    return {"time": time if re.fullmatch(r"\d{1,2}:\d\d", time, re.ASCII) else "?",
            "kind": word("kind", KINDS, "other"), "sure": word("sure", ("high", "medium", "low"), "unsaid"),
            "script": _plain(f.get("script"), 120), "heard": _plain(f.get("heard"), 120),
            "why": _plain(f.get("why"), 200)}


def _plain(value, limit: int) -> str:
    """One short line: no control or invisible character, no address, and only
    single quotes, so a value can't end the quotes the log line puts round it."""
    text = "".join(" " if c.isspace() else c for c in str(value or "")
                   if c.isspace() or not unicodedata.category(c).startswith("C"))
    text = mask_addresses(" ".join(text.split())).replace('"', "'")
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


async def _ledger(usage: dict, model: str) -> None:
    """The call's cost in ``llm_usage`` (stage ``audio_listen``), whatever became of its answer."""
    if not usage:
        return
    from ai_news.llm import openrouter, pricing
    from ai_news.models import LlmUsage

    counts, cost, today = openrouter.usage_counts(usage), usage.get("cost"), config.editorial_today()
    if not isinstance(cost, (int, float)):
        cost = pricing.compute_cost_usd(model, batch=False, on=today, **counts)
    try:
        async with session_scope() as session:
            session.add(LlmUsage(run_date=today, stage="audio_listen", model=model, batch=False,
                                 cost_usd=float(cost), **counts))
    except Exception:  # telemetry never fails the check
        logger.exception("audio: failed to ledger the listening check (continuing)")


# --- ffmpeg -------------------------------------------------------------------------


def _ffmpeg(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["ffmpeg", "-nostdin", "-nostats", *args],
                          capture_output=True, check=True, timeout=FFMPEG_S)


def _small(mp3: Path) -> bytes:
    """The episode at half the size, with no tags or cover: 20 minutes is 10 MB
    to send, not 20, and speech loses nothing the model hears."""
    return _ffmpeg("-v", "error", "-i", str(mp3), "-map", "0:a", "-map_metadata", "-1", "-map_chapters", "-1",
                   "-ac", "1", "-ar", "32000", "-b:a", "64k", "-f", "mp3", "-").stdout


def _hiss(mp3: Path, chapters: list[dict]) -> dict[str, float]:
    """How loud the top band is against the speech band, in dB, for the two
    voices heard every day: the narrator (the first minute) and the essay (its
    chapter). A quote's voice is left out: one of them is bright without hiss."""
    spans = {"narrator": (0.0, 60.0)}
    starts = sorted(float(c["start"]) for c in chapters)
    essay = next((float(c["start"]) for c in chapters if c.get("title") == "Claude's Vibes"), None)
    if essay is not None:
        spans["essay"] = (essay, next((s for s in starts if s > essay), essay + 60))
    out = {}
    for who, (a, b) in spans.items():
        top, speech = (_level(mp3, a, b, band) for band in _BANDS)
        if top is not None and speech is not None:
            out[who] = round(top - speech, 1)
    return out


def _level(mp3: Path, start: float, end: float, band: str) -> float | None:
    said = _ffmpeg("-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", str(mp3), "-map", "0:a",
                   "-af", f"{band},volumedetect", "-f", "null", "-").stderr.decode(errors="replace")
    m = re.search(r"mean_volume: (-?\d+(?:\.\d+)?) dB", said)
    return float(m.group(1)) if m else None
