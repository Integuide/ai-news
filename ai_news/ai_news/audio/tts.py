"""Speech: a voice for every script segment, rendered once and cached.

Backends:
- ``ElevenLabs``: the real thing (``config.ELEVENLABS_API_KEY``).
- ``Tone``: short sine tones sized to the text, for tests and a keyless dev
  run (needs only ffmpeg).

Three rules a listener's ears taught the reader who built this (do not relax
one without listening to the result; docs/audio.md, "Lessons"):

- **No square bracket ever reaches the engine.** ``eleven_v4`` performs
  bracketed text as a stage direction ("[wry]" once came out as a whisper).
  Narration loses bracketed text; a quote drops footnote markers and keeps an
  editorial insertion's words (``unmarked``, which also drops or spells out the
  other marks the engine is known to say wrongly).
- **Each request carries its neighbours** (``previous_text`` / ``next_text``,
  300 chars each way), so intonation flows across the cuts.
- **Never more requests at once than the plan allows** (``concurrency`` in
  voices.toml): the surplus are 429s.

Synchronous on purpose (httpx.Client in a small thread pool): the caller runs
``render`` in a worker thread (``build.build_episode``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from ai_news import config
from ai_news.audio.models import Script, Segment
from ai_news.audio.script import no_brackets, strip_tags, unbracket

logger = logging.getLogger(__name__)

API = "https://api.elevenlabs.io/v1"
VOICES_FILE = Path(__file__).with_name("voices.toml")
# How much of each neighbouring segment rides along for prosody.
CONTEXT_CHARS = 300


class TTSError(RuntimeError):
    """The speech render failed; the build is retried on a later tick."""


class TTSUnavailable(TTSError):
    """Not the script's fault: the key or a voice isn't usable, or ElevenLabs is
    down, busy or out of our credit. The script and the speech bought so far are
    kept (``build.build_episode``), and waiting may fix it (``build._outage``)."""


class TTSRefused(TTSError):
    """ElevenLabs refused the words of a segment (``_WORDS_REFUSED``): the same words
    would be refused again, so a retry needs a new script. Anything else (a
    setting, a plan) is a plain ``TTSError``."""


# ElevenLabs' codes (its errors page) for a text it will not speak.
_WORDS_REFUSED = {"text_too_long", "text_too_short", "invalid_text", "empty_text"}
# ... and for a plan with no credit left.
_NO_CREDIT = {"quota_exceeded", "insufficient_credits"}


class _Stopped(Exception):
    """A queued segment that was not rendered because another one failed."""


@dataclass
class VoiceRole:
    voice_id: str
    model_id: str
    stability: float = 0.5
    similarity_boost: float = 0.75
    style: float = 0.0


@dataclass
class Settings:
    roles: dict[str, VoiceRole]
    quote_pools: dict[str, list[str]]
    output_format: str
    price_per_1k: dict[str, float]
    pronunciations: dict[str, str] = field(default_factory=dict)
    concurrency: int = 3


def load_settings(path: Path = VOICES_FILE) -> Settings:
    data = tomllib.loads(path.read_text())
    return Settings(
        roles={name: VoiceRole(**cfg) for name, cfg in data["roles"].items()},
        quote_pools={k: list(data["quotes"][k]) for k in ("male", "female", "unknown")},
        output_format=data["elevenlabs"]["output_format"],
        price_per_1k=dict(data["elevenlabs"]["price_per_1k"]),
        pronunciations=dict(data.get("pronunciations", {})),
        concurrency=int(data["elevenlabs"].get("concurrency", 3)),
    )


@dataclass
class Rendered:
    index: int
    role: str
    voice_role: str
    section: str
    ref: str | None
    chars: int
    model_id: str
    file: str
    cached: bool


def assign_voices(script: Script, settings: Settings) -> list[str]:
    """Voice role per segment.

    Quotes draw from the pool for their speaker (male, female, unknown),
    rotating within it, and never share a voice with the previous quote.
    Every segment of one quick take uses one voice.
    """
    pools = settings.quote_pools
    fallback = pools["male"] + pools["female"] + pools["unknown"]
    used: dict[str, int] = {k: 0 for k in pools}
    by_ref: dict[str, str] = {}
    prev: str | None = None
    out = []
    for i, seg in enumerate(script.segments):
        if seg.role != "quote":
            out.append(seg.role)
            continue
        key = seg.ref or f"#{i}"
        if key not in by_ref:
            kind = seg.speaker if seg.speaker in pools else "unknown"
            pool = pools[kind]
            choice = None
            for k in range(len(pool)):
                cand = pool[(used[kind] + k) % len(pool)]
                if cand != prev:
                    choice = cand
                    used[kind] += k + 1
                    break
            if choice is None:
                choice = next((v for v in fallback if v != prev), pool[0])
            by_ref[key] = choice
        prev = by_ref[key]
        out.append(prev)
    return out


def spoken(text: str, pronunciations: dict[str, str]) -> str:
    """Whole-word spoken forms ("METR" -> "meter"), for the engine only."""
    for word, say in pronunciations.items():
        text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", say, text)
    return text


# Words in quotation marks, straight or curly. An opening mark doesn't follow a
# letter or digit, so an inch mark (6"x10") opens nothing.
_QUOTED = re.compile(r'(?<!\w)"(?=\S)([^"]*?\S)"|“(?=\S)([^“”]*?\S)”')


def engine_text(seg: Segment, settings: Settings) -> str:
    """What the voice engine is sent for a segment. A quote card is already
    another voice, so only the narrator and the essay have words of someone
    else's to mark."""
    text = unmarked(seg)
    return spoken(text if seg.role == "quote" else quoted_aloud(text), settings.pronunciations)


def quoted_aloud(text: str) -> str:
    """Say "quote … end quote" round words in quotation marks, for the engine
    only: a voice says nothing for the marks, so a listener can't hear where
    the words are someone else's. A full stop, comma, colon or semicolon inside
    the closing mark goes after "end quote". Double marks only: a single one is
    an apostrophe. (The maintainer, 2026-11-22.)"""
    def say(m: re.Match) -> str:
        words = m.group(1) or m.group(2)
        core = words.rstrip(".,;:")
        if not re.search(r"\w", core):
            return m.group(0)
        tail = words[len(core):]
        pause = "" if core[-1] in "?!…" else ","
        if not pause or tail.startswith(".."):  # no full stop to move: what follows decides
            after = text[m.end():].lstrip()
            tail = "" if after[:1] in tuple(".,;:!?)—–-(") else "," if after[:1].islower() else "."
        return f"quote, {core}{pause} end quote{tail[:1]}"
    return _QUOTED.sub(say, text)


def unmarked(seg: Segment) -> str:
    """The segment's words as they are to be said, before any respelling.

    No square brackets ever reach the engine: narration loses them; quotes
    and the essay keep an editorial insertion's words. ``no_brackets`` then
    takes out whatever bracket character is left (a nested or unbalanced
    one), so the rule holds for any text, not only the shapes we expected."""
    text = strip_tags(seg.text) if seg.role == "narrator" else unbracket(seg.text)
    return no_brackets(_without_marks(_without_post_marks(text) if seg.role == "quote" else text))


# What a page shows and the engine says wrongly. Each was heard in a published
# episode or in a test of the engine (docs/audio.md, "Marks a voice misreads",
# which also lists the marks it reads well: those are left alone on purpose).
# One rule over them all: they reword a mark or add to it, and never take away
# something the voice would say, since that changes what a person said and the
# listening check, given the same words, can't notice. The one mark dropped is:
#
# "> A line", said "greater than a line". Only before a word or a year's label
# ("> 1977: ..."): before a quantity ("> 90%") it means what it says. (So does
# ">half of them", which this can't tell from a quoted line.)
_QUOTE_MARKER = re.compile(r"""^[ \t]*(?:>[ \t]*)+(?=["“‘'(*]*[^\W\d_]|\.?@\w|\d{4}:)""", re.M)
# "(2/5)" at a post's start or end, or "2/5" alone on a line, is said "two
# fifths". It numbers a thread's posts, or is a rating or a share, and "2 of 5"
# suits all three. Past 12 it is more likely a date, so it is left alone.
_N_OF_M = r"(\d{1,2})/(\d{1,2})"
_COUNTER = re.compile(rf"\A\s*\({_N_OF_M}\)(?=\s)|(?<!\^)\({_N_OF_M}\)(?=\s*\Z)|^[ \t]*{_N_OF_M}[ \t]*$", re.M)
# A line that ends on a word: the break is the only stop there, and the engine
# sometimes reads straight through it. Marks that close (quotes, brackets,
# emphasis) may follow the word. A line wrapped mid-sentence would gain a stop
# too; none of the 359 quotes to 2026-12-23 had one.
_BARE_BREAK = re.compile(r"""([^\s.,;:!?…–—"”’')*_-]["”’')*_]*)[ \t]*(?=\n\s*\S)""")
# "@Kimi_Moonshot" is said "at Kimi underscore Moonshot". The "at" is kept: it
# can be the sentence's own word ("I work @SomeLab"). Not an address.
_HANDLE = re.compile(r"(?<![\w@/])@(\w*[^\W_]\w*)")
# "<think>" is taken for markup and never said, words and all. Not "x < 5" or
# "<$1M", and not a closing tag or one that touches a word ("<b>bold</b>"),
# which are markup.
_ANGLED = re.compile(r"(?<![\w>])<(?=[^\W\d_])([^<>\n]*[^\s<>=-])>(?![\w<])")
# 16 digits or more, in threes or as one round number: from 19 the engine
# says another number.
_LONG_NUMBER = re.compile(r"(?<![\w.,])([$€£]?)([1-9]\d{0,2}(?:(?:,\d{3}){5,}|0{15,}))(?!\w|[.,]\d)")
_SCALE = ("", " thousand", " million", " billion", " trillion", " quadrillion", " quintillion", " sextillion",
          " septillion", " octillion", " nonillion", " decillion")
_CURRENCY = {"$": "dollars", "€": "euros", "£": "pounds"}


def _without_post_marks(text: str) -> str:
    """A quoted post without the marks of the page it was written on."""
    return _BARE_BREAK.sub(r"\1.", _COUNTER.sub(_n_of_m, _QUOTE_MARKER.sub("", text)))


def _n_of_m(m: re.Match) -> str:
    """"(2 of 5)" for "(2/5)". "24/7", "13/10", "9/11", "50/50" and "12/25" stay."""
    a, b = (int(g) for g in m.groups() if g)
    return m[0] if a > b or b > 12 or (a, b) == (9, 11) else m[0].replace("/", " of ")


def _without_marks(text: str) -> str:
    """Any segment's text without the marks the engine says wrongly."""
    text = _HANDLE.sub(lambda m: "@" + m[1].strip("_").replace("_", " "), text)
    text = re.sub(r"\band/or\b", "and or", _ANGLED.sub(r"\1", text))
    return _LONG_NUMBER.sub(_long_number, text)


def _long_number(m: re.Match) -> str:
    """"$1,000,000,000,000,000,000" is "1 quintillion dollars". Past the names
    people know, a round number is said by its zeros, and any other is left as it is."""
    money, digits = _CURRENCY.get(m[1]), m[2].replace(",", "")
    head = len(digits) % 3 or 3
    groups = [digits[:head], *(digits[i:i + 3] for i in range(head, len(digits), 3))]
    if len(groups) <= len(_SCALE):
        words = " ".join(f"{int(g)}{_SCALE[len(groups) - 1 - i]}" for i, g in enumerate(groups) if int(g))
        return f"{words} {money}" if money else words
    lead = digits.rstrip("0")
    if len(lead) > 3:
        return m[0]
    words = f"{lead} followed by {len(digits) - len(lead)} zeros"
    return f"{words}, in {money}" if money else words


def _key(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Backends. Each returns one segment's audio bytes.
# ---------------------------------------------------------------------------


class ElevenLabs:
    name = "elevenlabs"
    ext = "mp3"

    def __init__(self, settings: Settings, api_key: str | None = None, *, transport=None):
        key = api_key or config.ELEVENLABS_API_KEY
        if not key:
            raise TTSError("ELEVENLABS_API_KEY is not set")
        self.output_format = settings.output_format
        self.concurrency = settings.concurrency
        # ``transport``: a test's fake wire (httpx.MockTransport).
        self.client = httpx.Client(
            base_url=API, headers={"xi-api-key": key}, transport=transport,
            timeout=httpx.Timeout(180, connect=15),
        )

    def close(self) -> None:
        self.client.close()

    def cache_params(self, role_name: str, role: VoiceRole) -> tuple:
        return (role.voice_id, role.model_id, role.stability, role.similarity_boost,
                role.style, self.output_format)

    def synth(self, text: str, role_name: str, role: VoiceRole, prev: str, nxt: str) -> bytes:
        body = {
            "text": text,
            "model_id": role.model_id,
            "voice_settings": {
                "stability": role.stability,
                "similarity_boost": role.similarity_boost,
                "style": role.style,
            },
            "apply_text_normalization": "auto",
        }
        if prev:
            body["previous_text"] = prev
        if nxt:
            body["next_text"] = nxt
        url = f"/text-to-speech/{role.voice_id}"
        params = {"output_format": self.output_format}
        last, status = "no response", 0
        for attempt in range(10):
            try:
                r = self.client.post(url, params=params, json=body)
            except httpx.TransportError as e:
                last, status = f"network error: {type(e).__name__}", 0
                time.sleep(min(30, 2**attempt) + random.random())
                continue
            if r.status_code == 200 and r.content:
                return r.content
            last, status = f"HTTP {r.status_code} {r.text[:300]}", r.status_code
            if r.status_code in (429, 500, 502, 503, 504):
                # 429 is usually "too many concurrent requests": wait and retry.
                wait = _retry_after(r) or min(30, 2**attempt)
                logger.warning("ElevenLabs %d on voice %s; retrying in %ds",
                               r.status_code, role_name, wait)
                time.sleep(wait + random.random())
                continue
            code = _error_code(r)
            refused = (TTSRefused if code in _WORDS_REFUSED
                       else TTSUnavailable if code in _NO_CREDIT or r.status_code == 402 else TTSError)
            raise refused(f"ElevenLabs refused voice {role_name} ({role.voice_id}): {last}")
        down = TTSUnavailable(f"ElevenLabs: retries exhausted on voice {role_name}; last: {last}")
        down.broke = status >= 500  # it may be these words that break it (``render``)
        raise down

    def check_voice(self, role_name: str, role: VoiceRole) -> None:
        """Fail before any speech is bought when a voice id is gone."""
        try:
            r = self.client.get(f"/voices/{role.voice_id}")
        except httpx.TransportError as e:
            raise TTSUnavailable(f"ElevenLabs unreachable ({type(e).__name__})") from e
        said = verdict(r)
        if said == "key":
            raise TTSUnavailable(
                f"ElevenLabs rejected the key (HTTP {answer(r)}): it needs "
                "text-to-speech and voices-read access"
            )
        if said == "voice":
            raise TTSUnavailable(
                f"voice {role_name} ({role.voice_id}) is not available "
                f"(HTTP {answer(r)}): add it to My Voices in the ElevenLabs "
                "account, or pick a replacement in audio/voices.toml"
            )
        if said != "ok":
            raise TTSUnavailable(f"ElevenLabs could not check voice {role_name} (HTTP {answer(r)})")


def _error_code(r: httpx.Response) -> str:
    """ElevenLabs' own code for a failed request ("voice_not_found"), or "".
    Plain words only: it reaches a terminal and the alert email."""
    try:
        detail = r.json()["detail"]
        # `status` is the field `code` replaced; some errors carry both.
        code = str(detail.get("code") or detail.get("status") or "")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return ""
    return code if re.fullmatch(r"[a-z_]{1,60}", code) else ""


def answer(r: httpx.Response) -> str:
    """The status and the code: "400 voice_not_found"."""
    return f"{r.status_code} {_error_code(r)}".strip()


def verdict(r: httpx.Response) -> str:
    """What a read of a voice (``GET /voices/{id}``) says: ``ok``, or that the
    problem is the ``key``, the ``voice``, a ``busy`` ElevenLabs, or ``other``.

    A 400 is no one thing. Sent fake keys on 2026-11-22, ElevenLabs answered a
    well-formed wrong, cut-off or unprefixed one 400 ``invalid_api_key``, one in
    quotes or pasted twice 401, and one with a control character in it a bare
    400 page."""
    code = _error_code(r)
    if r.status_code == 200:
        return "ok"
    if r.status_code == 429 or r.status_code >= 500:
        return "busy"
    if code.startswith("invalid_api_key"):
        return "key"
    if code.startswith("voice_") or code == "invalid_voice_id" or r.status_code == 404:
        return "voice"
    return "key" if r.status_code in (401, 403) else "other"


def _retry_after(r: httpx.Response) -> int:
    try:
        return max(0, min(120, int(float(r.headers.get("retry-after", 0) or 0))))
    except ValueError:
        return 0


class Tone:
    """Placeholder audio: 1 s per 200 chars, a pitch per voice."""

    name = "tone"
    ext = "mp3"
    concurrency = 4

    def close(self) -> None:
        pass

    def cache_params(self, role_name: str, role: VoiceRole) -> tuple:
        return ("tone", role_name)

    def check_voice(self, role_name: str, role: VoiceRole) -> None:
        pass

    def synth(self, text: str, role_name: str, role: VoiceRole, prev: str, nxt: str) -> bytes:
        dur = max(0.3, len(text) / 200)
        freq = 220 + (sum(map(ord, role_name)) % 8) * 55
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
             f"sine=frequency={freq}:duration={dur}", "-ac", "1", "-ar", "44100",
             "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", "-"],
            check=True, capture_output=True,
        )
        return out.stdout


def backend(settings: Settings, name: str | None = None):
    name = name or config.AUDIO_TTS_BACKEND
    if name == "elevenlabs":
        return ElevenLabs(settings)
    if name == "tone":
        return Tone()
    raise TTSError(f"unknown speech backend {name!r} (AINEWS_AUDIO_TTS: elevenlabs or tone)")


# ---------------------------------------------------------------------------


def cost_usd(rendered: list[Rendered], settings: Settings) -> float:
    """What the freshly rendered segments cost (cached ones were paid for by
    the build that rendered them)."""
    return sum(
        r.chars / 1000 * settings.price_per_1k.get(r.model_id, 0.08)
        for r in rendered if not r.cached
    )


def render(script: Script, settings: Settings, out_dir: Path, engine,
           cache_dir: Path) -> list[Rendered]:
    """Render every segment into ``out_dir`` (``000.mp3`` …), in script order.

    A segment is cached by what was sent for it (voice, model, settings, its
    text and both neighbours), so re-running a build re-buys only the
    segments that changed and the ones beside them.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    voices = assign_voices(script, settings)
    segs = script.segments
    for name in sorted(set(voices)):
        engine.check_voice(name, settings.roles[name])

    # Set by the first segment that fails for good: every segment still
    # queued then returns at once instead of being bought for a dead build.
    stop = threading.Event()
    failures: list[BaseException] = []

    def one(i: int) -> Rendered:
        if stop.is_set():
            raise _Stopped()
        try:
            return _one(i)
        except BaseException as exc:
            failures.append(exc)
            stop.set()
            raise

    def _one(i: int) -> Rendered:
        seg, vr = segs[i], voices[i]
        role = settings.roles[vr]
        text = engine_text(seg, settings)
        prev = unmarked(segs[i - 1])[-CONTEXT_CHARS:] if i > 0 else ""
        nxt = unmarked(segs[i + 1])[:CONTEXT_CHARS] if i + 1 < len(segs) else ""
        key = _key(engine.name, engine.cache_params(vr, role), text, prev, nxt)
        cached_file = cache_dir / f"{key}.{engine.ext}"
        hit = cached_file.exists()
        if hit:
            os.utime(cached_file)  # the prune goes by last use, not by first render
        else:
            tmp = cached_file.with_suffix(f".{os.getpid()}.{i}.part")
            tmp.write_bytes(engine.synth(text, vr, role, prev, nxt))
            tmp.replace(cached_file)
        dest = out_dir / f"{i:03d}.{engine.ext}"
        shutil.copyfile(cached_file, dest)
        return Rendered(i, seg.role, vr, seg.section, seg.ref, len(text), role.model_id,
                        dest.name, hit)

    workers = max(1, int(getattr(engine, "concurrency", 1)))
    done: dict[int, Rendered] = {}
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(one, i) for i in range(len(segs))]
        for fut in as_completed(futures):
            r = fut.result()
            done[r.index] = r
    except BaseException as exc:
        # One segment failed for good: stop buying. The queued segments are
        # cancelled or return at once (``stop``); the few already in flight
        # finish. What was bought rides on the exception, so the caller can
        # still ledger it.
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        for fut in futures:
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                done[fut.result().index] = fut.result()
        cause = failures[0] if failures else exc
        cause.rendered = [done[i] for i in sorted(done)]
        # It answered 5xx to this segment until the retries ran out, and spoke every other.
        cause.alone = getattr(cause, "broke", False) and len(done) == len(segs) - 1
        if cause is exc:
            raise
        raise cause from None
    pool.shutdown(wait=True)
    results = [done[i] for i in range(len(segs))]
    fresh = sum(r.chars for r in results if not r.cached)
    logger.info("audio: rendered %d segment(s) on %s, %d chars bought, %d from cache",
                len(results), engine.name, fresh, sum(r.cached for r in results))
    (out_dir / "manifest.json").write_text(json.dumps([asdict(r) for r in results]))
    return results


def prune_cache(cache_dir: Path, *, older_than_days: int = 14) -> int:
    """Drop cached segments nothing has used for a while (``render`` touches
    a segment on every hit). A rebuild after a correction happens within
    days; the cache is not an archive."""
    if not cache_dir.is_dir():
        return 0
    cutoff = time.time() - older_than_days * 86400
    n = 0
    for f in cache_dir.iterdir():
        try:
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink()
                n += 1
        except OSError:
            continue
    return n
