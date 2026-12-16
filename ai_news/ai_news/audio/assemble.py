"""Join the rendered segments into one MP3 with chapters, and write the show notes.

Needs ``ffmpeg`` and ``ffprobe`` on PATH (``apt install ffmpeg``: DEPLOY.md
Part 1; a tick with an episode to build fails without them, before it claims
or buys anything).

The pauses, the loudness target and the MP3 settings below are the reader's,
chosen by ear: 0.45 s inside a section, 0.6 s either side of a change of
voice, 1.2 s between sections, one pass of ``loudnorm`` to -16 LUFS (the
podcast convention), 128k mono. Chapters are written twice, as ID3 CHAP/CTOC
frames in the file (Apple Podcasts, Overcast) and as Podcasting 2.0 JSON
(Pocket Casts, Podcast Addict), because each app reads only one kind.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import wave
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from mutagen.id3 import (
    APIC,
    CHAP,
    COMM,
    CTOC,
    ID3,
    TALB,
    TDRC,
    TIT2,
    TPE1,
    WXXX,
    CTOCFlags,
)

from ai_news.audio.models import Digest, Script
from ai_news.digest import AI_CAVEAT
from ai_news.digest import _item_host

RATE = 44100
GAP_SAME_SECTION = 0.45
GAP_NEW_SECTION = 1.2
GAP_AROUND_QUOTE = 0.6
TAIL_SILENCE = 1.0
LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=11"
SHOW_NAME = "Integuide AI News"
COVER = Path(__file__).with_name("assets") / "cover.jpg"


class AssemblyError(RuntimeError):
    """ffmpeg could not build the episode; the build is retried on a later tick."""


@dataclass
class Chapter:
    start: float
    title: str
    url: str | None
    # The piece it marks ("s1", "q2", …); None for the intro and the sign-off.
    ref: str | None = None


def require_ffmpeg() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise AssemblyError(
            f"{' and '.join(missing)} not found on PATH: install ffmpeg "
            "(apt-get install ffmpeg) before building audio"
        )


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise AssemblyError(
            f"{cmd[0]} failed (exit {exc.returncode}): {(exc.stderr or '').strip()[-300:]}"
        ) from exc


def _decode(src: Path, dst: Path) -> None:
    # "-f mp3": every backend returns MP3, so ffmpeg is told the format
    # rather than left to guess it from bytes another service produced.
    _run(["ffmpeg", "-v", "error", "-y", "-f", "mp3", "-i", str(src), "-ac", "1",
          "-ar", str(RATE), "-c:a", "pcm_s16le", str(dst)])


def _gap(prev_seg, seg) -> float:
    if prev_seg is None:
        return 0.0
    if prev_seg.section != seg.section:
        return GAP_NEW_SECTION
    if "quote" in (prev_seg.role, seg.role) or prev_seg.role != seg.role:
        return GAP_AROUND_QUOTE
    return GAP_SAME_SECTION


def chapter_title(seg, digest: Digest, refs: dict) -> tuple[str, str | None]:
    if seg.section == "intro":
        return "Intro and headlines", digest.archive_url
    if seg.section == "outro":
        return "Sign-off", digest.archive_url
    title, url = refs[seg.ref]
    return title, url or None


def join(script: Script, digest: Digest, seg_dir: Path, manifest: list[dict], out: Path,
         *, cover: Path | None = COVER) -> tuple[list[Chapter], float]:
    """``seg_dir``'s segments -> the tagged MP3 at ``out``. Returns the
    chapters (one per ref, at its first segment) and the duration in seconds."""
    work = out.parent / f"{out.stem}.work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    try:
        refs = digest.refs()
        chapters: list[Chapter] = []
        seen: set[str] = set()
        t = 0.0
        raw = work / "joined.wav"
        with wave.open(str(raw), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            prev = None
            for seg, m in zip(script.segments, manifest, strict=True):
                frames = int(_gap(prev, seg) * RATE)
                if frames:
                    w.writeframes(b"\x00\x00" * frames)
                    t += frames / RATE
                # The intro and the sign-off are their own chapters whatever
                # ref the writer put on them: filed under a story's ref, the
                # intro would take that story's chapter.
                framing = seg.section in ("intro", "outro")
                key = seg.section if framing else (seg.ref or seg.section)
                if key not in seen:
                    seen.add(key)
                    title, url = chapter_title(seg, digest, refs)
                    chapters.append(Chapter(round(t, 3), title, url,
                                            None if framing else seg.ref))
                pcm = work / f"{m['index']:03d}.wav"
                _decode(seg_dir / m["file"], pcm)
                with wave.open(str(pcm), "rb") as r:
                    n = r.getnframes()
                    w.writeframes(r.readframes(n))
                pcm.unlink()
                t += n / RATE
                prev = seg
            w.writeframes(b"\x00\x00" * int(TAIL_SILENCE * RATE))
        _run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", LOUDNORM,
              "-ar", str(RATE), "-ac", "1", "-c:a", "libmp3lame", "-b:a", "128k",
              "-write_xing", "1", str(out)])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    duration = probe_duration(out)
    tag(out, script, digest, chapters, duration, cover)
    return chapters, duration


def probe_duration(path: Path) -> float:
    r = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json",
              str(path)])
    return float(json.loads(r.stdout)["format"]["duration"])


def tag(mp3: Path, script: Script, digest: Digest, chapters: list[Chapter],
        duration: float, cover: Path | None) -> None:
    tags = ID3()
    tags.add(TIT2(encoding=3, text=script.episode_title))
    tags.add(TPE1(encoding=3, text=SHOW_NAME))
    tags.add(TALB(encoding=3, text=SHOW_NAME))
    tags.add(TDRC(encoding=3, text=digest.date))
    tags.add(COMM(encoding=3, lang="eng", desc="", text=f"The edition: {digest.archive_url}"))
    if cover and cover.exists():
        tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=cover.read_bytes()))
    ids = []
    total_ms = int(duration * 1000)
    for i, ch in enumerate(chapters):
        end = chapters[i + 1].start if i + 1 < len(chapters) else duration
        cid = f"chp{i:03d}"
        ids.append(cid)
        sub = [TIT2(encoding=3, text=ch.title[:200])]
        if ch.url:
            sub.append(WXXX(encoding=3, desc="", url=ch.url))
        tags.add(CHAP(element_id=cid, start_time=int(ch.start * 1000),
                      end_time=min(int(end * 1000), total_ms), sub_frames=sub))
    tags.add(CTOC(element_id="toc", flags=CTOCFlags.TOP_LEVEL | CTOCFlags.ORDERED,
                  child_element_ids=ids, sub_frames=[TIT2(encoding=3, text="Chapters")]))
    tags.save(str(mp3), v2_version=4)


def chapters_payload(chapters: list[dict]) -> dict:
    """Podcasting 2.0 JSON chapters (``podcast:chapters``) from the stored list."""
    items = []
    for ch in chapters:
        item = {"startTime": ch["start"], "title": ch["title"]}
        if ch.get("url"):
            item["url"] = ch["url"]
        items.append(item)
    return {"version": "1.2.0", "chapters": items}


def chapters_as_dicts(chapters: list[Chapter]) -> list[dict]:
    return [asdict(c) for c in chapters]


# ---------------------------------------------------------------------------
# Show notes
# ---------------------------------------------------------------------------


def _a(url: str | None, text: str) -> str:
    """A link when the url passed the allowlist on its way in (``edition.py``
    stores "" for one that did not), else the words alone."""
    if not url:
        return html.escape(text)
    return f'<a href="{html.escape(url, quote=True)}">{html.escape(text)}</a>'


def _extra(links) -> str:
    """The links inside a story's or card's own text, by the site each opens:
    the words they sat on ("says", "welcomed") mean nothing out of the sentence."""
    if not links:
        return ""
    seen: Counter = Counter()
    shown = []
    for lk in links:
        host = _item_host(lk.url) or lk.text
        seen[host] += 1
        shown.append(_a(lk.url, host if seen[host] == 1 else f"{host} ({seen[host]})"))
    return "<br>Also: " + ", ".join(shown)


def _hms(sec: float) -> str:
    sec = int(sec)
    if sec >= 3600:
        return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}"
    return f"{sec // 60}:{sec % 60:02d}"


def _long_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%A} {d.day} {d:%B %Y}"


def show_notes(digest: Digest, chapters: list[Chapter] | None = None,
               voice_credit: str = "ElevenLabs") -> str:
    """The episode's description: every source linked, with the time its
    chapter starts. HTML, every third-party span escaped."""
    # By ref, never by title: two cards from one author share a chapter title.
    times: dict[str, float] = {}
    for ch in chapters or []:
        if ch.ref:
            times.setdefault(ch.ref, ch.start)

    def ts(ref: str) -> str:
        return f"({_hms(times[ref])}) " if ref in times else ""

    p: list[str] = [
        f"<p>{html.escape(SHOW_NAME)} for {_long_date(digest.date)}, read aloud. "
        f"{_a(digest.archive_url, 'Read this edition')}. Every source is linked "
        "below and in the chapter markers.</p>"
    ]

    def stories(title: str, items) -> None:
        if not items:
            return
        p.append(f"<p><strong>{title}</strong></p><ul>")
        for s in items:
            rec = " (Recommended)" if s.recommended else ""
            src = f". {html.escape(s.source)}" if s.source else ""
            p.append(f"<li>{ts(s.ref)}{_a(s.url, s.title)}{rec}{src}{_extra(s.links)}</li>")
        p.append("</ul>")

    stories("Top stories", digest.stories)
    if digest.releases:
        p.append("<p><strong>Notable AI releases</strong></p><ul>")
        for r in digest.releases:
            thread = f" ({_a(r.thread_url, 'thread')})" if r.thread_url else ""
            kind = f", {html.escape(r.kind)}" if r.kind else ""
            p.append(f"<li>{ts(r.ref)}{_a(r.url, r.name)}{thread}{kind}</li>")
        p.append("</ul>")
    if digest.quick_takes:
        p.append("<p><strong>Quick takes</strong></p><ul>")
        for q in digest.quick_takes:
            who = q.author or (f"@{q.handle}" if q.handle else q.source) or "View post"
            where = f" on {q.platform}" if q.platform and q.platform not in who else ""
            p.append(f"<li>{ts(q.ref)}{_a(q.url, who + where)}{_extra(q.links)}</li>")
        p.append("</ul>")
    stories("In case you missed it", digest.icymi)
    for ck in digest.checkins:
        head = _a(ck.archive_url, ck.label)
        p.append(f"<p><strong>Check in: {head}</strong></p><ul>")
        for c in ck.significant:
            p.append(f"<li>{ts(c.ref)}{_a(c.url, c.title)}{_extra(c.links)}</li>")
        for c in ck.quiet:
            p.append(f"<li>{_a(c.url, c.title)} (no significant updates)</li>")
        p.append("</ul>")
    if digest.vibes:
        p.append(f"<p><strong>{html.escape(digest.vibes.title)}</strong> "
                 f"{ts(digest.vibes.ref)}</p>")
        if digest.vibes.links:
            p.append("<ul>" + "".join(
                f"<li>{_a(lk.url, lk.text)}</li>" for lk in digest.vibes.links) + "</ul>")
    for k in digest.corrections:
        p.append(f"<p>{html.escape(k.text)}</p>")
    p.append(
        f"<p><em>{html.escape(AI_CAVEAT)} "
        f"The voices are synthetic ({html.escape(voice_credit)}).</em></p>"
    )
    return "\n".join(p)
