#!/usr/bin/env python
"""Walkthrough of the audio edition: a sent edition -> a podcast episode.

Drives the REAL code (ai_news/audio, the provider's script call, the routes
through Starlette's TestClient) over a throwaway SQLite archive and a temp
audio directory, so you can read exactly what the script writer is shown, what
it returns, what is sent to the voice engine, and what a podcast app gets:

  FLOW MAP   the stages, the branch points, which part covers which path
  PART 1     the edition as the audio reads it (every ref, every link)
  PART 2     the script call: the system prompt and the user message verbatim,
             the script that came back, its validation report; then a script
             that breaks the rules and the repair message it is sent
  PART 3     speech: the voice of every segment and exactly the text the
             engine receives (brackets gone, pronunciations applied,
             neighbours attached)
  PART 4     the episode: chapters, show notes, the MP3's own tags
  PART 5     the lifecycle, with the audio_episodes row printed after every
             step: build, idle tick, a failed script, the retry, a correction
             and its rebuild; then the feed and the files over HTTP

Offline + deterministic by default: the script is the stub's read-through and
speech is placeholder tones (needs ffmpeg). WALKTHROUGH_LIVE=1 makes PART 2
ask the real model once (it prints the cost); speech is never bought.
Output also lands in scripts/output/.

Run:  python scripts/walkthrough_audio.py
      WALKTHROUGH_LIVE=1 python scripts/walkthrough_audio.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from ai_news import config, db  # noqa: E402
from ai_news.audio import assemble, build, tts  # noqa: E402
from ai_news.audio import script as sm  # noqa: E402
from ai_news.audio.edition import spoken_edition  # noqa: E402
from ai_news.llm import prompts  # noqa: E402
from ai_news.llm import provider as provider_mod  # noqa: E402
from ai_news.models import AudioEpisode, Issue, IssueStatus, Item, ItemStatus  # noqa: E402

LIVE = os.environ.get("WALKTHROUGH_LIVE") == "1"
RUN_DATE = date(2026, 11, 20)
_output_file = None


def _write(text: str = "") -> None:
    print(text)
    if _output_file:
        _output_file.write(text + "\n")


def section(title: str) -> None:
    _write("\n" + "=" * 80 + f"\n  {title}\n" + "=" * 80 + "\n")


def subsection(title: str) -> None:
    _write("\n" + "-" * 80 + f"\n  {title}\n" + "-" * 80 + "\n")


def block(text: str, indent: str = "    ") -> None:
    for line in (text or "").splitlines() or [""]:
        _write(f"{indent}{line}")


# --- the seeded edition ---------------------------------------------------------

QUOTE = ("@some_shopper A strong lock is not enough for a corner shop [1, 2]. "
         "Thieves can still climb in at the back, or 10 billion [very small ants] "
         "can. See https://example.org/paper for the details.")


async def seed() -> None:
    async with db.session_scope() as s:
        issue = Issue(
            run_date=RUN_DATE, status=IssueStatus.SENT, item_count=2,
            subject="Digest: Monitors need alignment checks of their own",
            sent_at=datetime.now(timezone.utc) - timedelta(minutes=4),
            vibes="A filter inspects one document at a time.\n\nThe unit that matters is "
                  "the distribution.",
            releases=[{"name": "Kimi K3.1", "url": "https://example.org/kimi",
                       "kind": "open weights", "note": "tops the open-weights index",
                       "aa_score": "AA 61", "cost": "$0.40 / $2 / $8 per MTok"}],
            quick_takes=[
                {"title": "t", "url": "https://x.com/_RobWeaver/status/1", "quote": QUOTE,
                 "blurb": "His own paper painted too rosy a picture.", "author": "@_RobWeaver",
                 "author_name": "Rob Weaver"},
                {"title": "t", "url": "https://www.lesswrong.com/posts/q2", "author": "Mara Lindqvist",
                 "quote": "We study tea rounds in METR-style setups.", "blurb": ""}],
            icymi=[{"title": "An older paper", "url": "https://arxiv.org/abs/2602.01234",
                    "blurb": "Cited by today's lead.", "author": "Grace", "published": "February 2026"}],
            checkins=[{"kind": "30d", "label": "30 Days On", "target_run_date": "2026-10-21",
                       "target_issue_id": "5866b2d2-dff5-4668-9e21-7868053631a0", "items": [
                           {"title": "The appeals ruling", "url": "https://example.org/ruling",
                            "update": "On 13 October the full court was asked to rehear it.",
                            "significant": True},
                           {"title": "A quiet story", "url": "https://example.org/quiet",
                            "update": "", "significant": False}]}],
        )
        s.add(issue)
        await s.flush()
        s.add_all([
            Item(url="https://www.lesswrong.com/posts/abc", title="Monitors need alignment checks",
                 author="Felix Rowan", status=ItemStatus.INCLUDED, issue_id=issue.id, position=0,
                 recommended=True, blurb="Rowan argues monitors fail for alignment reasons, "
                 "not weakness, in 98.6% of the cases he reviewed."),
            Item(url="javascript:alert(1)", title="A story whose stored link is unsafe",
                 source_label="Example Org", status=ItemStatus.INCLUDED, issue_id=issue.id,
                 position=1, blurb="Its headline is read; its link never becomes a chapter."),
        ])


async def load():
    from ai_news.digest import _ordered_items

    async with db.session_scope() as s:
        issue = (await s.execute(select(Issue).where(Issue.run_date == RUN_DATE))).scalar_one()
        return issue.id, spoken_edition(issue, await _ordered_items(s, issue))


async def row(note: str) -> None:
    async with db.session_scope() as s:
        ep = (await s.execute(select(AudioEpisode))).scalar_one_or_none()
    if ep is None:
        _write(f"  [{note}] audio_episodes: (no row)")
        return
    _write(f"  [{note}] status={ep.status} attempts={ep.attempts} builds={ep.builds} "
           f"corrections_seen={ep.corrections_seen} audio_file={ep.audio_file} "
           f"error={(ep.error or '')[:90]!r}")


# --- the parts --------------------------------------------------------------------


def flow_map() -> None:
    section("FLOW MAP")
    block("""\
SENT edition
  └─ edition.spoken_edition ........ PART 1  (refs; URLs through the allowlist: s2's is unsafe)
      └─ provider.audio_script ..... PART 2  one call; the edition's links never shown; third-party text fenced
          ├─ validate ok ........... PART 2a
          └─ validate fails ........ PART 2b  one repair turn, then a failed build (PART 5c)
              └─ tts.render ........ PART 3  a voice per segment; no bracket reaches the engine
                  └─ assemble.join . PART 4  pauses, loudness, MP3, chapters, show notes
                      └─ audio_episodes row + /podcast.xml ... PART 5

build.run_tick decides who is built (build.owed):
  no row ................. "new"      PART 5a      published, current ... nothing   PART 5b
  failed, interval over .. "retry"    PART 5c/5d   corrected since ...... "rebuild" PART 5e""")


def part1(digest) -> None:
    section("PART 1 — the edition as the audio reads it")
    for ref, (title, url) in digest.refs().items():
        _write(f"  {ref:<4} {title[:52]:<52} {url or '(no link: failed the allowlist)'}")
    q = digest.quick_takes[0]
    _write(f"\n  q1: author={q.author!r} handle={q.handle!r} platform={q.platform!r}")
    _write(f"  release r1 passes kind={digest.releases[0].kind!r} and its note; the score and "
           "price are not passed to the writer")


async def part2(digest):
    section("PART 2 — the script call")
    subsection("system prompt (prompts.AUDIO_SCRIPT_SYSTEM_PROMPT), verbatim")
    block(prompts.AUDIO_SCRIPT_SYSTEM_PROMPT)
    subsection("user message, verbatim")
    user = prompts.format_audio_script_user_prompt(digest)
    block(user)
    links = [url for _t, url in digest.refs().values() if url]
    _write(f"\n  check: any of the edition's {len(links)} links in the user message -> "
           f"{any(u in user for u in links)}   (must be False)")
    _write(f"  note: a URL typed inside a quoted post still reaches the writer "
           f"('https://example.org/paper' in it -> {'https://example.org/paper' in user}); "
           "the prompt says to drop it, and 2b shows the validator refusing one")

    subsection(f"2a — the script ({'LIVE: ' + config.AUDIO_SCRIPT_MODEL if LIVE else 'the stub read-through'})")
    writer = provider_mod.ClaudeProvider() if LIVE else provider_mod.StubProvider()
    script, report = await writer.audio_script(digest)
    for i, seg in enumerate(script.segments):
        _write(f"  {i:>2} {seg.role:<8} {seg.section:<12} {seg.ref or '-':<4} {seg.speaker:<8} "
               f"{seg.text[:88]!r}")
    _write(f"\n  title: {script.episode_title!r}   {len(script.segments)} segments, "
           f"{script.char_count()} chars")
    _write("  validation: " + report.render().replace("\n", "\n              "))
    if LIVE:
        usage = writer.drain_usage()
        _write(f"  cost: ${sum(u['cost_usd'] for u in usage):.3f} over {len(usage)} call(s)")

    subsection("2b — a script that breaks the rules, and what the writer is told")
    bad = sm.stub_script(digest)
    bad.segments = [s for s in bad.segments if s.ref != "s1"]
    quote = next(s for s in bad.segments if s.role == "quote")
    quote.text = "A strong lock alone will not protect a corner shop."
    bad.segments[0].text = "[warmly] " + bad.segments[0].text + " More at https://example.org."
    rep = sm.validate(bad, digest)
    block(prompts.AUDIO_SCRIPT_REPAIR_PROMPT.replace("{report}", rep.render()))
    _write(f"\n  -> report.ok = {rep.ok}: after one repair turn a script like this fails the build")
    return script


class _Recording(tts.Tone):
    sent: list = []

    def synth(self, text, role_name, role, prev, nxt):
        type(self).sent.append((role_name, text, prev, nxt))
        return super().synth(text, role_name, role, prev, nxt)


def part3(script, work: Path):
    section("PART 3 — speech: what the voice engine receives")
    settings = tts.load_settings()
    _Recording.sent = []
    rendered = tts.render(script, settings, work / "segments", _Recording(), work / "cache")
    by_text = {t: (v, p, n) for v, t, p, n in _Recording.sent}
    for r, seg in zip(rendered, script.segments):
        text = tts.engine_text(seg, settings)
        voice, prev, nxt = by_text[text]
        _write(f"  {r.index:>2} voice={voice:<17} {settings.roles[voice].voice_id}  {r.chars:>4} chars")
        if seg.role == "quote" or r.index == 0:
            _write(f"       script : {seg.text[:150]!r}")
            _write(f"       engine : {text[:150]!r}")
            _write(f"       prev={prev[-40:]!r}  next={nxt[:40]!r}")
    sent = " ".join(t + p + n for _, t, p, n in _Recording.sent)
    _write(f"\n  check: '[' anywhere in what was sent -> {'[' in sent}   (must be False)")
    _write(f"  check: 'METR' reached the engine as 'meter' -> {'meter-style' in sent}")
    return rendered


def part4(script, digest, rendered, work: Path) -> None:
    section("PART 4 — the episode")
    out = work / "episode.mp3"
    manifest = [{"index": r.index, "file": r.file} for r in rendered]
    chapters, duration = assemble.join(script, digest, work / "segments", manifest, out)
    for ch in chapters:
        _write(f"  {assemble._hms(ch.start):>5}  {ch.title[:50]:<50} {ch.url or '(no link)'}")
    from mutagen.id3 import ID3

    tags = ID3(out)
    _write(f"\n  {duration:.1f} s, {out.stat().st_size} bytes; ID3: title={tags['TIT2'].text[0]!r} "
           f"artist={tags['TPE1'].text[0]!r} chapters={len(tags.getall('CHAP'))} "
           f"cover={'yes' if tags.getall('APIC') else 'NO'}")
    subsection("show notes (the episode's description in a podcast app)")
    block(assemble.show_notes(digest, chapters, voice_credit="placeholder tones"))


class _BadScripts(provider_mod.StubProvider):
    async def audio_script(self, digest):
        script = sm.stub_script(digest)
        script.segments = [s for s in script.segments if s.ref != "s1"]
        return script, sm.validate(script, digest)


async def _age() -> None:
    async with db.session_scope() as s:
        ep = (await s.execute(select(AudioEpisode))).scalar_one()
        ep.last_attempt_at = datetime.now(timezone.utc) - timedelta(hours=1)


async def part5(issue_id) -> None:
    section("PART 5 — the lifecycle (ai_news/audio/build.py)")
    await row("before")
    subsection("5c first — a writer whose script fails validation: nothing is rendered")
    provider_mod._provider = _BadScripts()
    _write(f"  tick -> {(await build.run_tick()).as_dict()}")
    await row("failed")
    _write(f"  tick (inside the retry interval) -> {(await build.run_tick()).as_dict()}")
    subsection("5d/5a — the interval passes, the writer is fixed: the retry builds it")
    await _age()
    provider_mod._provider = provider_mod.StubProvider()
    _write(f"  tick -> {(await build.run_tick()).as_dict()}")
    await row("published")
    subsection("5b — the next tick has nothing to do")
    _write(f"  tick -> {(await build.run_tick()).as_dict()}")
    subsection("5e — a correction lands on the sent edition: the episode is rebuilt")
    async with db.session_scope() as s:
        issue = await s.get(Issue, issue_id)
        issue.corrections = [{"at": "x", "date": "2026-11-21",
                              "note": "An earlier version gave the wrong percentage."}]
    _write(f"  tick -> {(await build.run_tick()).as_dict()}")
    await row("rebuilt")
    async with db.session_scope() as s:
        ep = (await s.execute(select(AudioEpisode))).scalar_one()
    spoken = [seg["text"] for seg in ep.script["segments"] if seg["section"] == "corrections"]
    _write(f"  spoken correction: {spoken}")
    _write(f"  files on disk: {sorted(p.name for p in build.episodes_dir().iterdir())}")


def part5_http(issue_id) -> None:
    subsection("the public surface (server/audio_routes.py), through the real app")
    from fastapi.testclient import TestClient

    from server.main import app

    with TestClient(app) as client:
        feed_xml = client.get("/podcast.xml")
        _write(f"  GET /podcast.xml -> {feed_xml.status_code} {feed_xml.headers['content-type']}")
        block(feed_xml.text)
        for path, headers in (("/audio/2026-11-20-r2.mp3", {"Range": "bytes=0-2"}),
                              ("/audio/2026-11-20.mp3", {}),
                              (f"/audio/chapters/{issue_id}.json", {}),
                              ("/audio/cover.jpg", {}), ("/audio/..%2Fwalk.db", {})):
            r = client.get(path, headers=headers, follow_redirects=False)
            extra = r.headers.get("location") or r.headers.get("content-type", "")
            _write(f"  GET {path} {headers or ''} -> {r.status_code} {extra} ({len(r.content)} bytes)")
        page = client.get(f"/archive/{issue_id}").text
        _write(f"  edition page, AUDIO_PUBLIC off: player={'<audio' in page}")
        config.AUDIO_PUBLIC = True
        page = client.get(f"/archive/{issue_id}").text
        _write(f"  edition page, AUDIO_PUBLIC on : player={'<audio' in page} "
               f"footer link={'/podcast\">Podcast' in page}")
        player = page[page.index('<div class="listen">'):]
        block(player[:player.index("</div>") + 6])
        public = client.get("/podcast.xml").text
        _write(f"  feed with AUDIO_PUBLIC on: itunes:block present -> {'itunes:block' in public}")


def run_all() -> None:
    global _output_file
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "walkthrough_audio.txt"
    with tempfile.TemporaryDirectory() as tmp, open(out_path, "w") as f:
        _output_file = f
        tmp = Path(tmp)
        config.DATABASE_URL = f"sqlite+aiosqlite:///{tmp / 'walk.db'}"
        config.AUDIO_DIR = str(tmp / "audio")
        config.AUDIO_TTS_BACKEND = "tone"
        config.AUDIO_PUBLIC = False
        config.ARCHIVE_MIN_RUN_DATE = None
        if not LIVE:
            config.ANTHROPIC_API_KEY = None
        assemble.require_ffmpeg()

        async def flows():
            db.init_db(config.DATABASE_URL)
            await db.create_all()
            await seed()
            issue_id, digest = await load()
            flow_map()
            part1(digest)
            script = await part2(digest)
            rendered = part3(script, tmp / "walk")
            part4(script, digest, rendered, tmp / "walk")
            await part5(issue_id)
            await db.dispose_db()
            return issue_id

        issue_id = asyncio.run(flows())
        provider_mod.reset_provider()
        part5_http(issue_id)
        asyncio.run(db.dispose_db())
        _output_file = None
    print(f"\nTranscript: {out_path}")


if __name__ == "__main__":
    run_all()
