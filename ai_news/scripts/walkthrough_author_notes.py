#!/usr/bin/env python
"""Walkthrough of the author thank-you notes APPROVAL reply (the outbound gate).

This is the one inbound channel that triggers mail to third parties, so the
artifact to review before trusting it is the whole path from the maintainer's
reply to the bytes on the wire:

  PART 0  the two readers and why there are two (the 2026-09-05 "Sounds good!")
  PART 1  the deterministic parser's coverage — what it reads, what it misses
  PART 2  the LLM reading: the system prompt VERBATIM + the user prompt for a
          real two-note batch (what is fenced, what is not, and why)
  PART 3  reconciliation — the full matrix of (parser reading x LLM reading)
          → what actually sends, run through the REAL branch in _apply_approval
  PART 4  edits: every wall in _checked_edit, each shown refusing or passing
  PART 5  an edited note rendered to its HTML part (_html_from_text), incl. the
          prefix-URL case the template guarantees
  PART 6  OPTIONAL live pass: the real model reading real replies, gated

Offline + deterministic by default (no network, no key, no DB): a fake reading
stands in for the model. Set WALKTHROUGH_LIVE_LLM=1 for PART 6's real calls —
that costs cents and needs ANTHROPIC_API_KEY.

Run:  python scripts/walkthrough_author_notes.py
      WALKTHROUGH_LIVE_LLM=1 python scripts/walkthrough_author_notes.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_news import config  # noqa: E402
from ai_news.llm import prompts  # noqa: E402
from ai_news.llm.provider import NoteApprovalReading, NoteEdit  # noqa: E402
from ai_news.pipeline import author_notes as an  # noqa: E402

# --- output helpers (dual-write: stdout + a timestamped file) ----------------

_output_file = None


def _write(text: str = "") -> None:
    print(text)
    if _output_file:
        _output_file.write(text + "\n")


def section(title: str) -> None:
    _write()
    _write("=" * 80)
    _write(f"  {title}")
    _write("=" * 80)
    _write()


def subsection(title: str) -> None:
    _write()
    _write("-" * 80)
    _write(f"  {title}")
    _write("-" * 80)
    _write()


def label(name: str, value: str = "") -> None:
    _write(f"  {name}: {value}" if value else f"  {name}")


_NOW = datetime(2026, 9, 5, 21, 0, tzinfo=timezone.utc)

# Two drafts shaped exactly like build_note's output — same paragraph order, the
# article link, the edition link, the quoted blurb, and the _SIGNOFF disclosure.
# The sign-off's site URL is a PREFIX of the edition URL: that is the template's
# own shape, and PART 5 is why it matters.
_SITE = "https://news.integuide.com"


def _draft(name: str, title: str, url: str) -> str:
    return "\n".join([
        f"Hi {name},",
        "",
        f'Your article "{title}" was featured in today\'s edition of the '
        "Integuide AI News digest.",
        "",
        "Your article:",
        f"  {url}",
        "",
        "The edition:",
        f"  {_SITE}/archive/9f3c",
        "",
        "It was introduced with this blurb:",
        "",
        '  "The first eval that actually measures multi-hour task coherence."',
        "",
        "Thanks for doing work worth sharing!",
        "",
        an._SIGNOFF,
        "",
        "All the best,",
        "Integuide AI News",
        _SITE,
    ])


NOTE_PAYLOAD = [
    {
        "position": 1,
        "recipient_email": "ada@example.org",
        "author_name": "Ada",
        "subject": '"A new eval for long-horizon agents" was featured in Integuide AI News',
        "body": _draft("Ada", "A new eval for long-horizon agents",
                       "https://example.org/eval-post"),
    },
    {
        "position": 2,
        "recipient_email": "ben@lab.org",
        "author_name": "Ben",
        "subject": '"Scaling laws revisited" was featured in Integuide AI News',
        "body": _draft("Ben", "Scaling laws revisited", "https://lab.org/scaling"),
    },
]


def _fake_note(payload: dict):
    """A stand-in for the AuthorNote row — the fields the approval path touches."""
    return SimpleNamespace(
        position=payload["position"],
        recipient_email=payload["recipient_email"],
        author_name=payload["author_name"],
        subject=payload["subject"],
        body=payload["body"],
        body_html=None,
    )


# --- PART 0 -----------------------------------------------------------------


def part0() -> None:
    section("PART 0 — two readers, and the reply that needed the second one")
    _write("  These notes are COLD EMAIL to strangers, so the module's failure")
    _write("  mode is silence: no reply sends nothing, and an unreadable reply")
    _write("  sends nothing. That makes a MISREAD reply cost a whole batch.")
    _write()
    _write("  On 2026-09-05 the maintainer replied \"Sounds good!\" and nothing")
    _write("  went out. The word-list regex only knew the phrasings somebody had")
    _write("  enumerated:")
    _write()
    for reply in ("Looks good", "Yes", "send all", "Sounds good!", "Sure",
                  "Fine by me", "Go for it", "Perfect, thanks"):
        got = an.parse_approval(reply, {1, 2})
        verdict = "sends 1,2" if got == {1, 2} else ("NO DECISION" if got is None else str(got))
        _write(f"    parse_approval({reply!r:20}) -> {verdict}")
    _write()
    label("the fix", "an LLM reads the reply; the parser is the FALLBACK")
    label("config", f"AUTHOR_NOTES_LLM_APPROVAL={config.AUTHOR_NOTES_LLM_APPROVAL} "
                    f"model={config.AUTHOR_NOTES_APPROVAL_MODEL}")


# --- PART 1 -----------------------------------------------------------------


def part1() -> None:
    section("PART 1 — the deterministic parser (unchanged; now the fallback)")
    _write("  Still the sole reader whenever the LLM abstains, errors, or is off.")
    _write("  Its hard-won rules are worth seeing before trusting the fallback:")
    _write()
    cases = [
        ("send all", {1, 2, 3}),
        ("1 and 3", {1, 2, 3}),
        ("1-3", {1, 2, 3}),
        ("all except 2", {1, 2, 3}),
        ("no", {1, 2, 3}),
        ("meeting at 10:30, send all", {1, 2, 3}),          # times are not positions
        ("send all 40 but don't send 12", set(range(1, 41))),
        ("no, 2 of these are wrong", {1, 2, 3}),            # ambiguous → ask again
    ]
    for reply, pending in cases:
        got = an.parse_approval(reply, pending)
        shown = "NO DECISION" if got is None else ("DECLINE ALL" if got == set()
                                                   else f"sends {sorted(got)[:6]}"
                                                   + ("…" if len(got) > 6 else ""))
        _write(f"    {reply!r:34} over {len(pending):>2} pending -> {shown}")


# --- PART 2 -----------------------------------------------------------------


def part2() -> None:
    section("PART 2 — the LLM reading: the prompts, verbatim")
    subsection("SYSTEM PROMPT (NOTE_APPROVAL_SYSTEM_PROMPT)")
    _write(prompts.NOTE_APPROVAL_SYSTEM_PROMPT)
    subsection("USER PROMPT for a 2-note batch and one real reply")
    _write(prompts.format_note_approval_user_prompt(
        "send them, but drop the blurb quote", NOTE_PAYLOAD))
    subsection("what is fenced, and what deliberately is not")
    _write("  FENCED (third-party-derived — headline, byline, the discovered")
    _write("  address, and the draft body built from them):")
    _write("    to / (author_name) / subject / body  →  <external_content>…")
    _write("  NOT FENCED (our own authenticated principal, the review-reply")
    _write("  precedent — it IS the instruction the model is reading):")
    _write("    the maintainer's reply")


# --- PART 3 -----------------------------------------------------------------


def part3() -> None:
    section("PART 3 — reconciliation matrix (parser x reading → what sends)")
    _write("  Rule: the LLM leads; the parser is the fallback for its every")
    _write("  failure; and EVERY disagreement between them resolves to no")
    _write("  decision — the one outcome that can be taken back.")
    _write()
    send_all = NoteApprovalReading("send", [1, 2], [], "send both")
    send_one = NoteApprovalReading("send", [1], [], "send note 1 only")
    send_three = NoteApprovalReading("send", [1, 2, 3], [], "send all three")
    decline = NoteApprovalReading("decline", [], [], "send none")
    unclear = NoteApprovalReading("unclear", [], [], "can't tell")
    unmet = NoteApprovalReading("unclear", [], [], "can't rewrite that",
                                edit_requested=True)
    rows = [
        ("Sounds good!",              None,      send_all,   set(), "the 2026-09-05 bug"),
        ("send all",                  {1, 2},    send_all,   set(), "both agree"),
        ("yep, not the one to Ben",   None,      send_one,   set(), "prose exclusion"),
        ("what about the third?",     None,      unclear,    set(), "model abstains too"),
        ("hold off on these",         None,      decline,    set(), "model reads a decline"),
        ("send all",                  {1, 2},    None,       set(), "model outage → parser"),
        ("Sounds good!",              None,      None,       set(), "outage on the new shape"),
        ("no, don't send these",      set(),     send_all,   set(), "CONFLICT 1 — decline word"),
        ("all except 2",              {1, 3},    send_three, {2},   "CONFLICT 2 — named exclusion"),
        ("yes, all good",             {1, 2},    decline,    set(), "CONFLICT 3 — model declines"),
        ("send them, drop the quote", {1, 2},    unmet,      set(), "CONFLICT 4 — unmet edit"),
        ("send 1 and 3",              {1, 3},    send_three, set(), "CONFLICT 5 — wider than named"),
        ("send them all, esp. 1 & 3", {1, 3},    send_three, set(), "'them' → the reading may widen"),
    ]
    _write(f"    {'reply':28} {'parser':12} {'reading':10} -> {'result':16} note")
    for reply, parser, reading, excluded, why in rows:
        decision, edits, note = an.reconcile_readings(
            parser, reading, excluded=excluded, whole_batch=an.approves_whole_batch(reply),
        )
        if decision is None:
            result = "NOTHING (ask again)"
        elif decision == set():
            result = "DECLINE ALL"
        else:
            result = f"SENDS {sorted(decision)}"
        p = "None" if parser is None else ("set()" if parser == set() else str(sorted(parser)))
        r = "None" if reading is None else reading.action
        _write(f"    {reply!r:28} {p:12} {r:10} -> {result:16} ({why})")
    _write()
    _write()
    _write("  EVERY disagreement lands on NOTHING, and that is the whole rule:")
    _write("  NOTHING leaves the batch PENDING for a fresh reply, where SENDS is")
    _write("  irreversible mail to a stranger and DECLINE ALL loses the")
    _write("  thank-yous for good (an item with any note is never re-proposed).")
    _write()
    _write("  Conflict 4 is the subtle one. Without the edit_requested flag the")
    _write("  reply falls through to the parser, which cannot see edit requests:")
    got = an.parse_approval("send them, but drop the blurb quote", {1, 2})
    _write(f"    parse_approval('send them, but drop the blurb quote') -> {got}")
    _write("  ...i.e. both notes mailed out WITH the blurb quote still in them —")
    _write("  the exact wording the maintainer asked to change (#604 review).")


# --- PART 4 -----------------------------------------------------------------


def part4() -> None:
    section("PART 4 — the walls around a rewritten note (_checked_edit)")
    _write("  Every one raises _EditRefused, and a refusal holds the WHOLE batch:")
    _write("  not the bad rewrite, and not the unedited draft the maintainer")
    _write("  asked to change. Validation runs over every edit BEFORE any is")
    _write("  applied, so note 3's refusal can't leave notes 1-2 half-rewritten.")
    _write()
    _write("  The link wall matches what a MAIL CLIENT linkifies, not what")
    _write("  carries a scheme — a bare host or a www. host autolinks too.")
    _write()
    note = _fake_note(NOTE_PAYLOAD[0])
    good = "\n".join([
        "Hi Ada,",
        "",
        'Your article "A new eval for long-horizon agents" was in today\'s '
        "Integuide AI News digest: https://example.org/eval-post",
        "",
        "Thanks for doing work worth sharing!",
        "",
        "This is an automated note, sent once — you're not on any mailing list. "
        "You can reply directly to reach the editor.",
    ])
    cases = [
        ("a genuine shortening", good),
        ("empty body", "   "),
        ("over the char cap", "automated " + "x" * config.AUTHOR_NOTES_EDIT_MAX_CHARS),
        ("HTML markup", "Hi,<br>an automated note"),
        ("a markdown code fence", "Hi, automated\n```\ncode\n```"),
        ("drops the automated disclosure", "Hi Ada,\n\nGreat piece — loved it."),
        ("invents a link", "Hi, automated. Also see https://evil.example/x"),
        ("mistypes a kept link", "Hi, automated. Read https://example.org/eval-pos"),
        ("a schemeless host", "Hi, automated. Also evil.example/x"),
        ("a www. host", "Hi, automated. Also www.evil.example/x"),
        ("an email address", "Hi, automated. Write to me@evil.example"),
        ("DROPS a link (allowed)", "Hi Ada,\n\nAn automated note. Thanks!"),
    ]
    for name, body in cases:
        try:
            subject, checked = an._checked_edit(
                note, SimpleNamespace(position=1, body=body, subject=None))
            _write(f"    {name:34} -> OK ({len(checked)} chars)")
        except an._EditRefused as exc:
            _write(f"    {name:34} -> REFUSED: {str(exc).split(': ', 1)[1][:70]}")


# --- PART 5 -----------------------------------------------------------------


def part5() -> None:
    section("PART 5 — an accepted edit → the HTML part we build ourselves")
    _write("  The model returns TEXT; the markup is ours (escape → the http(s)")
    _write("  allowlist → our tags), so a rewrite can never inject HTML and the")
    _write("  stored body_html always matches the stored body byte for byte.")
    _write()
    note = _fake_note(NOTE_PAYLOAD[0])
    revised = "\n".join([
        "Hi Ada,",
        "",
        'Your article "A new eval for long-horizon agents" was in today\'s '
        "Integuide AI News digest.",
        "",
        "Article: https://example.org/eval-post",
        f"Edition: {_SITE}/archive/9f3c",
        "",
        "This is an automated note, sent once. Reply to reach the editor.",
        "",
        f"Integuide AI News — {_SITE}",
    ])
    subject, body = an._checked_edit(
        note, SimpleNamespace(position=1, body=revised, subject=None))
    changed = an._apply_edit(note, subject, body)
    label("ack line", changed)
    subsection("stored body (what sends as text/plain)")
    _write(note.body)
    subsection("stored body_html (what sends as text/html)")
    _write(note.body_html)
    subsection("the prefix-URL case this rendering has to survive")
    _write(f"  The sign-off carries {_SITE} and the edition line carries")
    _write(f"  {_SITE}/archive/9f3c — one is a PREFIX of the other, which is the")
    _write("  template's own shape. Substituting URLs one at a time rewrites the")
    _write("  inside of the anchor just built, so _html_from_text makes ONE")
    _write("  left-to-right pass. Both anchors below must be self-contained:")
    for line in note.body_html.split("<p "):
        if "archive/9f3c" in line or "Integuide AI News &mdash;" in line or "News —" in line:
            _write("    <p " + line[:220])


# --- PART 6 -----------------------------------------------------------------


async def part6() -> None:
    section("PART 6 — OPTIONAL live pass (WALKTHROUGH_LIVE_LLM=1)")
    if os.getenv("WALKTHROUGH_LIVE_LLM") != "1":
        _write("  Skipped. Set WALKTHROUGH_LIVE_LLM=1 (and ANTHROPIC_API_KEY) to")
        _write("  read real replies with the real model — a few cents.")
        return
    if not config.has_llm():
        _write("  WALKTHROUGH_LIVE_LLM=1 but no ANTHROPIC_API_KEY — skipping.")
        return
    from ai_news.llm.provider import ClaudeProvider

    provider = ClaudeProvider(api_key=config.ANTHROPIC_API_KEY)
    label("model", provider.author_notes_approval_model)
    _write()
    for reply in ("Sounds good!", "yep but not the one to Ben, wrong person",
                  "no, hold off on these", "what happened to the third story?",
                  "send them, but drop the blurb quote",
                  "send all, and in future link the article too"):
        out = await provider.interpret_note_approval(reply, NOTE_PAYLOAD)
        if out is None:
            _write(f"    {reply!r:46} -> None (falls back to the parser)")
            continue
        _write(f"    {reply!r:46} -> {out.action} {out.positions} "
               f"{len(out.edits)} edit(s)")
        _write(f"        summary: {out.summary}")
        for edit in out.edits:
            note = _fake_note(NOTE_PAYLOAD[edit.position - 1])
            try:
                an._checked_edit(note, edit)
                _write(f"        edit #{edit.position}: passes every wall")
            except an._EditRefused as exc:
                _write(f"        edit #{edit.position}: REFUSED — {exc}")


async def run_all() -> None:
    global _output_file
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(exist_ok=True)
    stamp = _NOW.strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"walkthrough_author_notes_{stamp}.txt"
    _output_file = open(path, "w")
    try:
        _write("AUTHOR THANK-YOU NOTES — APPROVAL REPLY WALKTHROUGH")
        _write("(deterministic offline trace; the outbound gate on cold email)")
        part0()
        part1()
        part2()
        part3()
        part4()
        part5()
        await part6()
        section("DONE")
        _write(f"  Output saved to: {path}")
    finally:
        _output_file.close()


if __name__ == "__main__":
    asyncio.run(run_all())
