"""The shapes passed between the audio stages.

``Digest`` is one edition as the audio reads it: every piece carries a ``ref``
(``s1``, ``r1``, ``q1``, ``m1``, ``c1``, ``cq1``, ``v1``, ``k1``) that the
script, the chapters and the show notes key on. ``Script`` is what the writer
returns. The prompt and the validator both assume these field names.

A section added to the digest must be added here, to ``Digest.refs``, to the
script prompt's Structure list (``prompts.AUDIO_SCRIPT_SYSTEM_PROMPT``) and to
the show notes (``assemble.show_notes``), or the audio skips it without a word.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Said in every episode's outro, word for word: the script prompt asks for it
# and the validator checks it (a build that can't say it fails). It opens with
# the site's line, digest.AI_CAVEAT, word for word (the maintainer's ask,
# 2026-11-25: "Let's have the podcast version say the new line too"),
# then says the voices are synthetic (Apple's guideline 1.11, docs/audio.md).
# tests/test_audio.py fails if AI_CAVEAT changes without it: what the voice
# says is a listen (ai_news/CLAUDE.md).
SPOKEN_DISCLOSURE = ("Integuide AI News is assembled and edited by AI. "
                     "The voices you've heard are synthetic.")


class Link(BaseModel):
    text: str
    url: str


class Story(BaseModel):
    """A news story, or an "In case you missed it" entry."""

    ref: str
    title: str
    url: str
    recommended: bool = False
    first_published: str | None = None
    blurb: str
    source: str
    links: list[Link] = Field(default_factory=list)


class Release(BaseModel):
    ref: str
    name: str
    url: str
    kind: str
    note: str
    thread_url: str | None = None


class QuickTake(BaseModel):
    ref: str
    quote: str
    source: str
    handle: str | None = None
    author: str | None = None
    platform: str | None = None
    url: str
    note: str
    links: list[Link] = Field(default_factory=list)


class CheckinItem(BaseModel):
    ref: str
    title: str
    url: str
    since: str | None = None
    links: list[Link] = Field(default_factory=list)


class Checkin(BaseModel):
    """One retrospective section ("30 Days On", "Six Months On")."""

    label: str
    edition_date: str | None = None
    archive_url: str | None = None
    significant: list[CheckinItem] = Field(default_factory=list)
    quiet: list[CheckinItem] = Field(default_factory=list)


class Vibes(BaseModel):
    ref: str = "v1"
    title: str = "Claude's Vibes"
    paragraphs: list[str]
    links: list[Link] = Field(default_factory=list)


class Correction(BaseModel):
    """A correction made after the send: the dated line readers are shown."""

    ref: str
    text: str


class Digest(BaseModel):
    id: str
    date: str
    published: str
    title: str
    archive_url: str
    stories: list[Story]
    releases: list[Release] = Field(default_factory=list)
    quick_takes: list[QuickTake] = Field(default_factory=list)
    icymi: list[Story] = Field(default_factory=list)
    checkins: list[Checkin] = Field(default_factory=list)
    vibes: Vibes | None = None
    corrections: list[Correction] = Field(default_factory=list)

    def checkin_items(self) -> list[CheckinItem]:
        return [ci for c in self.checkins for ci in (*c.significant, *c.quiet)]

    def refs(self) -> dict[str, tuple[str, str]]:
        """Every chapter-able ref -> (chapter title, source url; "" for none)."""
        out: dict[str, tuple[str, str]] = {}
        for s in self.stories + self.icymi:
            out[s.ref] = (s.title, s.url)
        for r in self.releases:
            out[r.ref] = (f"Release: {r.name}", r.url)
        for q in self.quick_takes:
            who = q.author or (f"@{q.handle}" if q.handle else q.source)
            out[q.ref] = (f"Quick take: {who}", q.url)
        for c in self.checkins:
            for ci in (*c.significant, *c.quiet):
                out[ci.ref] = (f"{c.label}: {ci.title}", ci.url)
        if self.vibes:
            out[self.vibes.ref] = (self.vibes.title, self.archive_url)
        for k in self.corrections:
            out[k.ref] = ("Correction", self.archive_url)
        return out


Role = Literal["narrator", "quote", "essay"]
Section = Literal[
    "intro", "stories", "releases", "quick_takes", "icymi", "checkin", "vibes",
    "corrections", "outro",
]
Speaker = Literal["male", "female", "unknown", "n/a"]


class Segment(BaseModel):
    role: Role
    section: Section
    text: str
    ref: str | None = None
    # On a quote: which pool of voices reads it. Never shown to anyone.
    speaker: Speaker = "unknown"


class Script(BaseModel):
    digest_id: str
    episode_title: str
    segments: list[Segment]

    def char_count(self) -> int:
        return sum(len(s.text) for s in self.segments)
