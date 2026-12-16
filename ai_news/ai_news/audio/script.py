"""Check a spoken Script against its Digest, whoever wrote it.

``validate`` is the guard rail between the script writer and the paid speech
render: a URL or a stage direction on its way to the voice engine, a story or
card left out, an edition with no spoken AI caveat, a quote read under the
wrong name. An error stops the build (after one repair turn,
``ClaudeProvider.audio_script``); a warning is logged and the build goes on.
What a quote card says is never the writer's: ``settle_quotes`` puts the card's
own words in, and after the repair turn a quote never fails a build.

Also here: ``stub_script``, the deterministic script the suite (and
``StubProvider``) builds episodes from. It is never an episode's fallback in
production: a script the writer could not get past ``validate`` is a failed
build, retried on a later tick, not an unrewritten read-through under our name.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from difflib import SequenceMatcher

from pydantic import ValidationError

from ai_news.audio.models import SPOKEN_DISCLOSURE, Digest, QuickTake, Script, Segment

# An essay paragraph must be this much the column's own text (character
# coverage, punctuation and case folded), because the writer may replace
# phrases that only work on a page. A quote is held to its card's exact words
# (``quote_forms``).
ESSAY_MIN_COVERAGE = 0.95


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Why the quotes were rebuilt from the cards after the repair turn (build.py
    # emails about it: the episode then differs from what the writer returned).
    rebuilt: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        lines = [f"ERROR: {e}" for e in self.errors] + [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines) or "ok"


def _norm(s: str) -> str:
    """Lowercase, fold quotes and dashes, drop punctuation and citation markers."""
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\[\d+(?:,\s*\d+)*\]", " ", s)
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"(?:^|\s)@\w+", " ", s)
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def coverage(segment: str, source: str) -> float:
    """Fraction of the segment's characters found, in order, in the source."""
    a, b = _norm(segment), _norm(source)
    if not a:
        return 0.0
    if a in b:
        return 1.0
    sm = SequenceMatcher(None, a, b, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / len(a)


_LEADING_HANDLES = re.compile(r"^(?:\s*@\w+[,:]?\s+)+")
_CUT = re.compile(r"\s*(?:…|\.\.\.)\s*$")
_LEAD_IN = re.compile(r"^(?:…|\.\.\.)\s*")
_BULLET = re.compile(r"^\s*[*•–-]\s+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
# A stop followed by a new sentence or the end. Not "approx. half" or "U.S. is".
_SENTENCE_END = re.compile(r"[.!?][\"”’)]*(?=\s+\S|\s*$)")
# Words whose stop is never a sentence's, and ones whose stop may be either.
_TITLE = {"dr", "mr", "mrs", "ms", "prof", "st", "vs", "approx", "e.g", "i.e", "sen", "rep", "gov", "gen", "fig"}
_MAYBE = {"etc", "al", "inc", "ltd", "co", "corp", "u.s", "u.k", "a.m", "p.m", "jan", "feb", "mar", "apr", "jun", "jul",
          "aug", "sep", "sept", "oct", "nov", "dec"}
_LAST_WORD = re.compile(r"(?:^|[\s(\"“])([\w.]+?)\.[\"”’)]*$")


def _sentence_ends(text: str) -> tuple[list[int], list[int]]:
    """Where sentences end in ``text``: the sure ones, and the ones that may be
    an abbreviation's ("Inc.", "Nov.", an initial) or a list number's."""
    sure, maybe = [], []
    for m in _SENTENCE_END.finditer(text):
        nxt = text[m.end():].lstrip().lstrip("\"“‘«(")[:1]
        if nxt and not (nxt.isupper() or nxt.isdigit() or nxt in "#@"):
            continue  # the sentence goes on ("approx. half")
        word = _LAST_WORD.search(text[:m.end()])
        w = word.group(1).lower() if word else ""
        after = text[m.end():].lstrip()
        if w in _TITLE or (w == "no" and after[:1].isdigit()):
            continue  # "Dr. Smith", "No. 1"
        initial = len(w) == 1 and w.isalpha() and after[:1].isupper()
        listed = w.isdigit() and len(w) <= 2 and text[:m.end()].rsplit("\n", 1)[-1].strip().rstrip(".") == w
        (maybe if w in _MAYBE or initial or listed else sure).append(m.end())
    return sure, maybe


def quote_forms(quote: str) -> list[str]:
    """Every way a quote card may be read aloud, the preferred one first.

    The card's own words, less what the prompt lets the writer leave out: reply
    handles at the very start (dropped or kept: they can be the sentence's
    subject), footnote markers, URLs and spaces before punctuation; less what a
    voice would read out as a mark (list bullets, emoji, the digest's own
    leading "…"); and, where the digest cut the post with a trailing "…", the
    words after the last full sentence."""
    while (bare := _FENCE.sub("", quote)) != quote:  # a tag inside a tag
        quote = bare
    text = FOOTNOTE.sub("", _LINK.sub("", _EMOJI.sub("", quote)))
    lines = [re.sub(r"[ \t]{2,}", " ", _BULLET.sub("", ln)).strip() for ln in text.splitlines()]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    text = _LEAD_IN.sub("", re.sub(r"[ \t]+([,;:!?…]|\.(?=\s|$))", r"\1", text).strip()).strip()
    forms = []
    for start in (_LEADING_HANDLES.sub("", text), text):
        ends = [start]
        if _CUT.search(start):
            ends = [_CUT.sub("", start)]
            cut = ends[0]
            sure, maybe = _sentence_ends(cut)
            if sure:
                ends.insert(0, cut[:sure[-1]])
            if maybe and (not sure or maybe[-1] > sure[-1]):
                ends.append(cut[:maybe[-1]])  # its stop may end a sentence: allowed, not preferred
        forms += [e.strip() for e in ends if e.strip()]
    return list(dict.fromkeys(forms))


# Words that are inside many names and name nobody ("TheZvi", "Will MacAskill").
_NOT_A_NAME = {"the", "and", "for", "all", "not", "one", "new", "now", "next", "open", "with", "from", "this",
               "that", "his", "her", "was", "are", "you", "who", "has", "had", "our", "its", "they", "via", "will"}


def _words(text: str) -> set[str]:
    """The words of a name or an introduction, at three letters or more, whole and
    with a run-together one split: "NathanCalvin" and "Nathan Calvin" match, and
    "OpenAI" keeps "openai"."""
    text = text.replace("_", " ")
    split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    found = re.findall(r"[^\W\d_]{3,}", text) + re.findall(r"[^\W\d_]{3,}", split)
    return {w.casefold() for w in found} - _NOT_A_NAME


def _plain(text: str) -> str:
    """A name, or an introduction, as names are compared: case, the apostrophe's
    shape, underscores, brackets, "et al." and single initials don't count."""
    text = re.sub(r"[‘’]", "'", re.sub(r"[_@]", " ", text)).casefold()
    text = re.sub(r"\([^)]*\)|\bet al\b\.?", " ", text)
    return " ".join(re.sub(r"(?<!\w)[^\W\d_]\.?(?!\w)", " ", text).split())


def _names_author(text: str, q: QuickTake, cards: list[QuickTake]) -> bool:
    """Whether an introduction names this card's author. The first of the cards'
    authors it names in full has to be this one: "Daniel Kokotajlo on X" does not
    name Daniel Litt. An introduction that names none of them in full needs a word
    of this one's name ("Zvi" for TheZvi), or its handle whole. A card with no
    author goes by its handle, if that is more than common words ("next"), or else
    its source."""
    names = {_plain(c.author or c.handle or "") for c in cards} - {""}
    if names:
        every = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        if first := re.search(rf"(?<!\w)(?:{every})(?!\w)", _plain(text)):
            mine = _plain(q.author or q.handle or "")
            says = q.author or any(len(w) > 2 and w not in _NOT_A_NAME for w in mine.split())
            return first[0] == mine and bool(says)
    if q.author:
        who = _words(q.author) | {re.sub(r"[\W_]", "", q.handle or "").casefold()}
    else:
        who = _words(q.handle or q.source or "")
    return bool(who & _words(text))


def _announcement(q: QuickTake) -> Segment:
    """A narrator line from the card: "Mara Lindqvist on LessWrong."."""
    def said(x: str | None) -> str:
        return re.sub(r"[_@]", " ", _say(no_brackets(_say(x or "")))).strip()

    who = said(q.author) or said(q.handle) or said(q.source) or "A post"
    where = said(q.platform)
    line = _say(f"{who}{f' on {where}' if where else ''}.") or "A post."
    return Segment(role="narrator", section="quick_takes", ref=q.ref, speaker="n/a", text=line)


def _reads_as_another(text: str, ref: str, forms: dict[str, list[str]]) -> str | None:
    """The card whose words an inexact copy really is, if not its own."""
    if len(_norm(text)) < 20:
        return None
    score = {r: max((coverage(text, f) for f in fs), default=0.0) for r, fs in forms.items()}
    best = max(score, key=score.get)
    return best if best != ref and score[best] >= 0.8 and score[best] > score.get(ref, 0.0) + 0.15 else None


_REBUILT = "the quotes were rebuilt from the cards: "


def settle_quotes(script: Script, digest: Digest, *, final: bool = False) -> tuple[list[str], list[str]]:
    """Put each card's own words in its quote segment, so what is spoken is the
    card's text and never the writer's copy of it. Returns ``(notes, errors)``:
    what was corrected (logged; the episode is still right), and what is wrong
    with the quotes (the writer's repair turn).

    A quote is the card's whose introduction it follows. Its label has to say
    so, and its words must not be another card's, not even roughly: anything else
    is an error on the first reply, because the words of one person would be read
    under the introduction of another. When they agree, the writer's copy only
    chooses among the card's forms (``quote_forms``); another wording is replaced
    by the first form; and a quote whose introduction doesn't name its author is
    announced from its card, so every quote follows its own author's name. On the
    ``final`` reply a quote never fails the build: the quotes that were right stay
    where they are, the others are thrown away, and each card left out is
    announced and read from the card itself (``_rebuild_quotes``)."""
    cards = {q.ref: q for q in digest.quick_takes}
    forms = {ref: quote_forms(q.quote) for ref, q in cards.items()}
    notes: list[str] = []
    errors: list[str] = []
    flagged: set[str] = set()  # cards with an error already
    segs: list[Segment] = []
    for seg in script.segments:
        prev = segs[-1] if segs else None
        if (seg.role == "quote" and prev is not None and prev.role == "quote"
                and seg.ref and seg.ref == prev.ref):
            # Several segments in a row for one card are one quotation.
            prev.text = f"{prev.text.rstrip()} {seg.text.lstrip()}"
        else:
            segs.append(seg)
    kept: list[Segment] = []
    said: set[str] = set()
    right: set[int] = set()
    intro: str | None = None  # the card the last narrator line introduced
    intro_text = ""
    for seg in segs:
        if seg.role != "quote":
            if seg.role == "narrator":
                now = seg.ref if seg.section == "quick_takes" and seg.ref in forms else None
                intro_text = f"{intro_text} {seg.text}" if now and now == intro else seg.text
                intro = now
            kept.append(seg)
            continue
        ref = seg.ref or ""
        if ref in forms and not forms[ref]:
            notes.append(f"quick take {ref} has nothing to read aloud: its quote segment was dropped")
            continue
        norm = _norm(seg.text)
        exact = [r for r, fs in forms.items() if norm and norm in {_norm(f) for f in fs}]
        fix = None
        if ref not in forms:
            fix = f"a quote segment names no quick take (ref {seg.ref!r}): give it the ref of the card it quotes"
        elif ref in said:
            fix = f"quick take {ref} is quoted twice: quote each card once"
        elif intro != ref:
            fix = (f"the quote of quick take {ref} does not follow its own introduction: put its narrator segment "
                   f"(section quick_takes, ref {ref}) straight before its quote")
        elif exact and ref not in exact:
            fix = f"the quote labelled {ref} is {exact[0]}'s words"
        elif not exact and (other := _reads_as_another(seg.text, ref, forms)):
            fix = f"the quote labelled {ref} reads as {other}'s words"
        if fix:
            errors.append(fix)
            flagged.add(ref)
        else:
            said.add(ref)
            right.add(id(seg))
            if not _names_author(intro_text, cards[ref], digest.quick_takes):
                notes.append(f"quick take {ref}: its introduction didn't name its author; its card announces it")
                kept.append(_announcement(cards[ref]))
            same = [f for f in forms[ref] if _norm(f) == norm]
            if not same:
                notes.append(f"quick take {ref}: the quote was not the post's own words; the card's are spoken")
            starts = seg.text.lstrip().startswith("@")
            seg.text = next((f for f in same if f.startswith("@") == starts), (same or forms[ref])[0])
        kept.append(seg)
    errors += [f"quick take {ref} has no quote segment of its own"
               for ref, fs in forms.items() if fs and ref not in said and ref not in flagged]
    if final and errors:
        notes += [f"{_REBUILT}{e}" for e in errors]
        errors = []
        kept = _rebuild_quotes(kept, cards, forms, right)
    script.segments = kept
    return notes, errors


def _rebuild_quotes(segments: list[Segment], cards: dict[str, QuickTake], forms: dict[str, list[str]],
                    right: set[int]) -> list[Segment]:
    """The script with the quotes that were not right thrown away, and every card
    without one announced from the card (its author's name) and read from it,
    after the lines that introduce it, or after the quick takes if none does."""
    out = [s for s in segments if s.role != "quote" or id(s) in right]
    done = {s.ref for s in out if s.role == "quote"}
    for ref, q in cards.items():
        if not forms[ref] or ref in done:
            continue
        lines = [n for n, s in enumerate(out) if s.role == "narrator" and s.ref == ref]
        at = None
        if lines:
            at = lines[0] + 1
            while at < len(out) and out[at].role == "narrator" and out[at].ref == ref:
                at += 1
        if at is None:
            takes = [n for n, s in enumerate(out) if s.section == "quick_takes"]
            later = [n for n, s in enumerate(out) if s.section in ("icymi", "checkin", "vibes", "corrections", "outro")]
            at = takes[-1] + 1 if takes else later[0] if later else len(out)
        out[at:at] = [_announcement(q),
                      Segment(role="quote", section="quick_takes", ref=ref, speaker="unknown", text=forms[ref][0])]
    return out


NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
TAG = re.compile(r"\[([^\[\]]{1,60})\]")
# A citation mark: one to three digits ("[2025]" is a year someone wrote).
FOOTNOTE = re.compile(r"\s*\[\d{1,3}(?:\s*,\s*\d{1,3})*\]")
_URL = re.compile(r"\b(?:https?://|www\.)", re.IGNORECASE)
_LINK = re.compile(_URL.pattern + r"\S*", re.IGNORECASE)
# Our own prompt fence, which must never come back as speech.
_FENCE = re.compile(r"</?\s*external_content\s*>", re.IGNORECASE)


def audio_tags(text: str) -> list[str]:
    """Bracketed text, lower-cased: the voice engine would perform these."""
    return [m.strip().lower() for m in TAG.findall(text)]


def strip_tags(text: str) -> str:
    """Remove bracketed text entirely (narration)."""
    return re.sub(r"\s{2,}", " ", TAG.sub("", text)).strip()


def unbracket(text: str) -> str:
    """Make quoted text safe to voice: drop footnote markers like [1, 2], keep
    editorial insertions like [virtual scientists] as plain words, so nothing
    is read as a direction."""
    return TAG.sub(r"\1", FOOTNOTE.sub("", text))


def no_brackets(text: str) -> str:
    """Drop any square bracket the tag handling left behind: a nested pair
    (``[[sic]]``), an unbalanced one, an insertion over 60 characters. The
    words stay; the character the engine performs does not."""
    return re.sub(r"\s{2,}", " ", text.replace("[", "").replace("]", "")).strip()


def _numbers(s: str) -> set[str]:
    found = {n.strip(",.").lstrip("$").rstrip("%").replace(",", "") for n in NUM.findall(s)}
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in found}  # "46.0%" is "46%"


_UNITS = {"k": 10**3, "thousand": 10**3, "m": 10**6, "million": 10**6, "bn": 10**9, "b": 10**9,
          "billion": 10**9, "tn": 10**12, "t": 10**12, "trillion": 10**12}
_WITH_UNIT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s?(" + "|".join(sorted(_UNITS, key=len, reverse=True)) + r")\b", re.I)


_RANGE_UNIT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s?[–-]\s?\$?(\d[\d,]*(?:\.\d+)?)\s?("
                         + "|".join(sorted(_UNITS, key=len, reverse=True)) + r")\b", re.I)


def _in_full(s: str) -> set[tuple[str, str]]:
    """Each number said with a unit, and the same number written out: ("200", "200000") for "200K"."""
    out = set()
    s = _RANGE_UNIT.sub(r"\1\3 \2\3", s)  # "$50–60K" is 50K and 60K
    for n, unit in _WITH_UNIT.findall(s):
        value = Decimal(n.replace(",", "")) * _UNITS[unit.lower()]  # 4.1 million is exactly 4,100,000
        shown = n.replace(",", "")
        shown = shown.rstrip("0").rstrip(".") if "." in shown else shown
        out.add((shown, str(int(value)) if value == value.to_integral_value() else str(value)))
    return out


# What a listener can't be told: an id, a clock, a link's digits.
_UNPRINTED = {"id", "published", "ref"}  # (links are stripped from every string)


def _printed(value) -> str:
    """The words of the edition, as one text, without its ids, times and links."""
    if isinstance(value, dict):
        return " ".join(_printed(v) for k, v in value.items() if k not in _UNPRINTED)
    if isinstance(value, (list, tuple)):
        return " ".join(_printed(v) for v in value)
    return _LINK.sub(" ", str(value)) if value is not None else ""  # a link's digits are nobody's number


def validate(script: Script, digest: Digest, max_chars: int = 20_000) -> Report:
    rep = Report()
    refs = digest.refs()
    sources = {q.ref: q.quote for q in digest.quick_takes}
    essay = "\n".join(digest.vibes.paragraphs) if digest.vibes else ""
    edition = _printed(digest.model_dump())
    digest_numbers = _numbers(edition) | _numbers(digest.date) | {full for _, full in _in_full(edition)}
    # "$0.40" is naturally spoken as "40 cents"
    digest_numbers |= {str(int(c)) for c in re.findall(r"(?<![\d.])0\.(\d\d)(?!\d)", edition)}

    for i, seg in enumerate(script.segments):
        where = f"segment {i} ({seg.role}/{seg.section}/{seg.ref or '-'})"
        if not seg.text.strip():
            rep.errors.append(f"{where}: empty text")
        if seg.ref and seg.ref not in refs:
            rep.errors.append(f"{where}: unknown ref {seg.ref!r}")
        if seg.section not in ("intro", "outro") and not seg.ref:
            rep.errors.append(f"{where}: missing ref")
        if _URL.search(seg.text):
            rep.errors.append(f"{where}: contains a URL")
        if _FENCE.search(seg.text):
            rep.errors.append(f"{where}: contains an <external_content> tag")
        if seg.role == "narrator" and (tags := audio_tags(seg.text)):
            rep.errors.append(
                f"{where}: no bracketed delivery cues: {', '.join(f'[{t}]' for t in tags)}"
            )
        elif seg.role == "narrator" and ("[" in seg.text or "]" in seg.text):
            # A shape the tag pattern misses (nested, unbalanced, very long).
            rep.errors.append(f"{where}: no square brackets in narration")
        if seg.role == "quote" and seg.speaker == "n/a":
            rep.errors.append(f"{where}: quote needs speaker male, female or unknown")
        if seg.role == "quote":
            src = sources.get(seg.ref or "")
            if src is None:
                rep.errors.append(f"{where}: quote segment must reference a quick take")
            elif not (fs := quote_forms(src)):
                rep.errors.append(f"{where}: the quick take has nothing to read aloud")
            elif _norm(seg.text) not in {_norm(f) for f in fs}:
                rep.errors.append(
                    f"{where}: not the post's own words. Copy the card's `quote` exactly; you may only "
                    "leave out what the prompt lists")
        if seg.role == "essay" and (c := coverage(seg.text, essay)) < ESSAY_MIN_COVERAGE:
            rep.errors.append(f"{where}: essay paragraph drifted from source ({c:.0%} match)")
        if seg.role == "narrator":
            said = strip_tags(seg.text)
            # "200 thousand" said of an edition's "200,000" (and the other way round).
            known = {n for n, full in _in_full(said) if full in digest_numbers}
            extra = {n for n in _numbers(said) if len(n) >= 2} - digest_numbers - known
            if extra:
                rep.errors.append(
                    f"{where}: numbers that are nowhere in the edition: {sorted(extra)}. Use only its own numbers")

    used = {s.ref for s in script.segments}
    quoted = {s.ref for s in script.segments if s.role == "quote"}
    for s in digest.stories + digest.icymi:
        if s.ref not in used:
            rep.errors.append(f"story {s.ref} ({s.title[:50]}) is missing")
    for q in digest.quick_takes:
        if q.ref not in quoted and quote_forms(q.quote):
            rep.errors.append(f"quick take {q.ref} ({q.source[:40]}) has no quote segment")
    for c in digest.checkins:
        for ci in c.significant:
            if ci.ref not in used:
                rep.warnings.append(f"check-in {ci.ref} ({ci.title[:50]}) is not mentioned")
    if digest.vibes and not any(s.role == "essay" for s in script.segments):
        rep.errors.append("Claude's Vibes essay is missing")
    # A corrected edition never reaches a listener without its correction:
    # the line is part of the edition on every surface (digest.issue_corrections).
    for k in digest.corrections:
        if k.ref not in used:
            rep.errors.append(f"correction {k.ref} is not read out")
    outro = " ".join(s.text for s in script.segments if s.section == "outro" and s.role == "narrator")
    if not outro:
        rep.errors.append("no outro (the AI disclosure must be spoken)")
    elif _norm(SPOKEN_DISCLOSURE) not in _norm(outro):
        rep.errors.append(f"the outro does not say, word for word: {SPOKEN_DISCLOSURE}")
    # The limit binds what the writer chose to say. A card's quote is read word
    # for word and no card may be left out, so the writer can't shorten it, and
    # a limit that counted it cost a whole episode on a day of long cards
    # (docs/audio.md, "What bounds the spend"). Each card's first quote counts
    # once, at most its longest readable form; a repeat counts in full.
    n = script.char_count()
    owed: dict[str, int] = {}
    for seg in script.segments:
        if seg.role == "quote" and seg.ref in sources and seg.ref not in owed:
            owed[seg.ref] = min(len(seg.text), max(map(len, quote_forms(sources[seg.ref])), default=0))
    said = n - sum(owed.values())
    if said > max_chars:
        rep.errors.append(
            f"script is {n} chars, {said} of them outside the quick takes' quotes: over the "
            f"{max_chars} limit (the quotes don't count; shorten the rest)")
    return rep


def _tidy_segments(segments, *, final: bool):
    """Small slips in a reply that are no reason to lose a script: the case of a
    role, a space in a ref, an odd voice name. On the ``final`` reply a quote
    with no words of its own is dropped (the card's are put in its place)."""
    if not isinstance(segments, list):
        return segments
    out = []
    for seg in segments:
        if isinstance(seg, dict):
            seg = dict(seg)
            role = str(seg.get("role") or "").strip().lower()
            seg["role"] = role
            seg["ref"] = str(seg["ref"]).strip() if seg.get("ref") is not None else None
            if role == "quote":
                voice = str(seg.get("speaker") or "").strip().lower()
                seg["speaker"] = voice if voice in ("male", "female", "unknown") else "unknown"
                seg["section"] = "quick_takes"
                if final and not (isinstance(seg.get("text"), str) and seg["text"].strip()):
                    continue
            else:
                seg["speaker"] = "n/a"
        out.append(seg)
    return out


def parse_reply(data, digest: Digest, max_chars: int = 20_000, *,
                final: bool = False) -> tuple[Script | None, Report]:
    """The writer's JSON object -> (Script, its validation report). A reply
    of the wrong shape is a report of errors, not an exception, so the repair
    turn can name what to fix. ``final``: the reply to that turn, where the
    quotes are corrected and no longer refused (``settle_quotes``)."""
    if not isinstance(data, dict):
        return None, Report(errors=["the reply was not a JSON object"])
    segments = _tidy_segments(data.get("segments") or [], final=final)
    try:
        # The edition's own title, whatever the writer called it.
        script = Script(digest_id=digest.id, episode_title=digest.title, segments=segments)
    except ValidationError as exc:
        return None, Report(errors=[
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:20]
        ])
    if not script.segments:
        return None, Report(errors=["the reply has no segments"])
    notes, quote_errors = settle_quotes(script, digest, final=final)
    report = validate(script, digest, max_chars)
    report.warnings = notes + report.warnings
    report.rebuilt = [n for n in notes if n.startswith(_REBUILT)]
    if quote_errors:  # said once, as what to do about it
        report.errors = quote_errors + [e for e in report.errors
                                        if "(quote/" not in e and "has no quote segment" not in e]
    return script, report


# ---------------------------------------------------------------------------
# The offline script (tests, StubProvider)
# ---------------------------------------------------------------------------


def _say(text: str) -> str:
    """Narration-safe: no URL, no bracketed text, no tag of ours."""
    text = text or ""
    while (bare := _FENCE.sub("", text)) != text:  # a tag inside a tag
        text = bare
    return strip_tags(_LINK.sub("", text)).strip()


def stub_script(digest: Digest) -> Script:
    """Read the edition straight through: no rewriting, quotes and the essay
    verbatim, every ref spoken (a quick take with nothing to read aloud gets no
    quote). Passes ``validate`` for any Digest."""
    d = date.fromisoformat(digest.date)
    day = f"{d:%A} {d.day} {d:%B}"
    segs: list[Segment] = [Segment(
        role="narrator", section="intro", ref="", speaker="n/a",
        text=_say(f"This is Integuide AI News for {day}. Today: {digest.title}."),
    )]

    def narrate(section: str, ref: str, text: str) -> None:
        segs.append(Segment(role="narrator", section=section, ref=ref, speaker="n/a",
                            text=_say(text) or "Next."))

    for s in digest.stories:
        rec = " Recommended." if s.recommended else ""
        narrate("stories", s.ref, f"{s.title}.{rec} {s.source}. {s.blurb}")
    for r in digest.releases:
        narrate("releases", r.ref, f"{r.name}. {r.note}")
    for q in digest.quick_takes:
        who = q.author or q.handle or q.source or "A post"
        where = f" on {q.platform}" if q.platform else ""
        narrate("quick_takes", q.ref, f"{who}{where}. {q.note}")
        if said := next(iter(quote_forms(q.quote)), ""):
            segs.append(Segment(role="quote", section="quick_takes", ref=q.ref, speaker="unknown", text=said))
    for s in digest.icymi:
        narrate("icymi", s.ref, f"In case you missed it. {s.title}. {s.source}. {s.blurb}")
    for c in digest.checkins:
        for ci in c.significant:
            narrate("checkin", ci.ref, f"{c.label}. {ci.title}. {ci.since or ''}")
        for ci in c.quiet:
            narrate("checkin", ci.ref, f"No significant updates on {ci.title}.")
    if digest.vibes:
        narrate("vibes", digest.vibes.ref, "And finally, Claude's Vibes.")
        segs += [
            Segment(role="essay", section="vibes", ref=digest.vibes.ref, speaker="n/a", text=p)
            for p in digest.vibes.paragraphs
        ]
    for k in digest.corrections:
        narrate("corrections", k.ref, k.text)
    segs.append(Segment(
        role="narrator", section="outro", ref="", speaker="n/a",
        text=_say(f"{SPOKEN_DISCLOSURE} Links to every source are in the show notes."),
    ))
    return Script(digest_id=digest.id, episode_title=digest.title, segments=segs)
