"""Reader-facing full-text search over the sent editions (the archive's
``/archive/search`` page + ``/api/archive/search``).

Deliberately *not* a database feature: the whole sent history is a daily
digest — a few hundred editions a year, a few kilobytes each — so the corpus
is built from the same rows the archive pages already load and matched in
Python. That keeps one code path for SQLite (tests) and Postgres (prod), and
keeps the cost at zero: no LLM call, no index to maintain, no migration.

Three pure layers, each testable on its own:

- **Corpus** — ``build_corpus`` turns (issue, items) into ``EditionDoc``s made
  of ``Passage``s: the subject, each story (headline + blurb + attribution),
  each Quick Take quote, each ICYMI entry, each check-in update, the Vibes
  column. Everything a reader could have read in the edition, nothing they
  couldn't (no ops notes, no review comments, no relevance reasons).
- **Query** — ``parse_query`` splits the text into terms. A ``"quoted span"``
  is one exact phrase; bare words are separate terms ANDed together; each bare
  term expands through a small curated synonym table (``SYNONYMS``) and gets
  prefix stemming (``regulat`` → regulation/regulatory) so "regulation" finds
  "regulatory" without a stemmer dependency. Adjacent bare words that form a
  synonym key ("export controls", "large language model", "chain of thought")
  are merged into one term, longest key first.
- **Match** — ``search`` keeps the editions where EVERY term hits somewhere
  and that fall inside the date range, orders them (newest first by default;
  oldest first; or best match — subject > headings > body, then newest), and
  returns one page of them with the matching passages' ``snippet`` segments
  the templates highlight. Snippets are built for that page only.
- **Dates** — ``parse_date_filters`` pulls ``after:`` / ``before:`` / ``in:``
  operators (a year, a month or a day) out of the typed text before
  ``parse_query`` sees it; the page's preset ranges (``RANGES``) arrive as a
  ``since`` date and intersect with them. A query of only date operators
  lists every edition in the range.
- **Sections** — ``section`` (``SECTIONS``) narrows the match to one part of
  an edition (stories, Quick Takes, releases, check-ins, Vibes): every term
  must hit a passage of that kind.
- **Did you mean** — when nothing matches and a typed word appears nowhere in
  the archive, ``search`` offers the query with that word replaced by its
  closest archive word (``difflib``), but only if the corrected query finds
  something under the same filters.

The LLM-facing ``archive_tools.search_archive`` is a different tool with a
different consumer (the editor, in SQL, with date bounds) and stays as it is.
"""

from __future__ import annotations

import difflib
import re
import sys
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date, timedelta

from ai_news.digest import (
    FUNDING_HEADING,
    IMAGE_TEXT_LABEL,
    _checkin_items,
    _checkin_label,
    _checkin_story_title,
    _fmt_source,
    _funding_who,
    _icymi_item,
    _issue_checkins,
    _issue_funding,
    _issue_icymi,
    _issue_releases,
    _release_figures,
    _issue_quick_takes,
    _lighter_side_item,
    _quick_take_attribution,
    card_image_text,
    funding_tail,
    split_funding,
)

# --- limits -----------------------------------------------------------------

QUERY_MAX_CHARS = 200
QUERY_MAX_TERMS = 8
PAGE_SIZE = 20             # editions per page of results ("Show more" loads the next)
PASSAGES_PER_EDITION = 4   # matched passages shown under one edition
# A section listed without words (``search(browse=True)``): the passages ARE
# the answer rather than evidence of a match, so a day's whole release
# register (at most 6 lines) or story list (at most 10) is shown.
BROWSE_PASSAGES_PER_EDITION = 10
SNIPPET_WIDTH = 220        # characters of context around the first hit

# Result orders, the first being the default. Newest first since 2026-10-01:
# best-first with a cap hid the older half of any common word's editions.
SORTS = ("newest", "oldest", "relevance")

# The page's preset date ranges: key → (label, days back including today).
RANGES: dict[str, tuple[str, int]] = {
    "week": ("Past week", 7),
    "month": ("Past month", 30),
    "3months": ("Past 3 months", 91),
    "year": ("Past year", 365),
}


# The section filter: key → (option label, the summary's noun, passage
# kinds). ICYMI entries and legacy lighter notes are stories too; the subject
# line, the legacy lede and the Funding and Fellowships lines belong to no
# section, so they only count under "All" (a new key here would change the
# MCP tool catalogue, which is hash-pinned: docs/funding.md, "Surfaces").
SECTIONS: dict[str, tuple[str, str, frozenset[str]]] = {
    "stories": ("Stories", "stories", frozenset({"story", "icymi", "lighter"})),
    "takes": ("Quick Takes", "Quick Takes", frozenset({"take"})),
    "releases": ("Releases", "release lines", frozenset({"release"})),
    "checkins": ("Check-ins", "check-ins", frozenset({"checkin"})),
    "vibes": ("Vibes", "the Vibes column", frozenset({"vibes"})),
}

# "Did you mean": a word this short is too ambiguous to correct, and a
# suggestion must be at least this similar (difflib ratio; "agnet" → "agent"
# is 0.8).
SUGGEST_MIN_LEN = 4
SUGGEST_CUTOFF = 0.75
# More unknown words than this is not a typo but gibberish — and each one is
# a difflib pass over the whole vocabulary (~25 ms at 30k words), so the cap
# also bounds a crafted query's cost.
SUGGEST_MAX_FIXES = 3


def range_start(key: str | None, today: date) -> date | None:
    """First day of a preset range ending today, or ``None`` for any time."""
    if key not in RANGES:
        return None
    return today - timedelta(days=RANGES[key][1] - 1)

# Prefix stemming applies to words at least this long: "eval" may match
# "evaluation", but "act" must not match "actor" and "us" must not match "use".
_STEM_MIN_LEN = 4

_STOPWORDS = frozenset(
    "a an and are as at be by for from in into is it of on or that the this to with".split()
)

# --- synonyms ----------------------------------------------------------------

# Groups of terms a reader would consider the same search. Curated by hand and
# deliberately small: this is the "easily and cheaply" version of synonyms —
# no LLM, no thesaurus dependency. Every phrase is lowercase; multi-word
# phrases match with any whitespace or hyphen between the words, so
# "open source" also covers "open-source". Overlap between groups is fine
# (a lookup takes the union). Add a group when a reader's search plausibly
# misses editions that used the other word; resist adding words so broad
# they match every edition ("model", "power", "test").
SYNONYMS: tuple[tuple[str, ...], ...] = (
    ("llm", "llms", "large language model", "language model", "foundation model", "frontier model"),
    ("agi", "artificial general intelligence", "superintelligence", "asi"),
    ("compute", "gpu", "gpus", "chips", "semiconductor", "accelerator", "tpu",
     "data center", "datacenter", "data centre"),
    ("export controls", "chip controls", "chip ban", "export restrictions"),
    ("regulation", "regulatory", "legislation", "law", "laws", "bill", "bills", "policy",
     "governance"),
    ("safety", "alignment"),
    ("evaluation", "eval", "evals", "benchmark", "benchmarks"),
    ("open source", "open weights", "open weight", "open model"),
    ("openai", "chatgpt", "gpt"),
    ("google", "deepmind", "gemini"),
    ("anthropic", "claude"),
    # One word or two: the editions mostly write "Hugging Face"; people and
    # assistants type either.
    ("hugging face", "huggingface"),
    ("meta", "llama", "facebook"),
    ("xai", "grok"),
    ("microsoft", "copilot"),
    ("china", "chinese", "prc", "beijing"),
    ("eu", "european union", "european commission", "brussels", "europe"),
    ("uk", "britain", "british", "united kingdom", "westminster"),
    ("us", "usa", "united states", "america", "american", "washington", "white house", "federal"),
    ("australia", "australian", "canberra"),
    ("aisi", "ai safety institute", "ai security institute"),
    ("cyber", "cybersecurity", "cyberattack", "hacking", "hackers", "malware",
     "vulnerability", "exploit"),
    ("bio", "biosecurity", "biological", "bioweapon", "pandemic", "pathogen"),
    ("nuclear", "cbrn"),
    ("misuse", "abuse", "malicious use"),
    ("jailbreak", "prompt injection", "red team", "adversarial"),
    ("agent", "agentic", "autonomous", "tool use", "computer use"),
    ("robot", "robotics", "humanoid", "embodied"),
    ("job", "jobs", "labour", "labor", "employment", "workforce", "unemployment", "automation"),
    ("layoffs", "job cuts", "redundancies"),
    ("deception", "scheming", "sandbagging", "sabotage", "alignment faking", "reward hacking"),
    ("interpretability", "mechanistic", "interp"),
    ("hallucination", "confabulation", "factuality"),
    ("deepfake", "synthetic media", "voice cloning", "disinformation", "misinformation"),
    ("copyright", "fair use", "training data", "lawsuit", "litigation"),
    ("energy", "electricity", "grid"),
    ("military", "defense", "defence", "pentagon", "weapons", "drones"),
    ("election", "elections", "vote", "votes", "voting", "voter", "democracy"),
    ("children", "kids", "minors", "teenagers", "teens"),
    ("health", "healthcare", "medical", "medicine", "clinical"),
    ("education", "schools", "students", "universities", "teachers"),
    ("prediction market", "manifold", "forecast", "forecasting", "metaculus"),
    ("funding", "investment", "valuation", "venture", "fundraise"),
    ("scaling", "scaling laws", "pretraining", "pre-training"),
    ("reasoning", "chain of thought", "thinking"),
    ("model welfare", "consciousness", "sentience", "moral status"),
    ("watermark", "watermarking", "provenance", "c2pa", "content credentials"),
    ("liability", "accountability", "lawsuit", "litigation", "court", "courts"),
)

# Words that must match whole, never as a prefix: their stem is a homograph
# of something far more common in an AI digest ("bill" → billion, "minor" →
# minority, "meta" → metadata, "grid" → gridlock). A synonym group lists the
# plural of such a word explicitly, since no stem reaches it.
_NO_STEM = frozenset({
    "bill", "bills", "minor", "minors", "meta", "interp", "grid", "court", "courts",
    "law", "laws", "vote", "votes",
})


def _norm(phrase: str) -> str:
    """Lowercase, hyphens → spaces, single spaces — the synonym lookup key."""
    return re.sub(r"\s+", " ", phrase.lower().replace("-", " ")).strip()


def _build_lookup() -> dict[str, frozenset[str]]:
    lookup: dict[str, set[str]] = {}
    for group in SYNONYMS:
        members = {_norm(p) for p in group}
        for m in members:
            lookup.setdefault(m, set()).update(members)
    return {k: frozenset(v) for k, v in lookup.items()}


_LOOKUP = _build_lookup()
# The longest key, in words — how far ``parse_query`` looks ahead when it
# merges adjacent typed words into one synonym term.
_MAX_KEY_WORDS = max(len(k.split()) for k in _LOOKUP)


def synonyms_for(term: str) -> frozenset[str]:
    """The term's synonym group (including itself), or just the term."""
    key = _norm(term)
    return _LOOKUP.get(key, frozenset({key}))


# --- query -------------------------------------------------------------------


# Suffixes stripped from a bare word before prefix-matching it, longest
# first: "regulations" → "regulat" reaches regulation/regulatory/regulator;
# "policies" → "polic" reaches policy. A stem shorter than _STEM_MIN_LEN is
# not used (the word matches whole), so "uses" never becomes "us".
_SUFFIXES = ("ions", "ing", "ion", "ies", "ory", "ers", "ed", "es", "er", "s")


def stem(word: str) -> str | None:
    """The prefix ``word`` (lowercase) may match on, or ``None`` when it must
    match whole: a word too short to stem safely, or one in ``_NO_STEM``."""
    st = word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= _STEM_MIN_LEN:
            st = word[: -len(suf)]
            break
    if len(st) < _STEM_MIN_LEN or st in _NO_STEM or word in _NO_STEM:
        return None
    return st


def _variant_regex(variant: str, *, stem_last: bool) -> str:
    words = variant.split()
    parts = [re.escape(w) for w in words]
    # Prefix-stem the last word: the stem may be followed by word characters,
    # so "regulation" matches regulations/regulatory/regulator and "agent"
    # matches agents/agentic. Short words match whole ("act" ≠ "actor").
    if stem_last and (st := stem(words[-1])) is not None:
        parts[-1] = re.escape(st) + r"\w*"
    body = r"[\s\-]+".join(parts)
    return rf"\b{body}\b"


_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> tuple[tuple[str, ...], frozenset[str]]:
    """``(sorted unique lowercase words, the same as a set)`` of ``text`` —
    the word index a ``Gate`` tests against."""
    # Interned: the same few thousand words recur across every passage of
    # every edition, and the index holds them all in-process.
    words = frozenset(sys.intern(w) for w in _TOKEN.findall(text.lower()))
    return tuple(sorted(words)), words


@dataclass(frozen=True)
class Gate:
    """The word-level test for one variant: every ``exact`` word must be a
    token, every ``prefix`` must start some token (a stemmed word). For a
    single-word variant this IS the match; for a multi-word one it is the
    cheap pre-check before the variant's regex confirms adjacency.

    Regex over every passage of every edition is the slow path (an 8-term
    query at the 2000-edition cap took ~9 s); set lookups + bisect are ~µs."""

    exact: tuple[str, ...]
    prefixes: tuple[str, ...]
    confirm: re.Pattern | None = field(default=None, compare=False, repr=False)

    def words_present(self, sorted_tokens: tuple[str, ...], token_set: frozenset[str]) -> bool:
        for w in self.exact:
            if w not in token_set:
                return False
        for pre in self.prefixes:
            i = bisect_left(sorted_tokens, pre)
            if i >= len(sorted_tokens) or not sorted_tokens[i].startswith(pre):
                return False
        return True


def _gate(variant: str, *, phrase: bool) -> Gate:
    words = variant.split()
    exact: list[str] = []
    prefixes: list[str] = []
    for k, w in enumerate(words):
        # Words must be tokens themselves ("100%" → "100"); the last word is
        # prefix-stemmed exactly as _variant_regex stems it.
        toks = _TOKEN.findall(w)
        if not toks:
            continue
        if k == len(words) - 1 and not phrase and (st := stem(toks[-1])) is not None:
            exact.extend(toks[:-1])
            prefixes.append(st)
            continue
        exact.extend(toks)
    # More than one token — a multi-word variant, or one word with inner
    # punctuation ("openai's", "u.s") — needs the regex to confirm adjacency;
    # words present alone would match a stray "s" anywhere in the passage.
    confirm = (
        re.compile(_variant_regex(variant, stem_last=not phrase), re.IGNORECASE)
        if len(exact) + len(prefixes) > 1 else None
    )
    return Gate(tuple(exact), tuple(prefixes), confirm)


@dataclass(frozen=True)
class Term:
    """One search term: the text the reader typed, whether it was a quoted
    exact phrase, the variants it matches (itself + synonyms, or just itself
    for a phrase), the compiled pattern that finds any variant in free text,
    and one word ``Gate`` per variant for the indexed fast path."""

    raw: str
    phrase: bool
    variants: tuple[str, ...]
    pattern: re.Pattern = field(compare=False, repr=False)
    gates: tuple[Gate, ...] = field(default=(), compare=False, repr=False)
    # (synonym, its gate) for every variant that is NOT the typed term — so a
    # result page can say which synonyms actually found something.
    expansions: tuple[tuple[str, Gate], ...] = field(default=(), compare=False, repr=False)

    def matches(self, text: str) -> bool:
        """Regex match over free text (snippets, tests, small strings)."""
        return self.pattern.search(text) is not None


@dataclass(frozen=True)
class _Matcher:
    """A term resolved against one corpus's vocabulary: ``words`` is every
    vocabulary word some single-word variant matches (exact or stem-prefix),
    so a passage hits with ONE set-disjointness test; ``multi`` holds the
    multi-word variants, whose words must be present AND adjacent (regex)."""

    words: frozenset[str]
    multi: tuple[Gate, ...]

    def hits(self, indexed) -> bool:
        if not indexed.token_set.isdisjoint(self.words):
            return True
        for g in self.multi:
            if g.words_present(indexed.tokens, indexed.token_set) and g.confirm.search(indexed.text):
                return True
        return False


def _resolve(term: Term, sorted_vocab: tuple[str, ...], vocab: frozenset[str]) -> _Matcher:
    words: set[str] = set()
    multi: list[Gate] = []
    for g in term.gates:
        if g.confirm is not None:
            multi.append(g)
            continue
        for w in g.exact:
            if w in vocab:
                words.add(w)
        for pre in g.prefixes:
            i = bisect_left(sorted_vocab, pre)
            while i < len(sorted_vocab) and sorted_vocab[i].startswith(pre):
                words.add(sorted_vocab[i])
                i += 1
    return _Matcher(frozenset(words), tuple(multi))


def _compile(variants: tuple[str, ...], *, phrase: bool) -> re.Pattern:
    alts = sorted(variants, key=len, reverse=True)
    return re.compile(
        "|".join(_variant_regex(v, stem_last=not phrase) for v in alts), re.IGNORECASE
    )


def _make_term(raw: str, *, phrase: bool, expand: bool) -> Term:
    norm = _norm(raw)
    variants = tuple(sorted(synonyms_for(norm) if (expand and not phrase) else {norm}))
    gates = tuple(_gate(v, phrase=phrase) for v in variants)
    own = _gate(norm, phrase=phrase)
    return Term(
        raw=raw, phrase=phrase, variants=variants,
        pattern=_compile(variants, phrase=phrase), gates=gates,
        # A synonym that stems to the typed word's own test ("regulatory" for
        # "regulation") can never find anything the word didn't — not an
        # expansion worth reporting.
        expansions=tuple((v, g) for v, g in zip(variants, gates) if v != norm and g != own),
    )


_QUOTED = re.compile(r'"([^"]*)"|“([^”]*)”')
_WORD = re.compile(r"[\w][\w'’.\-]*")


def parse_query(query: str, *, synonyms: bool = True) -> list[Term]:
    """Split a reader's query into terms.

    Quoted spans (straight or curly quotes) are exact phrases; the rest is
    split into words, adjacent words forming a synonym key merged into one
    term (longest key first, stopwords inside it kept), lone stopwords dropped
    (unless that would drop everything), and each bare term expanded through
    the synonym table when ``synonyms`` is on. At most ``QUERY_MAX_TERMS``
    terms; a blank query gives ``[]``."""
    text = (query or "")[:QUERY_MAX_CHARS]
    terms: list[Term] = []

    def take_phrase(m: re.Match) -> str:
        phrase = _norm(m.group(1) or m.group(2) or "")
        if phrase:
            terms.append(_make_term(phrase, phrase=True, expand=False))
        return " "

    rest = _QUOTED.sub(take_phrase, text)
    words = [w.strip("'’.-") for w in _WORD.findall(rest)]
    words = [w for w in words if w]

    # Longest synonym key first, over the words as typed — stopwords included,
    # so "chain of thought" is one term and "large language model" is not
    # "large" AND "language model" (which would EXCLUDE every edition that
    # only said "LLM"). A word in no key stands alone.
    grouped: list[str] = []
    i = 0
    while i < len(words):
        for n in range(min(_MAX_KEY_WORDS, len(words) - i), 1, -1):
            span = " ".join(words[i:i + n])
            if _norm(span) in _LOOKUP:
                grouped.append(span)
                i += n
                break
        else:
            grouped.append(words[i])
            i += 1
    # A lone stopword drops (unless that would drop everything); one inside a
    # merged key stays part of it.
    kept = [w for w in grouped if w.lower() not in _STOPWORDS] or grouped

    for w in kept:
        terms.append(_make_term(w, phrase=False, expand=synonyms))

    # Dedupe on the normalised text, keep first-seen order, cap the count.
    seen: set[tuple[str, bool]] = set()
    unique: list[Term] = []
    for t in terms:
        key = (_norm(t.raw), t.phrase)
        if key not in seen:
            seen.add(key)
            unique.append(t)
    return unique[:QUERY_MAX_TERMS]


# --- dates -------------------------------------------------------------------


@dataclass(frozen=True)
class DateFilter:
    """The date bounds typed into a query, both inclusive. ``ignored`` holds
    the operators whose date couldn't be read (shown back to the reader)."""

    start: date | None = None
    end: date | None = None
    ignored: tuple[str, ...] = ()

    @property
    def bounded(self) -> bool:
        return self.start is not None or self.end is not None


_DATE_OP = re.compile(r"(?<!\S)(after|before|in):(\S*)", re.IGNORECASE)
_DATE_VALUE = re.compile(r"(\d{4})(?:[-/](\d{1,2})(?:[-/](\d{1,2}))?)?")


def _period(value: str) -> tuple[date, date] | None:
    """First and last day of ``2026``, ``2026-08`` or ``2026-08-15``."""
    m = _DATE_VALUE.fullmatch(value.rstrip(".,;"))
    if not m or not 1900 <= int(m[1]) <= 2999:
        return None
    y, mo, d = int(m[1]), m[2], m[3]
    try:
        if d:
            day = date(y, int(mo), int(d))
            return day, day
        if mo:
            first = date(y, int(mo), 1)
            return first, (first + timedelta(days=31)).replace(day=1) - timedelta(days=1)
        return date(y, 1, 1), date(y, 12, 31)
    except ValueError:  # month 13, 31 June
        return None


def parse_date_filters(query: str) -> tuple[str, DateFilter]:
    """Split the date operators out of a query: ``(the rest, its bounds)``.

    Gmail's convention: ``after:`` includes its period, ``before:`` excludes
    it, ``in:`` is the whole period — so ``after:2026-08 before:2026-09`` and
    ``in:2026-08`` both mean August. Several operators narrow together.
    Operators inside a quoted phrase are part of the phrase."""
    text = (query or "")[:QUERY_MAX_CHARS]
    start: date | None = None
    end: date | None = None
    ignored: list[str] = []

    def take(m: re.Match) -> str:
        nonlocal start, end
        op, period = m.group(1).lower(), _period(m.group(2))
        if period is None:
            ignored.append(m.group(0))
            return " "
        first, last = period
        if op == "before":
            last, first = first - timedelta(days=1), None
        elif op == "after":
            last = None
        if first is not None:
            start = first if start is None else max(start, first)
        if last is not None:
            end = last if end is None else min(end, last)
        return " "

    rest: list[str] = []
    pos = 0
    for q in _QUOTED.finditer(text):
        rest += [_DATE_OP.sub(take, text[pos:q.start()]), q.group(0)]
        pos = q.end()
    rest.append(_DATE_OP.sub(take, text[pos:]))
    return re.sub(r"\s+", " ", "".join(rest)).strip(), DateFilter(start, end, tuple(ignored))


# --- corpus ------------------------------------------------------------------


# Joins the parts of a passage, and the passages of an edition, in the text a
# multi-word variant's regex confirms against. Not whitespace or a hyphen, so
# a phrase can never match across a heading/body or passage boundary.
PART_SEP = " | "


@dataclass(frozen=True)
class Passage:
    """One searchable unit of an edition. ``heading`` is what a result row
    shows (a story headline, the quote's opening, "Claude's Vibes"); ``text``
    is everything searched — heading included, so a headline hit counts."""

    kind: str          # subject | intro | story | take | icymi | release | checkin | funding | vibes | lighter
    label: str         # reader-facing chip: "Story", "Quick Take", "30 Days On"…
    heading: str       # the headline / quote / section name a result row prints
                       # (and its jump link finds on the edition page)
    body: str = ""     # the blurb / note / update under it
    meta: str = ""     # the attribution line (author, affiliation, site)
    url: str | None = None
    # Derived in __post_init__: everything searched (heading, body,
    # attribution) and its word index for ``_Matcher.hits``.
    text: str = field(default="", init=False, compare=False, repr=False)
    tokens: tuple[str, ...] = field(default=(), init=False, compare=False, repr=False)
    token_set: frozenset[str] = field(default=frozenset(), init=False, compare=False, repr=False)

    def __post_init__(self):
        text = PART_SEP.join(p for p in (self.heading, self.body, self.meta) if p)
        tokens, token_set = tokenize(text)
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "token_set", token_set)

    def snippet_source(self, terms) -> str:
        """The part a result row snippets: the body when it hits; the
        attribution when only it hits (a search for an author or a site);
        otherwise the body anyway, since the row already prints the heading —
        a release's note, a take's framing — and the heading only when there
        is no body. Snippeting a heading-only hit printed it twice ("Mistral
        Large 4 / Mistral Large 4", 2026-10-07 connector test)."""
        def hit(part: str) -> bool:
            return bool(part) and any(t.matches(part) for t in terms)
        if hit(self.body):
            return self.body
        if hit(self.meta) and not hit(self.heading):
            return self.meta
        return self.body or self.heading


@dataclass(frozen=True)
class EditionDoc:
    issue_id: str
    run_date: date
    subject: str
    passages: tuple[Passage, ...]
    # Derived: every passage's text joined + its word index, so ``search``
    # rejects a non-matching edition with one indexed test per term before it
    # looks at passages.
    text: str = field(default="", init=False, compare=False, repr=False)
    tokens: tuple[str, ...] = field(default=(), init=False, compare=False, repr=False)
    token_set: frozenset[str] = field(default=frozenset(), init=False, compare=False, repr=False)

    def __post_init__(self):
        text = PART_SEP.join(p.text for p in self.passages)
        token_set = frozenset().union(*(p.token_set for p in self.passages))
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "tokens", tuple(sorted(token_set)))
        object.__setattr__(self, "token_set", token_set)


def _clean(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _clean_joined(s) -> str:
    """``_clean`` for a passage that carries its author's line breaks (a
    Quick-Take quote since 2026-09-21): the search row is one line, so the
    breaks become " | " separators rather than vanishing into a run-on
    ("New paper! Details:") — the 2026-09-07 standing ask for any surface
    that can't display a break."""
    return " | ".join(p for p in (_clean(ln) for ln in str(s or "").split("\n")) if p)


def build_edition_doc(issue, items) -> EditionDoc:
    """One edition's passages, in the order a reader met them."""
    subject = _clean(issue.subject) or issue.run_date.isoformat()
    passages: list[Passage] = [Passage("subject", "Edition", subject)]

    # Legacy lede (written until 2026-07-21) — still rendered, so searchable.
    intro = _clean(getattr(issue, "intro", None))
    if intro:
        passages.append(Passage("intro", "Lede", "Lede", intro))

    for it in items:
        passages.append(Passage(
            "story", "Story", _clean(it.title), _clean(it.blurb), _clean(_fmt_source(it)), it.url,
        ))

    for e in _issue_releases(issue):
        name = _clean(e.get("name"))
        if name or _clean(e.get("note")):
            passages.append(Passage(
                "release", "Notable AI releases", name, _clean(e.get("note")),
                _clean(" · ".join(_release_figures(e))), e.get("url"),
            ))

    # Funding and Fellowships, as the edition shows each line: the name, then
    # what follows its dash (a reminder is the short form), funder and kind.
    new, closing = split_funding(_issue_funding(issue))
    for reminder, entries in ((False, new), (True, closing)):
        for e in entries:
            note, when = funding_tail(e, closing=reminder)
            passages.append(Passage(
                "funding", FUNDING_HEADING, _clean(e.get("name")), _clean(f"{note} {when}"),
                _clean(" · ".join(_funding_who(e))), e.get("url"),
            ))

    for qt in _issue_quick_takes(issue):
        quote = _clean_joined(qt.get("quote") or qt.get("title"))
        # The words the card shows from its post's picture, under the quote
        # as the card has them (the heading stays the quote: the result
        # row's jump link finds it on the page).
        image_text = _clean_joined(card_image_text(qt))
        body = " ".join(p for p in (
            f"{IMAGE_TEXT_LABEL} {image_text}" if image_text else "",
            _clean(qt.get("blurb"))) if p)
        # The attribution exactly as the card renders it (author, affiliation,
        # site), minus its leading dash.
        who = _clean(_quick_take_attribution(qt)).lstrip("— ").strip()
        if quote or body:
            passages.append(Passage(
                "take", "Quick Take", quote, body, who, qt.get("url"),
            ))

    for e in _issue_icymi(issue):
        it = _icymi_item(e)
        if _clean(it.title) or _clean(it.blurb):
            passages.append(Passage(
                "icymi", "In case you missed it", _clean(it.title), _clean(it.blurb),
                _clean(_fmt_source(it)), it.url,
            ))

    for c in _issue_checkins(issue):
        label = _clean(_checkin_label(c)) or "Check-in"
        stories = _checkin_items(c)
        if stories:
            for ci in stories:
                title, update = _clean(_checkin_story_title(ci)), _clean(ci.get("update"))
                if title or update:
                    passages.append(Passage("checkin", label, title, update, "", ci.get("url")))
        else:
            text = _clean(c.get("text"))
            if text:
                passages.append(Passage("checkin", label, label, text))

    vibes = _clean(getattr(issue, "vibes", None))
    if vibes:
        # Spelled as the edition page heads the column, so a result's
        # jump-to-passage link (templates._text_fragment) finds it.
        passages.append(Passage("vibes", "Claude’s Vibes", "Claude’s Vibes", vibes))

    # Legacy Lighter Side (dropped 2026-08-08) — rendered on old editions,
    # under the renderer's own guard (a dict with a URL).
    ls = getattr(issue, "lighter_side", None)
    if isinstance(ls, dict) and (ls.get("url") or "").strip():
        it = _lighter_side_item(ls)
        passages.append(Passage(
            "lighter", "A lighter note", _clean(it.title), _clean(it.blurb),
            _clean(_fmt_source(it)), it.url,
        ))

    return EditionDoc(str(issue.id), issue.run_date, subject, tuple(passages))


@dataclass(frozen=True)
class Corpus:
    """The searchable editions plus their joint vocabulary, sorted once here
    rather than on every query (at the listing cap the sort alone is most
    of a search's cost)."""

    docs: tuple[EditionDoc, ...]
    vocab: frozenset[str] = field(default=frozenset(), init=False, compare=False, repr=False)
    sorted_vocab: tuple[str, ...] = field(default=(), init=False, compare=False, repr=False)

    def __post_init__(self):
        vocab = frozenset().union(*(d.token_set for d in self.docs))
        object.__setattr__(self, "vocab", vocab)
        object.__setattr__(self, "sorted_vocab", tuple(sorted(vocab)))

    def __len__(self) -> int:
        return len(self.docs)


def build_corpus(issues, items_by_issue: dict) -> Corpus:
    """``issues`` newest-first; ``items_by_issue`` maps issue id → ordered items."""
    return Corpus(tuple(build_edition_doc(i, items_by_issue.get(i.id, [])) for i in issues))


# --- matching ----------------------------------------------------------------


@dataclass(frozen=True)
class PassageHit:
    passage: Passage
    snippet: tuple[tuple[str, bool], ...]  # (text, is_match) segments

    @property
    def plain(self) -> str:
        return "".join(seg for seg, _ in self.snippet)

    @property
    def repeats_heading(self) -> bool:
        """Whether the snippet only re-shows heading text — a passage with no
        body that hit in its heading (a release listed without a note). A
        surface that prints the whole heading should then skip the snippet;
        one that cuts the heading keeps it when the hit may lie past the cut
        (``templates._search_result``)."""
        core = " ".join(self.plain.replace("…", " ").split())
        return bool(core) and core in " ".join(self.passage.heading.split())


@dataclass(frozen=True)
class EditionHit:
    doc: EditionDoc
    score: int
    hits: tuple[PassageHit, ...]
    more: int = 0                    # further matching passages not shown


@dataclass(frozen=True)
class SearchResult:
    query: str
    terms: tuple[Term, ...]
    editions: tuple[EditionHit, ...]  # this page of them
    total: int                        # matching editions, every page
    expansions: tuple[str, ...]       # synonym variants that actually hit
    words: str = ""                   # the query minus its date operators
    sort: str = SORTS[0]
    offset: int = 0                   # editions on the pages before this one
    dates: DateFilter = DateFilter()  # the typed operators
    date_from: date | None = None     # effective bounds (operators ∩ preset)
    date_to: date | None = None
    section: str = ""                 # a SECTIONS key, or "" for all
    suggestion: str | None = None     # "did you mean" — the corrected query
    # On a miss of two or more terms: each term with the number of editions
    # (same dates, same section) it hits on its own, in query order. A
    # surface can then say which words exist instead of a bare "no match".
    term_counts: tuple[tuple[Term, int], ...] = ()

    @property
    def empty(self) -> bool:
        """Nothing to search for: no words and no date operator."""
        return not self.terms and not self.dates.bounded

    @property
    def remaining(self) -> int:
        """Matching editions after this page."""
        return max(0, self.total - self.offset - len(self.editions))


_KIND_WEIGHT = {"subject": 3, "story": 2, "icymi": 2}  # every other kind: 1


def _spans(terms, text: str) -> list[tuple[int, int]]:
    """Merged, sorted (start, end) match spans of every term in ``text``."""
    raw = sorted(
        (m.start(), m.end()) for t in terms for m in t.pattern.finditer(text)
        if m.end() > m.start()
    )
    merged: list[tuple[int, int]] = []
    for s, e in raw:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def snippet(text: str, terms, width: int = SNIPPET_WIDTH) -> tuple[tuple[str, bool], ...]:
    """``(segment, is_match)`` pieces of a window of ``text`` around its first
    hit — whole text when it fits, else trimmed to word boundaries with
    ellipses. Highlights every hit inside the window."""
    spans = _spans(terms, text)
    if len(text) <= width:
        lo, hi = 0, len(text)
    else:
        first = spans[0][0] if spans else 0
        lo = max(0, first - width // 3)
        hi = min(len(text), lo + width)
        lo = max(0, hi - width)
        # Snap to word boundaries so a snippet never opens or closes mid-word.
        if lo > 0:
            nxt = text.find(" ", lo)
            if 0 <= nxt < (spans[0][0] if spans else hi):
                lo = nxt + 1
        if hi < len(text):
            prev = text.rfind(" ", lo, hi)
            if prev > (spans[0][1] if spans else lo):
                hi = prev
    out: list[tuple[str, bool]] = []
    if lo > 0:
        out.append(("… ", False))
    cur = lo
    for s, e in spans:
        if e <= lo or s >= hi:
            continue
        s, e = max(s, lo), min(e, hi)
        if s > cur:
            out.append((text[cur:s], False))
        out.append((text[s:e], True))
        cur = e
    if cur < hi:
        out.append((text[cur:hi], False))
    if hi < len(text):
        out.append((" …", False))
    return tuple(out)


def search(corpus: "Corpus | list[EditionDoc]", query: str, *, synonyms: bool = True,
           sort: str = SORTS[0], since: date | None = None, section: str = "",
           offset: int = 0, limit: int = PAGE_SIZE, suggest: bool = True,
           browse: bool = False) -> SearchResult:
    """Editions in the date range where every term hits at least one passage
    (of ``section``'s kinds, when given), in ``sort`` order, ``limit`` of them
    from ``offset``.

    A query with no words lists every edition in its date operators' range
    that has a passage of ``section``, with no passages shown. ``browse``
    (the MCP tool; the web page keeps the bare list) makes that a listing of
    the section itself: each edition carries its first
    ``BROWSE_PASSAGES_PER_EDITION`` passages of the section, in the order a
    reader met them, and a section alone, with no date operator, is enough.

    ``since`` is the page's preset range; the query's own date operators
    narrow it further. ``relevance`` orders by score = Σ over passages of
    (kind weight × number of terms hitting it), so an edition whose subject
    names the topic outranks one that mentions it in a check-in; ties go to
    the newer edition. ``suggest`` is the help worked out on a miss, for a
    surface that shows it to someone: a "did you mean", and for two or more
    terms ``term_counts`` (every term is ANDed, so one filler word misses a
    topic the archive covers; the counts say which words to keep)."""
    if not isinstance(corpus, Corpus):
        corpus = Corpus(tuple(corpus))
    sort = sort if sort in SORTS else SORTS[0]
    section = section if section in SECTIONS else ""
    kinds = SECTIONS[section][2] if section else None
    words, dates = parse_date_filters(query)
    terms = tuple(parse_query(words, synonyms=synonyms))
    starts = [d for d in (since, dates.start) if d]
    date_from, date_to = (max(starts) if starts else None), dates.end
    base = dict(query=query or "", words=words, sort=sort, offset=offset, dates=dates,
                date_from=date_from, date_to=date_to, section=section)
    if not terms and not dates.bounded and not (browse and kinds):
        return SearchResult(terms=(), editions=(), total=0, expansions=(), **base)

    matchers = [_resolve(t, corpus.sorted_vocab, corpus.vocab) for t in terms]
    scored: list[tuple[int, EditionDoc, list[Passage], int]] = []
    in_range: list[EditionDoc] = []
    for doc in corpus.docs:
        if (date_from and doc.run_date < date_from) or (date_to and doc.run_date > date_to):
            continue
        in_range.append(doc)
        passages = doc.passages if kinds is None else [p for p in doc.passages if p.kind in kinds]
        if not matchers:  # no words: every edition in range (with the section)
            if passages:
                listed = list(passages[:BROWSE_PASSAGES_PER_EDITION]) if browse and kinds else []
                scored.append((0, doc, listed, len(passages) - len(listed) if listed else 0))
            continue
        # Every term must hit the edition somewhere — checked on the edition's
        # own index first so a miss costs one test per term, not per passage.
        if not all(m.hits(doc) for m in matchers):
            continue
        passage_hits: list[tuple[int, Passage]] = []
        hit_terms: set[int] = set()
        for p in passages:
            n = 0
            for mi, m in enumerate(matchers):
                if m.hits(p):
                    hit_terms.add(mi)
                    n += 1
            if n:
                passage_hits.append((_KIND_WEIGHT.get(p.kind, 1) * n, p))
        if len(hit_terms) < len(matchers):
            continue  # a term hit only the join, or only outside the section
        score = sum(w for w, _ in passage_hits)
        # Best passages first (weight, then edition order); the subject line
        # is implied by the result heading, so it is only shown when it is
        # the only place the edition matched.
        body = sorted(
            ((w, i, p) for i, (w, p) in enumerate(passage_hits) if p.kind != "subject"),
            key=lambda x: (-x[0], x[1]),
        )
        shown = body[:PASSAGES_PER_EDITION] or [(w, i, p) for i, (w, p) in enumerate(passage_hits)]
        # ``more`` counts body passages past the cap; the subject fallback
        # (shown only when nothing else hit) leaves none.
        more = max(0, len(body) - PASSAGES_PER_EDITION)
        scored.append((score, doc, [p for _, _, p in shown], more))

    # Two stable sorts for relevance: date first, score last (ties → newest).
    scored.sort(key=lambda r: r[1].run_date, reverse=sort != "oldest")
    if sort == "relevance":
        scored.sort(key=lambda r: r[0], reverse=True)

    # Snippets (regex highlighting) only for the editions on this page.
    editions = tuple(
        EditionHit(doc, score, tuple(
            PassageHit(p, snippet(p.snippet_source(terms), terms)) for p in shown
        ), more)
        for score, doc, shown, more in scored[offset:offset + limit]
    )

    # Which synonyms found something: tested against the matched editions'
    # joint vocabulary (one bisect per synonym), a multi-word synonym
    # confirmed by its regex over those editions' text — the section's
    # passages only, when one is chosen.
    hit_variants: set[str] = set()
    if scored and terms:
        pool = [r[1] for r in scored] if kinds is None else [
            p for r in scored for p in r[1].passages if p.kind in kinds]
        mvocab = frozenset().union(*(x.token_set for x in pool))
        msorted = tuple(sorted(mvocab))
        for t in terms:
            for v, g in t.expansions:
                if g.words_present(msorted, mvocab) and (
                    g.confirm is None or any(g.confirm.search(x.text) for x in pool)
                ):
                    hit_variants.add(v)

    suggestion = None
    term_counts: tuple[tuple[Term, int], ...] = ()
    if suggest and terms and not scored:
        suggestion = _suggest(corpus, query, terms, matchers, dict(
            synonyms=synonyms, since=since, section=section))
        if len(terms) > 1:
            # One indexed test per term per edition (per passage of the
            # section, when one is chosen), and only on a miss.
            term_counts = tuple(
                (t, sum(
                    m.hits(d) if kinds is None
                    else any(p.kind in kinds and m.hits(p) for p in d.passages)
                    for d in in_range
                ))
                for t, m in zip(terms, matchers)
            )

    return SearchResult(
        terms=terms,
        editions=editions,
        total=len(scored),
        expansions=tuple(sorted(hit_variants)),
        suggestion=suggestion,
        term_counts=term_counts,
        **base,
    )


def _match_case(typed: str, word: str) -> str:
    """``word`` (lowercase) in the typed word's case: DeepMnd → Deepmind."""
    if len(typed) > 1 and typed.isupper():
        return word.upper()
    return word.capitalize() if typed[:1].isupper() else word


def _suggest(corpus: Corpus, query: str, terms, matchers, filters: dict) -> str | None:
    """The query with each typed word that appears NOWHERE in the archive (a
    typo, most likely — a real word that just doesn't co-occur is left alone)
    replaced by its closest archive word, or ``None``.

    ``difflib`` ranks by spelling alone ("agnet" is nearer "magnet" than
    "agent"), so of its three closest the word in the most editions wins.
    Offered only when the corrected query finds something under the same
    filters, so the link is never a dead end. Quoted phrases, merged synonym
    keys and short words are left as typed."""
    unknown = []
    for t, m in zip(terms, matchers):
        word = _norm(t.raw)
        if t.phrase or " " in word or len(word) < SUGGEST_MIN_LEN or word.isdigit():
            continue
        if not any(m.hits(d) for d in corpus.docs):  # else a real word: the miss is the combination
            unknown.append(t)
    if not unknown or len(unknown) > SUGGEST_MAX_FIXES:
        return None
    vocab = [w for w in corpus.vocab if not w.isdigit()]
    fixed = query
    for t in unknown:
        close = difflib.get_close_matches(_norm(t.raw), vocab, n=3, cutoff=SUGGEST_CUTOFF)
        if not close:
            return None  # an unknown word we can't fix: the query still misses
        best = max(close, key=lambda w: (sum(w in d.token_set for d in corpus.docs), -close.index(w)))
        fixed = _replace_unquoted(fixed, t.raw, _match_case(t.raw, best))
    return fixed if search(corpus, fixed, suggest=False, limit=0, **filters).total else None


def _replace_unquoted(text: str, word: str, new: str) -> str:
    """``text`` with the first whole-word ``word`` outside any quoted phrase
    (any case) replaced by ``new`` — a phrase stays exactly as typed."""
    pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
    pos = 0
    for q in [*_QUOTED.finditer(text), None]:
        end = q.start() if q else len(text)
        m = pattern.search(text, pos, end)
        if m:
            return text[:m.start()] + new + text[m.end():]
        if q:
            pos = q.end()
    return text
