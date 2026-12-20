"""Funding and Fellowships: the rules (docs/funding.md is the contract).

Identity, the one grammar a read must pass, a row's derived state, what a
read does to the table, what an edition lists, the SENT stamps and the public
query. No model calls and no network here: the daily step that fetches pages
and calls the model is ``ai_news/pipeline/funding.py``.

The whole design turns on one rule: **a date is printed only when our own code
found it written out, day, month and year (or as the end of a named month or
year: "the end of 2026" is 31 December 2026), inside one text node of the HTML
our own fetch received from the opportunity's own page (a LessWrong post or
comment: the HTML the forum's API gave for it), in the sentence stored
beside it** (:func:`written_dates`, :func:`deadline_sentence`), and
the link a reader gets is that page. The model only nominates the date;
whether the sentence means "the deadline" is narrowed by a closing-word rule
and otherwise rests on the model's reading and the reviewer, who is shown
the sentence. The size, length and place beside it follow the same rule
(:func:`find_facts`, ``ai_news/funding_facts.py``). :func:`validate_read` is
the only reader of the model's answer and the only way a date reaches a row;
:func:`record_read` is the only writer of a row from a read.
"""

from __future__ import annotations

import logging
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from functools import cached_property
from datetime import date, datetime, timedelta, timezone
from typing import NamedTuple
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config, funding_facts
from ai_news.anomalies import note_anomaly
from ai_news.models import FundingLead, FundingOpportunity, Issue, IssueStatus
from ai_news.sources.base import strip_tracking_params
from ai_news.visibility import visible_conditions

logger = logging.getLogger(__name__)

# --- Vocabularies and limits ---------------------------------------------------

PAGE_KINDS = ("own_page", "points_elsewhere", "not_opportunity")
KINDS = ("grant", "fellowship", "programme", "prize")
STATUSES = ("open", "closed", "unclear")
# Every key of the read's one JSON object, always all of them (docs/funding.md).
ANSWER_KEYS = frozenset({
    "page", "official_urls", "same_as", "name", "funder", "kind", "note",
    "status", "deadline", "rolling", "open_quote",
    "size_quote", "length_quote", "place", "remote",
})
NAME_MAX = 120
FUNDER_MAX = 80
NOTE_MAX = 200
PLACE_MAX = 40
# The standard facts beside the date, each a display text our code made and
# the sentences of the page it was read from (docs/funding.md, "Size, length
# and place").
FACTS = ("size", "length", "place")
# The longest sentence our code stores beside a date (and a rolling quote).
QUOTE_MAX = 400
OFFICIAL_URLS_MAX = 3
# A rolling row's sentence must say something: an empty or one-word "quote"
# occurs on every page.
OPEN_QUOTE_MIN = 10
# Consecutive failed reads after which an undated row closes as page_gone.
READ_FAILURES_GONE = 3
# Reads of an unreadable lead on the runs after it is found; once spent, it is
# read again only when it turns up again (``lead_is_due``).
LEAD_ATTEMPTS_MAX = 3
# A URL longer than this many UTF-8 BYTES is not a lead: the columns hold 2048
# characters, and ``url_key`` is in a unique index, where Postgres refuses an
# entry over about 2,700 bytes (a long address in a multibyte script could be
# under 2000 characters and over that).
URL_MAX = 2000

CLOSED_REASONS = ("page_closed", "page_gone", "stale")
LEAD_SOURCES = ("ingest", "scout", "reviewer")
# pending: found (a page pointed at it) but not read yet. dismissed: its URL
# is a dismissed row's, so it is never read.
LEAD_OUTCOMES = (
    "pending", "open", "closed", "unclear", "unreadable", "not_opportunity",
    "points_elsewhere", "dismissed",
)

# The lead pattern over an ingested item's title and summary: the words an
# announcement of something to apply to uses. Deliberately narrow (every match
# can cost a read) and never "funding round", "raises" or "Series A": a
# company raising money is not an opportunity, and the editorial prompts'
# rule about skipping funding rounds stays as it is.
LEAD_PATTERN = re.compile(
    r"\bfellowships?\b"
    r"|\bscholarships?\b"
    r"|\bgrants?\s+(?:round|programme|program|call|scheme|competition)s?\b"
    r"|\bgrant\s?making\s+(?:round|programme|program)\b"
    r"|\brequests?\s+for\s+(?:proposals|applications)\b"
    r"|\bRFPs?\b"
    r"|\bcalls?\s+for\s+(?:proposals|applications)\b"
    r"|\bsubmissions?\s+(?:are\s+|is\s+)?(?:now\s+)?open\b"
    r"|\bapplications?\s+(?:are\s+|is\s+)?(?:now\s+)?open\b"
    r"|\b(?:now\s+)?accepting\s+applications\b"
    r"|\bapply\s+(?:by|before|now)\b"
    r"|\bfunding\s+opportunit(?:y|ies)\b"
    r"|\bresidency\s+(?:programme|program)\b",
    re.IGNORECASE,
)


# --- Identity ------------------------------------------------------------------


def url_key(url: str | None) -> str:
    """A page's identity: tracking params shed (``strip_tracking_params``),
    ``http`` and ``https`` the same, host lowercased and without a leading
    ``www.``, no fragment, no trailing slash. Anything unparsable is its own
    stripped string. Never raises."""
    try:
        url = strip_tracking_params((url or "").strip())
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        netloc = parts.netloc.lower()
    except (ValueError, TypeError, AttributeError):
        return str(url or "").strip()
    if scheme == "http":
        scheme = "https"
    netloc = netloc.removeprefix("www.")
    return urlunsplit((scheme, netloc, parts.path.rstrip("/"), parts.query, ""))


def host_of(url: str | None) -> str:
    """The URL's host, lowercased, or "" when it has none or does not parse.
    Never raises (``urlsplit`` does, on ``https://[oops``)."""
    try:
        return (urlsplit((url or "").strip()).hostname or "").lower()
    except (ValueError, TypeError, AttributeError):
        return ""


def printable_url(url) -> bool:
    """The one rule for a url a funding line may carry: a non-empty string
    of printable characters, none of them whitespace. Every surface's gate
    (``digest.funding_entries``) keeps a line only when its url passes, and
    ``is_lead_url`` reads no page whose address fails it, so no row is ever
    listed, and stamped at the send, with a line no reader was shown."""
    return (isinstance(url, str) and bool(url)
            and all(ch.isprintable() and not ch.isspace() for ch in url))


def is_lead_url(url: str | None) -> bool:
    """An absolute http(s) URL short enough to store, and a url a line may
    carry (``printable_url``: urlsplit keeps a space or a private-use
    character and drops a tab or a newline, and the surfaces would drop
    such a line). Never raises: every URL taken from third-party text is
    asked this before anything else parses it."""
    if not isinstance(url, str):
        return False
    url = url.strip()
    if not url or len(url) > URL_MAX or len(url.encode("utf-8", "surrogatepass")) > URL_MAX:
        return False
    if not printable_url(url):
        return False
    try:
        parts = urlsplit(url)
        return parts.scheme.lower() in ("http", "https") and bool(parts.hostname)
    except (ValueError, TypeError, AttributeError):
        return False


# --- Page text -------------------------------------------------------------------
#
# A fetched page as our code reads it (``pipeline/funding.read_page``): lines,
# each a tuple of its TEXT NODES, the strings html.parser hands over between
# two tags, each with its whitespace collapsed (``node_text``), and between
# each two nodes of a line what joins them on the page: a space, or nothing.
# A date is read from inside one node only (``_line``), so nothing a tag, a
# comment or a line break separates is ever joined into one. Nothing here
# folds the page's text (no NFKC): what is read is what the HTML holds.

# What counts as whitespace in a text node: tab, newline, form feed, carriage
# return and the Unicode space separators (category Zs, so the no-break space
# and the narrow no-break space count as a space). Nothing else: a unit
# separator, a vertical tab or a NEL between "27", "January" and "2027" is
# not a space, so no date is read across one. tests/test_funding.py checks
# the Zs list against unicodedata.
_ZS = "".join(map(chr, (0x20, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000)))
SPACE_CHARS = "\t\n\f\r" + _ZS
_SPACES = re.compile("[" + re.escape(SPACE_CHARS) + "]+")


def node_text(text) -> str:
    """One text node as stored: each run of ``SPACE_CHARS`` made one space,
    stripped."""
    return _SPACES.sub(" ", str(text or "")).strip(" ")


@dataclass(frozen=True)
class PageText:
    """A page as lines of text nodes (see above). ``joins`` holds, for each
    line, what joins each two of its nodes: ``" "`` where the page had
    whitespace at that edge of either node (or a cell boundary, or struck-out
    text we dropped, between them), ``""`` where it had none, so
    "Appli<b>cations</b>" reads "Applications". Left empty, every join is a
    space. ``text`` is what the read's model is shown: each line's nodes so
    joined, the lines by newlines."""

    lines: tuple[tuple[str, ...], ...] = ()
    joins: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self):
        if self.joins and (
                len(self.joins) != len(self.lines)
                or any(len(j) != max(0, len(n) - 1) or not set(j) <= {"", " "}
                       for n, j in zip(self.lines, self.joins))):
            raise ValueError("joins must give one ' ' or '' between each two nodes of a line")

    @classmethod
    def of_lines(cls, text: str | None) -> "PageText":
        """Plain text as a page whose every non-empty line is ONE text node
        (tests and hand checks; the step always parses the HTML)."""
        return cls(tuple((n,) for n in (node_text(line) for line in (text or "").splitlines())
                         if n))

    def _joins(self, n: int) -> tuple[str, ...]:
        return self.joins[n] if self.joins else (" ",) * max(0, len(self.lines[n]) - 1)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self._lines)

    @cached_property
    def _lines(self) -> tuple["_Line", ...]:
        return tuple(_line(nodes, self._joins(n)) for n, nodes in enumerate(self.lines))


def as_page(page) -> PageText:
    """``page`` itself, or plain text read by ``PageText.of_lines``."""
    return page if isinstance(page, PageText) else PageText.of_lines(page)


# --- The one place a date is read from page text ---------------------------------

_MONTH_RE = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
             r"|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_MONTH_NUMBER = {m: n for n, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
# Exactly three shapes, single spaces between the parts, ASCII digits only:
#   D[ord] [of ]Month[.][,] YYYY      27 January 2027, 1st of Feb., 2027
#   Month[.] D[ord][,] YYYY           January 27, 2027, Sept. 3rd 2027
#   end of [Month[.][,] ]YYYY         end of March 2027, End of 2026: the
#                                     period's last day (31 March 2027,
#                                     31 December 2026)
# Month is a name, its three-letter form or "Sept", in any case (ASCII only:
# "ſeptember" is not one). ``written_dates`` searches again from each match's
# start plus one, so every start is tried. The third shape is the
# maintainer's ask of 2026-12-19 (a page may give its deadline only as the
# end of a month or a year); ``deadline_sentence`` keeps it only right after
# a strong closing word.
_WRITTEN_DATE = re.compile(
    r"(?P<run>"
    r"(?P<d1>[0-9]{1,2})(?:st|nd|rd|th)? (?:of )?(?P<m1>" + _MONTH_RE + r")\.?,? (?P<y1>[0-9]{4})"
    r"|(?P<m2>" + _MONTH_RE + r")\.? (?P<d2>[0-9]{1,2})(?:st|nd|rd|th)?,? (?P<y2>[0-9]{4})"
    r"|end of (?:(?P<m3>" + _MONTH_RE + r")\.?,? )?(?P<y3>[0-9]{4})"
    r")",
    re.ASCII | re.IGNORECASE,
)
_DASH_OR_SLASH = frozenset("/⁄∕／-‐‑‒–—―−﹘﹣－")


def _clear(ch: str) -> bool:
    """May this character touch a written date: not a letter, a number, a
    mark, a format character or a control character (Unicode categories L*,
    N*, M*, Cf, Cc)? A control character left in a node is not white space
    (``SPACE_CHARS``), and a browser may draw nothing for it, so "2\x0b7
    January 2027" reads 27 January to a person."""
    if ch.isascii():
        return " " <= ch < "\x7f" and not ch.isalnum()
    cat = unicodedata.category(ch)
    return cat[0] not in "LNM" and cat not in ("Cf", "Cc")


def _numeric(ch: str) -> bool:
    return ch != "" and unicodedata.category(ch)[0] == "N"


def _past_format(node: str, i: int, step: int) -> str:
    """The character at ``i``, or the first one beyond it (``step`` -1 or 1)
    that is not a format character; "" at the text's edge. A zero-width
    space draws nothing, so "2\u200b 7 January" is still a digit, a space
    and a date."""
    while 0 <= i < len(node) and unicodedata.category(node[i]) == "Cf":
        i += step
    return node[i] if 0 <= i < len(node) else ""


def written_dates(node: str) -> list[tuple[int, int, date]]:
    """Every written date in ``node``, as ``(start, end, date)`` in order:
    the only place a date is ever read from page text. ``_line`` runs it over
    a line's joined text and keeps only the runs that lie inside one node.

    A run is one of the three shapes of ``_WRITTEN_DATE``; ``D`` makes 1 to 31
    and the whole is a real calendar date, and "end of [Month] YYYY" is the
    last day of that month, or of that year (``_period_end``). The character just before the run
    and just after it must be ``_clear`` (the text's edge is clear), so a digit,
    letter, combining mark, variation selector, superscript or invisible
    character touching it ("2\u03038 February", "\u06628 February", "1\u00b2 March",
    "2027\u00b9", "\u200b27 January") means no date. Also no date: a run after a
    digit and a space ("1 2 January 2027"), and a run followed by a dash or a
    slash and a digit ("27 January 2027-28")."""
    out: list[tuple[int, int, date]] = []
    pos = 0
    while (m := _WRITTEN_DATE.search(node, pos)) is not None:
        start, end = m.span()
        pos = start + 1
        if start > 0 and not _clear(node[start - 1]):
            continue
        if end < len(node) and not _clear(node[end]):
            continue
        if start >= 2 and node[start - 1] == " " and _numeric(_past_format(node, start - 2, -1)):
            continue
        if (end + 1 < len(node) and node[end] in _DASH_OR_SLASH
                and _numeric(_past_format(node, end + 1, 1))):
            continue
        d1, m1, y1, m2, d2, y2, m3, y3 = m.group("d1", "m1", "y1", "m2", "d2", "y2",
                                                 "m3", "y3")
        try:
            if y3 is not None:
                out.append((start, end, _period_end(int(y3), m3)))
                continue
            out.append((start, end, date(int(y1 or y2), _MONTH_NUMBER[(m1 or m2)[:3].lower()],
                                         int(d1 or d2))))
        except ValueError:
            continue  # 31 February, or year 0: not a date
    return out


def _period_end(year: int, month: str | None) -> date:
    """The last day of ``month`` of ``year``, or of the year itself when
    ``month`` is None: what "the end of March 2027" and "the end of 2026"
    close on. Raises ValueError for a year ``date`` can't hold."""
    if month is None:
        return date(year, 12, 31)
    n = _MONTH_NUMBER[month[:3].lower()]
    return date(year + (n == 12), n % 12 + 1, 1) - timedelta(days=1)


# --- Sentences ----------------------------------------------------------------------


class _Line(NamedTuple):
    text: str                                   # the nodes, joined as the page joins them
    runs: tuple[tuple[int, int, date], ...]     # written dates, offsets into text
    sentences: tuple[tuple[int, int], ...]      # spans of text, stripped


def _line(nodes, joins) -> _Line:
    """One line: its nodes joined by ``joins``, the written dates of that
    text that lie wholly inside one node, and its sentences. The dates are
    read from the joined text so that the characters either side of a run are
    the ones a reader sees there ("2<b>7 January 2027</b>" shows "27 January
    2027", so it is not 7 January; "<b>1 March 2027</b>5" shows a five-digit
    year), and kept only inside one node, so nothing a tag, a comment or a
    cell separates is ever read as one date."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for n, node in enumerate(nodes):
        if n:
            parts.append(joins[n - 1])
            pos += len(joins[n - 1])
        parts.append(node)
        spans.append((pos, pos + len(node)))
        pos += len(node)
    text = "".join(parts)
    runs: list[tuple[int, int, date]] = []
    k = 0
    for s, e, d in written_dates(text):
        while k < len(spans) and spans[k][1] <= s:
            k += 1
        if k < len(spans) and spans[k][0] <= s and e <= spans[k][1]:
            runs.append((s, e, d))
    return _Line(text, tuple(runs), tuple(split_sentences(text, runs)))


_STOPS = re.compile(r"[;.!?]")


def split_sentences(text: str, runs=()) -> list[tuple[int, int]]:
    """One line's sentences as ``(start, end)`` spans of ``text``, surrounding
    spaces left out. A sentence ends at ``;``, or at ``.``, ``!`` or ``?``
    followed by a space and an upper-case letter, or by the end of the line;
    the line's end ends the last one. A node edge is not a boundary, and no
    boundary falls inside a written date (``runs``, as ``written_dates`` gives
    them): "Jan. 27, 2027" stays whole."""
    spans: list[tuple[int, int]] = []
    ordered = sorted((s, e) for s, e, *_ in runs)
    k = 0
    start = 0
    n = len(text)
    for stop in _STOPS.finditer(text):
        i = stop.start()
        if text[i] == ";":
            ends = True
        else:
            ends = i + 1 == n or (i + 2 < n and text[i + 1] == " " and text[i + 2].isupper())
        while k < len(ordered) and ordered[k][1] <= i:
            k += 1
        if ends and not (k < len(ordered) and ordered[k][0] <= i < ordered[k][1]):
            spans.append((start, i + 1))
            start = i + 1
    if start < n:
        spans.append((start, n))
    out = []
    for a, b in spans:
        while a < b and text[a] == " ":
            a += 1
        while b > a and text[b - 1] == " ":
            b -= 1
        if a < b:
            out.append((a, b))
    return out


# --- The loose count: anything date-like counts against a sentence -------------------

_LOOSE_TOKEN = re.compile(r"[^\W\d_]+|\d+")


def _strip_format(text: str) -> str:
    if text.isascii():
        return text   # no ASCII character is a format character
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def loose_tokens(text: str | None) -> list[str]:
    """Words and numbers, loosely: format characters dropped, case folded; a
    token is a run of letters (any script) or of numeric characters (any
    script, superscripts included). Used only to COUNT date-like things and
    to find closing words, never to read a date."""
    out: list[str] = []
    for tok in _LOOSE_TOKEN.findall(_strip_format(text or "").casefold()):
        if tok.isalpha() or tok.isdecimal():
            out.append(tok)
            continue
        # A \w run holding other numerics (², ¹): letters and numbers apart,
        # in order.
        run, kind = "", None
        for c in tok:
            k = "a" if c.isalpha() else ("n" if c.isnumeric() else None)
            if k != kind:
                if run:
                    out.append(run)
                run, kind = "", k
            if k:
                run += c
        if run:
            out.append(run)
    return out


_LOOSE_MONTHS = frozenset({
    "january", "jan", "february", "feb", "march", "mar", "april", "apr", "may", "june",
    "jun", "july", "jul", "august", "aug", "september", "sep", "sept", "october", "oct",
    "november", "nov", "december", "dec",
})
_ORDINALS = frozenset({"st", "nd", "rd", "th"})


def _loose_day(tok: str) -> bool:
    return len(tok) <= 2 and tok.isnumeric()


def _written_dates(toks: list[str]) -> int:
    """How many day-and-month pairs the words hold (``27 January``, ``27th of
    Jan``, ``January 27``), with or without a year, any digits counted."""
    count = 0
    for i, tok in enumerate(toks):
        if tok not in _LOOSE_MONTHS:
            continue
        j = i - 1
        if j >= 0 and toks[j] == "of":
            j -= 1
        if j >= 0 and toks[j] in _ORDINALS:
            j -= 1
        before = j >= 0 and _loose_day(toks[j])
        after = i + 1 < len(toks) and _loose_day(toks[i + 1])
        count += before or after
    return count


def _is_period_end(run: str) -> bool:
    """Is a ``written_dates`` run the third shape ("end of 2026")?"""
    return run[:3].casefold() == "end"


def _period_ends(toks: list[str]) -> int:
    """How many period ends the words hold ("end of 2026", "end of March
    2027"): "end", "of", a month or not, then four digits, any digits
    counted: each is one date-like thing in ``date_like_count``."""
    count = 0
    for i, tok in enumerate(toks):
        if tok != "end" or i + 2 >= len(toks) or toks[i + 1] != "of":
            continue
        j = i + 2 + (toks[i + 2] in _LOOSE_MONTHS)
        count += j < len(toks) and len(toks[j]) == 4 and toks[j].isnumeric()
    return count


# A numeric date (12/01/2027, 2027-01-12, 12.1.27), any digits.
_NUMERIC_DATE = re.compile(r"(?<!\d)\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}(?!\d)")


def date_like_count(text: str | None, toks: list[str] | None = None) -> int:
    """The LOOSE count of date-like things in ``text``: written day-and-month
    pairs with or without a year (``_written_dates``), period ends
    (``_period_ends``), plus numeric dates.
    It over-counts on purpose: it only ever counts against a sentence.
    ``toks`` is ``loose_tokens(text)`` when the caller has it already."""
    if toks is None:
        toks = loose_tokens(text)
    return _written_dates(toks) + _period_ends(toks) + len(_NUMERIC_DATE.findall(text or ""))


# The words that make a sentence with one date a deadline (rule (i)). A list,
# so it narrows and proves nothing: "by" also sits in "run by", "ends" in "the
# programme ends".
CLOSING_WORDS = frozenset(
    "close closes closing closed deadline deadlines due until till by before "
    "later end ends ending".split()
)
# Rule (ii), for a sentence with more than one date: only these, as the
# nearest word before the date, past at most _BRIDGE_MAX of _BRIDGE_WORDS
# ("closes on the", "deadline date is"), and "to" only after "extended"
# ("extended to": "due to the 1 April 2027 start" and "come close to 1 April
# 2027" are not deadlines). Not "by", "before", "later" or "end": "open by
# 1 February" and "open later, on 1 February" are openings.
STRONG_CLOSING_WORDS = frozenset(
    "close closes closing deadline deadlines due until extended".split())
_BRIDGE_WORDS = frozenset({"on", "the", "at", "is", "of", "date", "by", "before"})
_BRIDGE_MAX = 3


def _closing_word_before(prefix: str) -> bool:
    """Is a ``STRONG_CLOSING_WORDS`` token the nearest word at the end of
    ``prefix``, past at most ``_BRIDGE_MAX`` of ``_BRIDGE_WORDS`` (and "to",
    when the word reached is "extended") and any punctuation?"""
    toks = loose_tokens(prefix)
    skipped, past_to = 0, False
    for tok in reversed(toks):
        if tok in STRONG_CLOSING_WORDS:
            return tok == "extended" or not past_to
        if (tok in _BRIDGE_WORDS or tok == "to") and skipped < _BRIDGE_MAX:
            skipped += 1
            past_to = past_to or tok == "to"
            continue
        return False
    return False


def _stored(sentence: str) -> str:
    """A sentence as it is stored and shown: format characters (Cf: a
    right-to-left override, a zero-width space) and control characters (Cc)
    taken out, spaces as in a node."""
    text = _strip_format(sentence)
    if not text.isprintable():
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Cc")
    return node_text(text)


def deadline_sentence(page, d: date | None) -> str | None:
    """The sentence our code finds for the date ``d`` on ``page``, or None:
    the first sentence in page order (``split_sentences``, within one line)
    that is at most ``QUOTE_MAX`` characters, holds a written date for ``d``
    (``_line``), and passes ONE of:

    (i) the date is written with its day, the sentence holds exactly one
        date-like thing by the loose count (``date_like_count``), and a
        ``CLOSING_WORDS`` word anywhere; or
    (ii) a ``STRONG_CLOSING_WORDS`` word is the nearest word before that
        date, past at most three of on / the / at / is / of / date / by /
        before / to and any punctuation, within the sentence ("Deadline |
        1 February 2027", "extended to 6 February 2027", "Open until | The
        end of 2026").

    A period end ("the end of March 2027") passes by (ii) only: it dates a
    result, a spend or a programme's end more often than a deadline
    ("decisions by the end of March 2027", "spent before the end of 2026"),
    and a weak word anywhere in the sentence would have printed those.

    What it returns is the sentence as the line joins its nodes, format
    characters taken out (``_stored``): what is stored beside the date, and
    what the reviewer and /grants show. That the sentence is about the
    deadline is narrowed by (i)/(ii), not proved: "the programme runs until
    30 June 2027" passes too. Linear in the line: the sentences and the runs
    are both in order, and are walked together."""
    if d is None:
        return None
    for line in as_page(page)._lines:
        mine = [(s, e) for s, e, when in line.runs if when == d]
        k = 0
        for a, b in line.sentences:
            if k == len(mine):
                break
            if b - a > QUOTE_MAX:
                continue
            while k < len(mine) and mine[k][0] < a:
                k += 1
            here: list[tuple[int, int]] = []
            while k < len(mine) and mine[k][0] < b:
                if mine[k][1] <= b:
                    here.append(mine[k])
                k += 1
            if not here:
                continue
            sentence = line.text[a:b]
            toks = loose_tokens(sentence)
            dated = [s for s, e in here if not _is_period_end(line.text[s:e])]
            if ((dated and not CLOSING_WORDS.isdisjoint(toks)
                 and date_like_count(sentence, toks) == 1)
                    or any(_closing_word_before(line.text[a:s]) for s, _ in here)):
                return _stored(sentence)
    return None


_SINGLE_QUOTES = "‘’‚‛′´`"
_DOUBLE_QUOTES = "“”„‟″«»"
_DASHES = "‐‑‒–—―−﹘﹣－"
_FOLD = str.maketrans(
    {**{c: "'" for c in _SINGLE_QUOTES}, **{c: '"' for c in _DOUBLE_QUOTES},
     **{c: "-" for c in _DASHES}}
)


def _fold(text: str | None) -> str:
    """A rolling quote and a sentence as they are compared: format
    characters dropped, curly quotes and dashes folded, case folded,
    whitespace collapsed."""
    return " ".join(_strip_format(text or "").translate(_FOLD).casefold().split())


# A rolling sentence holds one of ROLLING_WORDS (as words of
# ``loose_tokens``, so "year-round" is "year round") and one of
# APPLYING_WORDS: a dateless sentence that says nothing about when
# applications are taken ("Contact us at any time with questions", "Our
# ongoing work covers interpretability") is not one. A filter, like the
# closing words: "Ask us about your application at any time" passes.
ROLLING_WORDS = ("rolling", "always", "anytime", "any time", "ongoing", "continuously",
                 "year round")
APPLYING_WORDS = frozenset(
    "apply applying applicants application applications proposal proposals "
    "submission submissions".split())
_ROLLING_PHRASES = tuple(tuple(w.split()) for w in ROLLING_WORDS)


def _holds_rolling_word(text: str) -> bool:
    toks = loose_tokens(text)
    return (not APPLYING_WORDS.isdisjoint(toks)
            and any(tuple(toks[i:i + len(p)]) == p
                    for p in _ROLLING_PHRASES for i in range(len(toks) - len(p) + 1)))


def _holds_whole(text: str, part: str) -> bool:
    """Does ``part`` sit in ``text`` with a ``_clear`` character, or the
    text's edge, at both ends (so not cut inside a word)?"""
    i = text.find(part)
    while i >= 0:
        j = i + len(part)
        if (i == 0 or _clear(text[i - 1])) and (j == len(text) or _clear(text[j])):
            return True
        i = text.find(part, i + 1)
    return False


def _sentences_holding(page, quote: str | None):
    """Every ``(line, sentence)`` of ``page``, in order, whose sentence (at
    most ``QUOTE_MAX`` characters) holds ``quote`` whole, both ``_fold``ed:
    how our code finds on the page the words a model says it copied."""
    q = _fold(quote)
    if not q:
        return
    for line in as_page(page)._lines:
        for a, b in line.sentences:
            if b - a <= QUOTE_MAX and _holds_whole(_fold(line.text[a:b]), q):
                yield line, line.text[a:b]


def open_sentence(page, quote: str | None) -> str | None:
    """The sentence our code finds for a rolling read's ``open_quote``, or
    None: the first sentence (at most ``QUOTE_MAX`` characters) inside which
    the quote sits (both ``_fold``ed) with ``_clear`` characters, or the
    sentence's edge, at both ends, the quote being at least
    ``OPEN_QUOTE_MIN`` characters, the sentence holding a ``ROLLING_WORDS``
    word, and the whole LINE it sits in holding nothing date-like by the
    loose count ("Applications are rolling; apply by October 18" is not
    rolling). What is kept is the whole sentence (``_stored``)."""
    if len(_fold(quote)) < OPEN_QUOTE_MIN:
        return None
    for line, sentence in _sentences_holding(page, quote):
        if _holds_rolling_word(sentence) and date_like_count(line.text) == 0:
            return _stored(sentence)
    return None


# --- Size, length and place ------------------------------------------------------------


# A sentence that names a place must also hold one of these, and one that
# makes a row remote one of REMOTE_WORDS, no "not" and no question mark ("Can I
# take part remotely?"). Filters, like the closing words: whether the sentence
# is about where the fellow works is the model's reading and the reviewer's.
PLACE_WORDS = frozenset(
    "in at from location locations venue person onsite based where place residency residential "
    "campus office format".split())
REMOTE_WORDS = frozenset({"remote", "remotely"})
_NEGATIVES = frozenset({"no", "not", "cannot", "never", "t", "nor", "without", "unavailable",
                        "impossible", "excluded", "unable", "isn", "aren"})   # "can't" is "can", "t"


def _place_sentence(page, place: str) -> str | None:
    """The first sentence of ``page`` that holds ``place`` exactly as the
    page spells it (``_clear`` at both ends) and a ``PLACE_WORDS`` word."""
    for line in as_page(page)._lines:
        if place not in line.text:
            continue
        for a, b in line.sentences:
            sentence = _stored(line.text[a:b]) if b - a <= QUOTE_MAX else ""
            if _holds_whole(sentence, place) and not PLACE_WORDS.isdisjoint(loose_tokens(sentence)):
                return sentence
    return None


def _remote_sentence(page) -> str | None:
    """The first sentence of ``page`` that says something is remote."""
    for line in as_page(page)._lines:
        if REMOTE_WORDS.isdisjoint(loose_tokens(line.text)):
            continue
        for a, b in line.sentences:
            if b - a > QUOTE_MAX:
                continue
            sentence = _stored(line.text[a:b])
            toks = loose_tokens(sentence)
            if (not REMOTE_WORDS.isdisjoint(toks) and _NEGATIVES.isdisjoint(toks)
                    and not sentence.endswith("?")):
                return sentence
    return None


def find_facts(
    page, *, size_quote: str | None, length_quote: str | None, place: str | None, remote: bool,
) -> tuple[dict[str, str], dict[str, list[str]], list[str]]:
    """What our code finds on ``page`` for the facts the model pointed at:
    ``({fact: display text}, {fact: [the page's sentences]}, problems)``,
    holding only the facts it found.

    Size and length: of the sentences that hold the model's quote
    (``_sentences_holding``), those that state the quote's one figure in a way
    our code can read whole (``funding_facts.stated``) must all read the same,
    and none of the others may speak against it; the first is stored.
    What is printed is our reading of the page's
    sentence; none of the model's words are. Place: the model's few words,
    printed only when the page holds them letter for letter, and "remote"
    only when a sentence of the page says so."""
    facts: dict[str, str] = {}
    quotes: dict[str, list[str]] = {}
    problems: list[str] = []
    for fact, quote, read in (("size", size_quote, funding_facts.amounts),
                              ("length", length_quote, funding_facts.durations)):
        if not quote:
            continue
        figure = funding_facts.points_at(read, quote)
        if figure is None:
            problems.append(f"{fact} dropped: {fact}_quote does not hold one figure")
            continue
        found: dict[str, str] = {}   # {what we would print: the first sentence that says it}
        unread = []
        for _line_, sentence in _sentences_holding(page, quote):
            sentence = _stored(sentence)
            text = funding_facts.stated(read, figure, sentence)
            if text is None:
                unread.append(sentence)
            else:
                found.setdefault(text, sentence)
        if not found:
            problems.append(f"{fact} dropped: no sentence of the page holds {fact}_quote in a way "
                            "our code can read whole")
        elif len(found) > 1 or any(
                funding_facts.speaks_against(read, figure, s, t) for s in unread for t in found):
            problems.append(f"{fact} dropped: the sentences holding {fact}_quote differ")
        else:
            ((facts[fact], sentence),) = found.items()
            quotes[fact] = [sentence]
    where: list[str] = []
    held: list[str] = []
    if place:
        sentence = None if not _place_like(place) else _place_sentence(page, place)
        if sentence is None:
            problems.append("place dropped: no sentence of the page names it as written")
        else:
            where.append(place)
            held.append(sentence)
    if remote and len(where) == (1 if place else 0):
        # A place our code could not find is left blank whole: "Remote" alone
        # would say an in-person programme with one remote phase is remote.
        sentence = _remote_sentence(page)
        if sentence is None:
            problems.append("remote dropped: no sentence of the page says so")
        else:
            where.append("remote" if where else "Remote")
            if sentence not in held:
                held.append(sentence)
    if where:
        facts["place"], quotes["place"] = ", ".join(where), held
    return facts, quotes, problems


def _place_like(text: str) -> bool:
    """Letters and the few marks a place name is written with, starting with
    a capital, and no word of REMOTE_WORDS (that is ``remote``'s to say)."""
    return (text[0].isupper()
            and all(ch.isalpha() or ch in " ,.'’&/-" or unicodedata.category(ch)[0] == "M"
                    for ch in text)
            and REMOTE_WORDS.isdisjoint(loose_tokens(text))
            and not holds_date_or_address(text))


def _on_page(page, sentences) -> bool:
    """Does ``page`` still hold every one of ``sentences`` (as ``_stored``)?"""
    wanted = set(sentences or ())
    if not wanted:
        return False
    for line in as_page(page)._lines:
        wanted -= {_stored(line.text[a:b]) for a, b in line.sentences if b - a <= QUOTE_MAX}
        if not wanted:
            return True
    return False


# --- Name, funder and note -----------------------------------------------------------
#
# Shown to readers as the model wrote them, so none may carry a date (the one
# date printed is the deadline our code found) or an address (the link is the
# page our fetch read). A filter over common forms, run on the answer's text
# (NFKC folded first, so fullwidth forms count): it narrows, it proves nothing.


def normalise(text: str | None) -> str:
    """An answer's text as the filter reads it: NFKC, format characters
    dropped, quotes and dashes folded, case folded, whitespace collapsed."""
    return _fold(unicodedata.normalize("NFKC", text or ""))


_ORDINAL_WORDS = (r"(?:(?:twenty|thirty)[- ]?)?(?:first|second|third|fourth|fifth|sixth|seventh"
                  r"|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth"
                  r"|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth)")
_DOT = r"(?:\s?[.。]|\[\.\]|\(\.\)|\[dot\]|\(dot\)|\s+dot\s+)"
_FIELD_DATE_OR_ADDRESS = re.compile(
    # a day and a month as numbers, with no year: 27/1, 27.01.
    r"(?<![\d.,$£€¥])\d{1,2}[/.]\d{1,2}(?![\d%]|[^\W\d_])"
    # a day, any word, a year: 27 janvier 2027, 27. Januar 2027
    r"|(?<!\d)\d{1,2}(?:st|nd|rd|th|\.)?\s+(?:of\s+)?[^\W\d_]+\.?,?\s+\d{4}(?!\d)"
    # any word, a day, a year: janvier 27, 2027
    r"|[^\W\d_]+\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}(?!\d)"
    # a month, "the", a day: january the 27th
    r"|\b" + _MONTH_RE + r"\.?\s+the\s+\d"
    # a day in words beside a month: the twenty-seventh of january, may the third
    r"|\b" + _ORDINAL_WORDS + r"\s+(?:of\s+)?(?:the\s+)?" + _MONTH_RE + r"\b"
    r"|\b" + _MONTH_RE + r"\.?\s+(?:the\s+)?" + _ORDINAL_WORDS + r"\b"
    # a day of every month: the 1st of the month
    r"|\b\d{1,2}(?:st|nd|rd|th)\s+of\s+(?:the|each|every)\s+month\b"
    # an address: a scheme, www., an @, a bare domain (example.com, example .com,
    # example[.]com, example dot com, example。com)
    r"|://|\bwww" + _DOT + r"|@"
    r"|\b[^\W_]+(?:-[^\W_]+)*" + _DOT + r"[^\W\d_]{2,}\b",
    re.IGNORECASE,
)


def holds_date_or_address(text: str | None) -> bool:
    """Does ``text`` hold anything date-like (a written day and month with or
    without a year, a numeric date, the end of a named month or year) or
    address-like (the forms above)? A month with a year and no day
    ("February to June 2027", "Spring 2027") is neither; nor are "$19.2k",
    "e.g." and "U.S."."""
    norm = normalise(text)
    if not norm:
        return False
    return bool(date_like_count(norm) or _FIELD_DATE_OR_ADDRESS.search(norm))


def today_anywhere(now: datetime | None = None) -> date:
    """Today's date where it is earliest on Earth (UTC−12): a deadline before
    this has passed everywhere. A naive ``now`` is UTC."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return (now.astimezone(timezone.utc) - timedelta(hours=12)).date()


def _iso_date(value) -> date | None:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    try:
        return date.fromisoformat(str(value or "").strip())
    except ValueError:
        return None


# --- The one grammar -----------------------------------------------------------

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Read:
    """What a validated read says. ``verdict`` is ``open`` / ``closed`` /
    ``unclear`` (an own page), ``points_elsewhere``, ``not_opportunity``, or
    ``refused`` (the answer was outside the grammar: nothing in it is used).
    ``deadline`` is a date our code found written out on the page, and
    ``deadline_quote`` the sentence it found it in; ``nominated`` is the date
    the model gave, kept or not. ``open_quote`` is the sentence our code found
    for a rolling read. ``closed_by_past_date``: the model said open, and the
    read is ``closed`` only because the date it nominated (found on the page)
    has passed (``record_read`` then leaves a row whose own date is still
    ahead and still on the page as it was). ``problems`` says, in our own
    words, what was refused or dropped."""

    verdict: str
    name: str = ""
    funder: str = ""
    kind: str = ""
    note: str = ""
    deadline: date | None = None
    deadline_quote: str | None = None
    nominated: date | None = None
    rolling: bool = False
    open_quote: str | None = None
    same_as: str | None = None
    official_urls: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    closed_by_past_date: bool = False
    # The facts our code found (``find_facts``), and the page's sentences for each.
    facts: dict[str, str] = field(default_factory=dict)
    fact_quotes: dict[str, list[str]] = field(default_factory=dict)


def _control_chars(text: str) -> bool:
    """A control character other than whitespace."""
    return any(unicodedata.category(ch) == "Cc" and ch not in "\t\n\r" for ch in text)


def validate_read(
    answer, page, page_links, today: date, *, given_ids=(),
) -> Read:
    """The only reader of the model's answer (docs/funding.md, "The read").
    ``page`` is the fetched page as a ``PageText`` (plain text is read one
    text node per line).

    Two layers. The SHAPE is a strict grammar: the answer is one object with
    exactly ``ANSWER_KEYS``, every value of its type, every word from its
    list, every text within its limit, and the fields an ``own_page`` (or a
    ``points_elsewhere``) answer needs are there. Format characters (Cf) are
    stripped from every text field first; a control character refuses.
    Anything outside it refuses the whole read (``verdict == "refused"``),
    which is the MODEL's failure, never the page's (``record_read``). An
    own_page ``name`` or ``funder`` holding a date or an address
    (``holds_date_or_address``) refuses the read too: they are printed as the
    model gave them. Then the EVIDENCE, which our code finds and the model
    only points at:

    - a ``note`` holding a date or an address is dropped (the row lists with
      no note);
    - the model's ``deadline`` is a nomination: it is kept only when
      ``deadline_sentence`` finds it written out in a sentence of the page,
      and that sentence becomes ``deadline_quote``; a kept deadline already
      past everywhere (before ``today``, which is ``today_anywhere()``) makes
      the read ``closed`` (``closed_by_past_date`` when the model said
      open);
    - ``rolling`` is kept only when ``open_sentence`` finds a sentence for
      ``open_quote``, which becomes that sentence;
    - ``size_quote``, ``length_quote``, ``place`` and ``remote`` only point:
      ``find_facts`` gives the facts our code finds for them. One it can't
      find is blank, never a refusal;
    - ``same_as`` is kept only when it is one of ``given_ids``;
    - each ``official_urls`` entry is kept only when it is one of
      ``page_links`` (compared by ``url_key``), and what is kept is the
      page's own link, never the model's spelling of it.
    """
    problems: list[str] = []

    def refuse(why: str) -> Read:
        return Read("refused", problems=(*problems, why))

    if not isinstance(answer, dict):
        return refuse("the answer is not a JSON object")
    keys = set(answer)
    if keys != ANSWER_KEYS:
        missing = sorted(ANSWER_KEYS - keys)
        extra = len(keys - ANSWER_KEYS)
        parts = []
        if missing:
            parts.append("missing " + ", ".join(missing))
        if extra:
            parts.append(f"{extra} key(s) outside the grammar")
        return refuse("the answer's keys are wrong: " + "; ".join(parts))

    page_kind = answer["page"]
    if not isinstance(page_kind, str) or page_kind not in PAGE_KINDS:
        return refuse("page is not one of " + ", ".join(PAGE_KINDS))

    # Types, words and limits.
    texts: dict[str, str | None] = {}
    for key, limit in (("name", NAME_MAX), ("funder", FUNDER_MAX), ("note", NOTE_MAX),
                       ("kind", None), ("status", None), ("open_quote", QUOTE_MAX),
                       ("same_as", None), ("deadline", None), ("size_quote", QUOTE_MAX),
                       ("length_quote", QUOTE_MAX), ("place", None)):
        value = answer[key]
        if value is None:
            texts[key] = None
            continue
        if not isinstance(value, str):
            return refuse(f"{key} is neither text nor null")
        if _control_chars(value):
            return refuse(f"{key} holds a control character")
        value = " ".join(_strip_format(value).split())
        if limit is not None and len(value) > limit:
            return refuse(f"{key} is {len(value)} characters, over the limit of {limit}")
        texts[key] = value
    if texts["kind"] is not None and texts["kind"] not in KINDS:
        return refuse("kind is not one of " + ", ".join(KINDS))
    if texts["status"] is not None and texts["status"] not in STATUSES:
        return refuse("status is not one of " + ", ".join(STATUSES))
    deadline = None
    if texts["deadline"] is not None:
        if not _ISO_DATE.fullmatch(texts["deadline"]):
            return refuse("deadline is not a YYYY-MM-DD date")
        deadline = _iso_date(texts["deadline"])
        if deadline is None:
            return refuse("deadline is not a real date")
    for key in ("rolling", "remote"):
        if not isinstance(answer[key], bool):
            return refuse(f"{key} is not true or false")
    urls = answer["official_urls"]
    if not isinstance(urls, list) or not all(isinstance(u, str) for u in urls):
        return refuse("official_urls is not a list of text")
    if any(_control_chars(u) for u in urls):
        return refuse("official_urls holds a control character")
    urls = [_strip_format(u).strip() for u in urls]
    if len(urls) > OFFICIAL_URLS_MAX:
        return refuse(f"official_urls has more than {OFFICIAL_URLS_MAX} entries")

    if page_kind == "not_opportunity":
        if urls:
            return refuse("official_urls is set on a not_opportunity answer")
        return Read("not_opportunity", problems=tuple(problems))

    if page_kind == "points_elsewhere":
        if not urls:
            return refuse("points_elsewhere names no official_urls")
        links = {}
        for link in page_links or ():
            if isinstance(link, str) and is_lead_url(link):
                links.setdefault(url_key(link), link)
        kept: list[str] = []
        for n, u in enumerate(urls, 1):
            link = links.get(url_key(u))
            if link is None:
                problems.append(f"official URL #{n} is not among the page's links")
            elif link not in kept:
                kept.append(link)
        return Read("points_elsewhere", official_urls=tuple(kept), problems=tuple(problems))

    # own_page: the fields a row is made of.
    if urls:
        return refuse("official_urls is set on an own_page answer")
    for key in ("name", "funder", "kind", "status"):
        if not texts[key]:
            return refuse(f"{key} is empty on an own_page answer")
    for key in ("name", "funder"):
        if holds_date_or_address(texts[key]):
            return refuse(f"{key} holds a date or an address")
    note = texts["note"] or ""
    if holds_date_or_address(note):
        problems.append("note dropped: it held a date or an address")
        note = ""

    page = as_page(page)
    status = texts["status"]
    nominated = deadline
    deadline_quote = None
    closed_by_past_date = False
    if deadline is not None:
        deadline_quote = deadline_sentence(page, deadline)
        if deadline_quote is None:
            problems.append("deadline dropped: no sentence on the page writes that date out "
                            "as a deadline")
            deadline = None
        elif deadline < today and status != "closed":
            problems.append("the deadline has passed everywhere: read as closed")
            closed_by_past_date = status == "open"
            status = "closed"

    rolling = answer["rolling"]
    open_quote = None
    if rolling and deadline is not None:
        problems.append("rolling dropped: the read keeps a closing date")
        rolling = False
    if rolling:
        open_quote = open_sentence(page, texts["open_quote"])
        if open_quote is None:
            problems.append("rolling dropped: no dateless sentence of the page holds "
                            f"open_quote (at least {OPEN_QUOTE_MIN} characters)")
            rolling = False

    place = texts["place"]
    if place and len(place) > PLACE_MAX:
        problems.append(f"place dropped: over {PLACE_MAX} characters")
        place = None
    facts, fact_quotes, dropped = find_facts(
        page, size_quote=texts["size_quote"], length_quote=texts["length_quote"],
        place=place, remote=answer["remote"])
    problems += dropped

    same_as = texts["same_as"]
    if same_as is not None and same_as not in {str(i) for i in given_ids}:
        problems.append("same_as dropped: not among the ids given")
        same_as = None

    return Read(
        status,
        name=texts["name"], funder=texts["funder"], kind=texts["kind"],
        note=note, deadline=deadline, deadline_quote=deadline_quote, nominated=nominated,
        rolling=rolling, open_quote=open_quote, same_as=same_as,
        problems=tuple(problems), closed_by_past_date=closed_by_past_date,
        facts=facts, fact_quotes=fact_quotes,
    )


# --- State ---------------------------------------------------------------------


def state(row, today: date) -> str:
    """``dismissed``, ``closed`` or ``open`` (docs/funding.md, "State"), from
    four facts in order. Nothing writes "closed" because a date passed: a
    dated row whose deadline is before ``today`` (``today_anywhere()``) is
    closed by this rule alone."""
    if row.dismissed_at is not None:
        return "dismissed"
    if row.closed_at is not None:
        return "closed"
    if row.deadline is not None and row.deadline < today:
        return "closed"
    return "open"


def in_window(deadline, run_date: date) -> bool:
    """Is ``deadline`` inside the reminder window of the edition dated
    ``run_date``: ``run_date <= deadline <= run_date + FUNDING_REMINDER_DAYS``?"""
    d = _iso_date(deadline)
    return d is not None and run_date <= d <= run_date + timedelta(
        days=config.FUNDING_REMINDER_DAYS)


def confirmed_on(row, run_date: date) -> bool:
    """Did a read confirm ``row`` open on the editorial day ``run_date`` (its
    ``last_read_at`` falls on that Sydney date)? "This run", for the reminder
    rule: the run that assembles ``run_date``'s edition reads that morning."""
    return row.last_read_at is not None and config.editorial_today(row.last_read_at) == run_date


# --- Rechecks: which rows' own pages a run reads again (docs/funding.md) --------


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def last_tried(row) -> datetime:
    """When the row's own page was last read or tried (its first read, if
    nothing since): the routine recheck counts from here."""
    tried = [_aware(t) for t in (row.last_attempt_at, row.last_read_at) if t is not None]
    return max(tried) if tried else _aware(row.first_seen_at)


def passed_at(deadline: date) -> datetime:
    """The instant ``deadline`` has passed everywhere on Earth: the end of
    that day at UTC−12, which is 12:00 UTC the next day (``today_anywhere``
    moves past it then)."""
    return datetime(deadline.year, deadline.month, deadline.day, 12,
                    tzinfo=timezone.utc) + timedelta(days=1)


def window_read_due(row, run_date: date, today: date) -> bool:
    """1. A dated open row inside its reminder window, not yet reminded: read
    on every run until reminded, unless a read already confirmed it on
    ``run_date`` (a reminder is listed only for a row confirmed that day).
    An unannounced row in the window counts too, since its announcement will
    be its reminder."""
    return (
        state(row, today) == "open"
        and row.deadline is not None
        and row.reminded_issue_id is None
        and in_window(row.deadline, run_date)
        and not confirmed_on(row, run_date)
    )


def last_look_due(row, now: datetime) -> bool:
    """2. The last look: a row closed by the date rule alone (its deadline
    past everywhere; no ``closed_at``, not dismissed) whose page nobody has
    read or tried since that date passed. One read, which re-opens the row
    only by finding a later date (an extension); otherwise it stays closed."""
    return (
        row.dismissed_at is None
        and row.closed_at is None
        and row.deadline is not None
        and row.deadline < today_anywhere(now)
        and last_tried(row) < passed_at(row.deadline)
    )


def facts_due(row) -> bool:
    """A row first read before a read looked for its size, length and place
    (``fact_quotes`` NULL), whose last try was a read that confirmed it. One
    early read: whatever comes of it, this is then False (a confirming read
    writes ``fact_quotes``; any other leaves ``last_attempt_at`` later than
    ``last_read_at``) and the row waits its period like any other."""
    return (row.fact_quotes is None and row.last_read_at is not None
            and (row.last_attempt_at is None
                 or _aware(row.last_attempt_at) <= _aware(row.last_read_at)))


def routine_due(row, now: datetime, today: date) -> bool:
    """3. Every open row, dated or undated, once ``FUNDING_RECHECK_DAYS`` ×
    (``read_failures`` + 1) have passed since its page was last read or
    tried (``last_tried``). So a page whose reads keep failing is tried at
    ever longer gaps, and a failed model call, which stamps the attempt but
    counts no failure, waits one period like a read. A row never read for
    its size, length and place is due at once, once (``facts_due``)."""
    if state(row, today) != "open":
        return False
    if facts_due(row):
        return True
    step = timedelta(days=config.FUNDING_RECHECK_DAYS) * ((row.read_failures or 0) + 1)
    return now >= last_tried(row) + step


def lead_is_due(lead: FundingLead | None, opportunity_state: str | None,
                now: datetime) -> bool:
    """Is a lead with this ``url_key`` read (again)? docs/funding.md, "Leads":
    a new URL, yes; a ``pending`` one (found, never read), yes; an
    ``unreadable`` one until ``LEAD_ATTEMPTS_MAX`` attempts, and once those
    are spent, once more each time it turns up again at least
    ``FUNDING_RECHECK_DAYS`` after its last attempt (a page down three
    mornings running may be up the next week); an ``unclear`` one once
    ``FUNDING_RECHECK_DAYS`` have passed since its read (a page that gave no
    sign either way may say more next week); a ``closed`` one, or one whose
    opportunity has since closed, once ``FUNDING_LEAD_RETRY_DAYS`` have
    passed. Everything else (not an opportunity, points elsewhere, an open or
    dismissed opportunity) is settled.

    Only a lead that turns up again is asked this about a spent attempt
    count: the run carries an unreadable lead to its next run only while it
    has attempts left (``pipeline/funding._carried_leads``)."""
    if lead is None:
        return True
    if lead.outcome == "pending":
        return True
    if lead.outcome == "unreadable":
        if (lead.attempts or 0) < LEAD_ATTEMPTS_MAX:
            return True
        wait = config.FUNDING_RECHECK_DAYS
    elif lead.outcome == "unclear":
        wait = config.FUNDING_RECHECK_DAYS
    elif lead.outcome == "closed" or (lead.outcome == "open" and opportunity_state == "closed"):
        wait = config.FUNDING_LEAD_RETRY_DAYS
    else:
        return False
    read_at = lead.read_at or lead.first_seen_at
    return now >= _aware(read_at) + timedelta(days=wait)


# --- What happens to a read -----------------------------------------------------


@dataclass
class Recorded:
    """What :func:`record_read` did: the lead's ``outcome``, the row it made
    or matched (or None), and the official URLs a ``points_elsewhere`` page
    named (each to become a lead)."""

    outcome: str
    row: FundingOpportunity | None = None
    created: bool = False
    official_urls: tuple[str, ...] = ()
    # An announced row's size, length and place were read for the first time.
    facts_filled: bool = False


async def _rows_for_keys(session: AsyncSession, keys: set[str]) -> list[FundingOpportunity]:
    return list((await session.execute(
        select(FundingOpportunity).where(FundingOpportunity.url_key.in_(keys))
        .order_by(FundingOpportunity.first_seen_at, FundingOpportunity.id)
    )).scalars().all())


async def rows_to_recheck(session: AsyncSession) -> list[FundingOpportunity]:
    """Every row no read closed and nobody dismissed, oldest first: the open
    ones and those closed by their date alone (the recheck kinds pick from
    these)."""
    return list((await session.execute(
        select(FundingOpportunity)
        .where(FundingOpportunity.dismissed_at.is_(None), FundingOpportunity.closed_at.is_(None))
        .order_by(FundingOpportunity.first_seen_at, FundingOpportunity.id)
    )).scalars().all())


async def open_rows(session: AsyncSession, today: date | None = None) -> list[FundingOpportunity]:
    """Every open row, oldest first."""
    today = today or today_anywhere()
    return [r for r in await rows_to_recheck(session) if state(r, today) == "open"]


async def same_as_rows(session: AsyncSession, today: date, limit: int) -> list[FundingOpportunity]:
    """The rows a read is shown for ``same_as``: the open ones and the
    dismissed ones, newest first, at most ``limit``. A dismissed one is shown
    so that its opportunity, found again at another address, is recognised
    and never listed again (``record_read``)."""
    rows = (await session.execute(
        select(FundingOpportunity)
        .where(or_(FundingOpportunity.dismissed_at.is_not(None),
                   FundingOpportunity.closed_at.is_(None)))
        .order_by(FundingOpportunity.first_seen_at.desc(), FundingOpportunity.id)
    )).scalars().all()
    return [r for r in rows if state(r, today) in ("open", "dismissed")][:max(0, limit)]


async def get_lead(session: AsyncSession, url: str) -> FundingLead | None:
    return (await session.execute(
        select(FundingLead).where(FundingLead.url_key == url_key(url))
    )).scalar_one_or_none()


async def note_lead(
    session: AsyncSession, url: str, *, source: str, outcome: str,
    opportunity: FundingOpportunity | None = None, now: datetime, attempted: bool = True,
) -> FundingLead:
    """Write a lead's outcome (insert or update by ``url_key``). ``attempted``
    counts a read; a ``pending`` lead is noted without one."""
    if outcome not in LEAD_OUTCOMES:
        raise ValueError(f"unknown lead outcome {outcome!r}")
    lead = await get_lead(session, url)
    if lead is None:
        lead = FundingLead(
            url_key=url_key(url), url=url.strip(), source=source if source in LEAD_SOURCES
            else "ingest", outcome=outcome, attempts=0, first_seen_at=now,
        )
        session.add(lead)
    lead.outcome = outcome
    if opportunity is not None:
        lead.opportunity_id = opportunity.id
    if attempted:
        lead.attempts = (lead.attempts or 0) + 1
        lead.read_at = now
    await session.flush()
    return lead


async def add_pending_lead(session: AsyncSession, url: str, *, source: str,
                           now: datetime) -> bool:
    """Remember a URL to read on a later run (an official page a read pointed
    at, which the run had no budget left for). False when its ``url_key`` is
    already a lead: the seen-set decides that one."""
    if not is_lead_url(url) or await get_lead(session, url) is not None:
        return False
    await note_lead(session, url, source=source, outcome="pending", now=now, attempted=False)
    return True


def attempted(row: FundingOpportunity, now: datetime) -> None:
    """The row's own page was tried and no read came of it through no fault
    of the page (our model call failed, its answer was refused, or our own
    code faulted): the attempt is stamped, so the routine recheck waits a
    period, and no failure is counted."""
    row.last_attempt_at = now


def _fail(row: FundingOpportunity, now: datetime, notes: list[str]) -> None:
    """One more failed read of the row's own page: at READ_FAILURES_GONE an
    undated row closes as page_gone; a dated one just closes by its date."""
    row.read_failures = (row.read_failures or 0) + 1
    if row.deadline is None and row.read_failures >= READ_FAILURES_GONE:
        row.closed_at = now
        row.closed_reason = "page_gone"
        logger.warning("funding: opportunity %s closed as page_gone after %d failed reads",
                       row.id, row.read_failures)
        notes.append(
            f"opportunity {row.id} closed as page_gone: {row.read_failures} reads of "
            "its page failed in a row, so it left /grants' open list"
        )


def _set_deadline(row: FundingOpportunity, read: Read, page: PageText, now: datetime,
                  notes: list[str]) -> None:
    """An open read of the row's own page (docs/funding.md, the table of
    cases): a kept deadline replaces the old one with the sentence our code
    found (a different date sends the old one to ``deadline_history``; a
    reminder already sent is re-armed when the new date is later). Otherwise
    (no date nominated, or one our code could not find) the old date stays
    only while ``deadline_sentence`` still finds it on the page, its sentence
    refreshed: the row's date is what our code can find, never what the model
    said. One odd answer from the model must not strip a date whose sentence
    is still there, least of all on the read its reminder waits for."""
    old, old_quote = row.deadline, row.deadline_quote
    if read.deadline is not None:
        new, new_quote = read.deadline, read.deadline_quote
    elif old is not None and (found := deadline_sentence(page, old)) is not None:
        new, new_quote = old, found
    else:
        new, new_quote = None, None
    if new != old:
        history = list(row.deadline_history or [])
        history.append({"deadline": old.isoformat() if old else "", "quote": old_quote or "",
                        "seen_at": now.isoformat()})
        row.deadline_history = history
        if (row.reminded_issue_id is not None and old is not None and new is not None
                and new > old):
            row.reminded_issue_id = None
        if row.announced_issue_id is not None:
            was = f"{old:%d %b %Y}" if old else "no date"
            now_says = f"{new:%d %b %Y}" if new else "no date it states"
            notes.append(
                f"opportunity {row.id}'s closing date moved from {was} to {now_says} after "
                "it was announced; /grants shows the new one, the sent edition keeps its own"
            )
    row.deadline = new
    if new is not None:
        row.deadline_quote = new_quote
        row.rolling = False   # a dated row is not rolling: every surface prints the date
    else:
        row.rolling = read.rolling
        row.deadline_quote = read.open_quote if read.rolling else None


def _still_reads(fact: str, text: str, sentences: list[str]) -> bool:
    """Does today's grammar still read a held size or length from its
    sentence? So a figure read wrongly goes at the next read once the grammar
    is put right, instead of standing until its page changes."""
    read = {"size": funding_facts.amounts, "length": funding_facts.durations}.get(fact)
    return read is None or any(
        text == f.text() == funding_facts.stated(read, f.figures, sentences[0])
        for f in read(sentences[0]))


def _says_more(row: FundingOpportunity) -> bool:
    """Does the row's note give a sum, or a length of time, the row has no
    size, or no length, for? Loose on purpose: a note kept is only longer."""
    note = row.note or ""
    return bool((not row.size and re.search(r"[$€£¥₹₩]|\b[A-Z]{3}\s?[0-9]", note))
                or (not row.length and re.search(
                    r"(?:[0-9]|\b(?:" + "|".join(funding_facts.NUMBER_WORDS)
                    + r"))[\s\-‐‑–](?:day|week|month|year)", note, re.IGNORECASE)))


def _set_facts(row: FundingOpportunity, read: Read, page: PageText, notes: list[str]) -> bool:
    """An open read of the row's own page: its size, length and place. A
    fact we hold stands while the page still holds every sentence it was
    read from (and our code still reads it there: ``_still_reads``), so what a
    reader sees moves when the page does and never because the model pointed
    somewhere else this week; otherwise the read's own, or none. The read that first looks for them also replaces the note,
    which until then was asked to carry the size and the length too, unless
    the note gives one our code did not find (``_says_more``).
    Returns whether this was that read, on an announced row."""
    first = row.fact_quotes is None
    quotes: dict[str, list[str]] = {}
    for fact in FACTS:
        old, sentences = getattr(row, fact), (row.fact_quotes or {}).get(fact)
        if old and _on_page(page, sentences) and _still_reads(fact, old, sentences):
            quotes[fact] = sentences
            continue
        new = read.facts.get(fact)
        if new:
            quotes[fact] = read.fact_quotes[fact]
        if not first and new != old and row.announced_issue_id is not None:
            # No value in it: a place is a page's own words, and the notes are
            # read by the revise editor as ours.
            notes.append(f"opportunity {row.id}'s {fact} on /grants "
                         f"{'changed' if new else 'was removed'} on this read of its page")
        setattr(row, fact, new)
    row.fact_quotes = quotes
    if first and read.note and not _says_more(row):
        row.note = read.note
    return first and row.announced_issue_id is not None


async def record_read(
    session: AsyncSession, read: Read | None, *, url: str, final_url: str | None = None,
    page: PageText | str = "", source: str | None = None, now: datetime | None = None,
    row: FundingOpportunity | None = None, last_look: bool = False,
    notes: list[str] | None = None,
) -> Recorded:
    """Apply one read to the table: docs/funding.md, "What happens to a read".

    ``read`` is :func:`validate_read`'s answer, or None when the page could
    not be read (the fetch failed, or the page now leads to another row's
    page). ``url`` is the address we asked for and ``final_url`` where the
    fetch ended. ``source`` is the lead's source for a lead read (its outcome
    is written to ``funding_leads``), None for a recheck. ``page`` is the
    whole fetched page (an open read with no date keeps the row's old date
    only while ``deadline_sentence`` still finds it there).

    A read the grammar refused is the model's failure, not the page's: the
    attempt is stamped on the row (no failure counted, nothing closed) and a
    lead is ``unreadable`` with its attempt counted. So is a read closed only
    by a past date the model nominated while it said open
    (``Read.closed_by_past_date``), when it reads an open row's own page
    whose own date is still ahead and ``deadline_sentence`` still finds it;
    in every other case such a read closes as any closed read does.

    ``row`` is the row a recheck read: the read is of its own page, wherever
    the fetch ended. Without it (a lead), the row whose own page this is is
    the open row with the ``url_key`` of either address. ``last_look`` (a
    recheck of a row closed by its date): only a kept deadline later than the
    old one by at most ``FUNDING_EXTENSION_MAX_DAYS`` (an extension) changes
    the row, which then re-opens; anything else leaves it closed, and next
    year's round arrives as a new row through the leads.

    Only a read of a row's own page changes the row. A ``same_as`` match says
    only that this page is about a row we hold, so no second row is made for
    it: an open row is left to reads of its own page, because the date and
    the link a reader gets must come from the same page, and a dismissed one
    settles the lead as ``dismissed``.

    The notes this files for the reviewer (a row closed as page_gone, an
    announced date that moved) go into ``notes`` when it is given, for a
    caller to file once its own savepoint has held; otherwise they are filed
    here.
    """
    collected: list[str] = []
    rec = await _apply_read(
        session, read, url=url, final_url=final_url, page=as_page(page), source=source,
        now=now or datetime.now(timezone.utc), row=row, last_look=last_look, notes=collected)
    if notes is None:
        for message in collected:
            note_anomaly("funding", message)
    else:
        notes.extend(collected)
    return rec


async def _apply_read(
    session: AsyncSession, read: Read | None, *, url: str, final_url: str | None,
    page: PageText, source: str | None, now: datetime, row: FundingOpportunity | None,
    last_look: bool, notes: list[str],
) -> Recorded:
    today = today_anywhere(now)

    async def done(outcome: str, row=None, created=False, urls=()) -> Recorded:
        if source is not None:
            await note_lead(session, url, source=source, outcome=outcome, opportunity=row, now=now)
        return Recorded(outcome, row, created, tuple(urls))

    async def confirmed(own: FundingOpportunity) -> Recorded:
        own.last_read_at = now
        own.read_failures = 0
        _set_deadline(own, read, page, now, notes)
        filled = _set_facts(own, read, page, notes)
        await session.flush()
        rec = await done("open", own)
        rec.facts_filled = filled
        return rec

    if row is not None:
        own: FundingOpportunity | None = row
    else:
        keys = {url_key(url)} | ({url_key(final_url)} if final_url else set())
        rows = await _rows_for_keys(session, keys)
        # A dismissed row's page: nothing happens, ever.
        if any(r.dismissed_at is not None for r in rows):
            return await done("dismissed")
        own = next((r for r in rows if state(r, today) == "open"), None)
    if own is not None:
        own.last_attempt_at = now
    verdict = None if read is None else read.verdict

    if verdict == "refused":
        # The model's answer was outside the grammar: its failure, not the
        # page's. The attempt is stamped above; nothing is counted against.
        await session.flush()
        return await done("unreadable", own)

    if (verdict == "closed" and read.closed_by_past_date and own is not None
            and own.deadline is not None and own.deadline >= today
            and deadline_sentence(page, own.deadline) is not None):
        # The model said open but nominated a date already past ("Last year's
        # round closed on 1 March 2026"), while the row's own date is still
        # ahead and still written on its page: the model's inconsistency, not
        # the page closing. Like a refused read: the attempt is stamped above,
        # nothing changes, and it confirms nothing.
        await session.flush()
        return await done("unreadable", own)

    if last_look and own is not None:
        extension = timedelta(days=config.FUNDING_EXTENSION_MAX_DAYS)
        if (verdict == "open" and read.deadline is not None and own.deadline is not None
                and own.deadline < read.deadline <= own.deadline + extension):
            return await confirmed(own)
        await session.flush()
        return await done(verdict or "unreadable", own)

    if read is None:  # the page could not be read
        if own is not None:
            _fail(own, now, notes)
        return await done("unreadable", own)

    if verdict in ("points_elsewhere", "not_opportunity", "unclear"):
        if own is not None:
            _fail(own, now, notes)  # its own page no longer gives its own account
        return await done(verdict, own, urls=read.official_urls
                          if verdict == "points_elsewhere" else ())

    if own is None and read.same_as is not None:
        try:
            sid = uuid.UUID(read.same_as)
        except ValueError:
            sid = None
        same = await session.get(FundingOpportunity, sid) if sid else None
        same_state = state(same, today) if same is not None else None
        if same_state == "dismissed":
            return await done("dismissed", same)
        if same_state == "open":
            return await done(verdict, same)

    if verdict == "closed":
        if own is not None:
            own.closed_at = now
            own.closed_reason = "page_closed"
        return await done("closed", own)

    # verdict == "open"
    if own is not None:
        return await confirmed(own)
    new = FundingOpportunity(
        url=(final_url or url).strip(), url_key=url_key(final_url or url),
        name=read.name, funder=read.funder, kind=read.kind, note=read.note,
        deadline=read.deadline,
        deadline_quote=read.deadline_quote if read.deadline else (
            read.open_quote if read.rolling else None),
        rolling=read.rolling, first_seen_at=now, last_read_at=now, last_attempt_at=now,
        read_failures=0,
        **{fact: read.facts.get(fact) for fact in FACTS}, fact_quotes=dict(read.fact_quotes),
    )
    session.add(new)
    await session.flush()
    return await done("open", new, created=True)


async def close_stale(session: AsyncSession, now: datetime | None = None) -> list[FundingOpportunity]:
    """Close every undated open row no read has confirmed open for
    ``FUNDING_STALE_DAYS`` (``closed_reason = "stale"``)."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=config.FUNDING_STALE_DAYS)
    closed = []
    for row in await open_rows(session, today_anywhere(now)):
        if row.deadline is None and _aware(row.last_read_at or row.first_seen_at) < cutoff:
            row.closed_at = now
            row.closed_reason = "stale"
            closed.append(row)
    if closed:
        await session.flush()
    return closed


# --- What goes in an edition -----------------------------------------------------


class Listing(NamedTuple):
    row: FundingOpportunity
    why: str  # "new" | "closing"


async def select_for_edition(
    session: AsyncSession, run_date: date, *, now: datetime | None = None,
) -> list[Listing]:
    """The edition's lines, a pure read of the table (docs/funding.md, "What
    goes in an edition"): first listings (open, never announced, undated or
    closing on or after ``run_date``; soonest deadline first, at most
    ``FUNDING_MAX_NEW``), then closing reminders (announced in an earlier
    SENT edition, not yet reminded, closing inside the window, confirmed
    today). A never-announced row already inside its window is listed only
    when confirmed today too, since its announcement is its reminder.
    ``now`` (default: the clock) dates "past everywhere" for ``state``."""
    today = today_anywhere(now)
    new, closing = [], []
    for row in await open_rows(session, today):
        why = listing_why(row, run_date, today)
        if why == "new":
            new.append(row)
        elif why == "closing":
            closing.append(row)
    new.sort(key=lambda r: (r.deadline is None, r.deadline or date.max,
                            _aware(r.first_seen_at), r.name.lower()))
    closing.sort(key=lambda r: (r.deadline, r.name.lower()))
    return ([Listing(r, "new") for r in new[:config.FUNDING_MAX_NEW]]
            + [Listing(r, "closing") for r in closing])


def listing_why(row: FundingOpportunity, run_date: date, today: date) -> str | None:
    """The line ``row`` earns in the edition dated ``run_date``: ``"new"``
    (open, never announced, not closing before ``run_date``, and confirmed
    that day when its deadline is already inside the window), ``"closing"``
    (announced, not yet reminded, closing inside the window, confirmed that
    day), or None. The one rule ``select_for_edition`` and the revise
    editor's reads (``pipeline/funding.read_for_editor``) both list by."""
    if state(row, today) != "open":
        return None
    if row.deadline is not None and row.deadline < run_date:
        return None
    window = in_window(row.deadline, run_date)
    if row.announced_issue_id is None:
        return None if window and not confirmed_on(row, run_date) else "new"
    if row.reminded_issue_id is None and window and confirmed_on(row, run_date):
        return "closing"
    return None


def snapshot(listings) -> list[dict]:
    """``select_for_edition``'s answer as the ``Issue.funding`` list."""
    return [
        {
            "opportunity_id": str(row.id), "why": why, "name": row.name,
            "funder": row.funder, "kind": row.kind, "note": row.note or "",
            "url": row.url, "deadline": row.deadline.isoformat() if row.deadline else "",
            "rolling": bool(row.rolling), "deadline_quote": row.deadline_quote or "",
            **{fact: getattr(row, fact) or "" for fact in FACTS},
            "fact_quotes": dict(row.fact_quotes or {}),
        }
        for row, why in listings
    ]


def line_index(issue: Issue, row_id) -> int | None:
    """Where ``issue.funding`` lists the opportunity ``row_id``, or None."""
    for i, e in enumerate(issue.funding if isinstance(issue.funding, list) else []):
        if isinstance(e, dict) and str(e.get("opportunity_id")) == str(row_id):
            return i
    return None


def put_line(issue: Issue, row: FundingOpportunity, why: str) -> None:
    """``row``'s line in ``issue.funding`` as the row now stands: its line
    rewritten in place (its ``why`` given here), or added at the end of its
    kind (first listings before reminders, as ``select_for_edition`` orders
    them). Only an unsent edition's snapshot is ever rewritten: a sent one
    says what it said."""
    entries = list(issue.funding) if isinstance(issue.funding, list) else []
    line = snapshot([Listing(row, why)])[0]
    at = line_index(issue, row.id)
    if at is not None:
        entries[at] = line
    elif why == "new":
        at = next((i for i, e in enumerate(entries)
                   if isinstance(e, dict) and e.get("why") == "closing"), len(entries))
        entries.insert(at, line)
    else:
        entries.append(line)
    issue.funding = entries


def take_line(issue: Issue, row_id) -> bool:
    """Take the opportunity ``row_id``'s line out of this (unsent) edition
    only, the row untouched: what a read that finds it closed does. True when
    there was one."""
    at = line_index(issue, row_id)
    if at is None:
        return False
    entries = list(issue.funding)
    del entries[at]
    issue.funding = entries or None
    return True


async def mark_listed(session: AsyncSession, issue: Issue) -> None:
    """The SENT stamps (``digest.send_issue``, beside
    ``mark_carded_items_included``; never a dry run or a test send). A first
    listing stamps ``announced_issue_id``, and ``reminded_issue_id`` too when
    the deadline it showed is already inside the window (the announcement
    is the reminder); a closing line stamps ``reminded_issue_id``. A stamp is
    written only when NULL, in the UPDATE itself."""
    entries = issue.funding if isinstance(issue.funding, list) else []
    for e in entries:
        if not isinstance(e, dict):
            continue
        try:
            oid = uuid.UUID(str(e.get("opportunity_id")))
        except ValueError:
            continue
        stamps = ["reminded_issue_id"] if e.get("why") == "closing" else ["announced_issue_id"]
        if e.get("why") != "closing" and in_window(e.get("deadline"), issue.run_date):
            stamps.append("reminded_issue_id")
        for column in stamps:
            col = getattr(FundingOpportunity, column)
            await session.execute(
                update(FundingOpportunity)
                .where(FundingOpportunity.id == oid, col.is_(None))
                .values({col: issue.id})
            )


class Removed(list):
    """:func:`remove_lines`' answer: the removed entries, a list in the
    edition's order (what callers iterate), and ``sent_run_dates``: for each
    removed opportunity id that a SENT edition other than this one still
    lists, those editions' run dates, oldest first. A sent edition is never
    changed here: its line stands until a correction to it removes it."""

    def __init__(self, entries=(), sent_run_dates: dict[str, list[date]] | None = None):
        super().__init__(entries)
        self.sent_run_dates: dict[str, list[date]] = sent_run_dates or {}


# The editions a removal also takes the line out of: every one not yet sent
# (a held one included). SENT is never touched; EXPIRED is never shown.
_UNSENT = (IssueStatus.DRAFT, IssueStatus.ASSEMBLED, IssueStatus.IN_REVIEW)


def _without(entries, ids: set[str]) -> list:
    return [e for e in entries
            if not (isinstance(e, dict) and str(e.get("opportunity_id")) in ids)]


async def remove_lines(
    session: AsyncSession, issue: Issue, ids, *, now: datetime | None = None,
) -> Removed:
    """Take the lines naming ``ids`` out of ``issue.funding`` and dismiss
    their rows: the one removal a person can make (docs/funding.md,
    "Removing a line"), shared by the revise pass and a correction to a sent
    edition, each in its own commit. Removal means the opportunity: the same
    lines also leave every other edition not yet sent, and the row is never
    read, listed in a new edition or shown on /grants again.

    ``issue.funding`` becomes a new list, or null once emptied (no surface
    draws a heading over nothing); so does each other edition's that lists a
    removed row and is unsent (``_UNSENT``) when its UPDATE runs.

    The unsent editions that list a removed row are read ``FOR UPDATE``
    (Postgres; a no-op on SQLite, which has one writer at a time), found by
    an unlocked read first so no other edition is ever waited for: a send
    that claimed one first (its
    claim holds the row until its commit, after delivery) is waited for, and
    the row is then no longer unsent, so it is left as sent; one that tries
    to claim after waits for this commit. The status stays in each UPDATE's
    WHERE all the same. Only then are the SENT editions read (no lock:
    nothing turns a SENT edition back), so one found SENT at its UPDATE is
    among them, and the rows dismissed last, so a send waited for here never
    waits on them in turn (its stamps touch the rows it lists). Each named
    row's ``dismissed_at`` is set when it is not already. An id the edition
    does not list changes nothing. Returns the removed entries, in the
    edition's order, with the run dates of the SENT editions that still list
    them, oldest first (``Removed``)."""
    wanted = set()
    for i in ids or ():
        try:
            wanted.add(str(uuid.UUID(str(i))))
        except ValueError:
            continue
    entries = issue.funding if isinstance(issue.funding, list) else []
    removed = [e for e in entries
               if isinstance(e, dict) and str(e.get("opportunity_id")) in wanted]
    if not removed:
        return Removed()
    gone = {str(e["opportunity_id"]) for e in removed}
    issue.funding = _without(entries, gone) or None

    def listing(funding_list) -> set[str]:
        if not isinstance(funding_list, list):
            return set()
        return {str(e.get("opportunity_id")) for e in funding_list if isinstance(e, dict)} & gone

    unsent = select(Issue.id, Issue.funding).where(
        Issue.id != issue.id, Issue.status.in_(_UNSENT)).order_by(Issue.run_date, Issue.id)
    # Which unsent editions list a removed row (no lock), then only those,
    # locked and read again: a removal never waits on a send of an edition
    # the line is not in, and two removals lock in one order.
    listed = [other_id for other_id, funding_list in (await session.execute(unsent)).all()
              if listing(funding_list)]
    if listed:
        for other_id, funding_list in (await session.execute(
            unsent.where(Issue.id.in_(listed)).with_for_update()
        )).all():
            if listing(funding_list):
                await session.execute(
                    update(Issue)
                    .where(Issue.id == other_id, Issue.status.in_(_UNSENT))
                    .values(funding=_without(funding_list, gone) or None)
                )
    sent: dict[str, list[date]] = {}
    for run_date, funding_list in (await session.execute(
        select(Issue.run_date, Issue.funding)
        .where(Issue.id != issue.id, Issue.status == IssueStatus.SENT)
        .order_by(Issue.run_date, Issue.id)
    )).all():
        for oid in sorted(listing(funding_list)):
            sent.setdefault(oid, []).append(run_date)
    now = now or datetime.now(timezone.utc)
    for oid in sorted(gone):
        row = await session.get(FundingOpportunity, uuid.UUID(oid))
        if row is not None and row.dismissed_at is None:
            row.dismissed_at = now
    await session.flush()
    return Removed(removed, sent)


# --- The public query ---------------------------------------------------------------


# --- The revise editor's words (docs/funding.md, "The editor's changes") ------------

# The fields the revise editor may reword: the read's display text, which no
# check of ours proves either. The date, the size, the length, the place and
# the link come only from a read of the page (``pipeline/funding.read_for_editor``).
EDITABLE = ("name", "funder", "kind", "note")
_EDIT_LIMITS = {"name": NAME_MAX, "funder": FUNDER_MAX, "note": NOTE_MAX}


def editor_text(key: str, value) -> tuple[str | None, str | None]:
    """``(text, None)`` when the editor's new ``key`` passes the read's own
    rules for that field (text, no control character, format characters
    stripped and spaces collapsed, within its limit, a ``kind`` from
    ``KINDS``, no date or address in a name, funder or note; only a note may
    be empty), else ``(None, why)`` in our words."""
    if key not in EDITABLE:
        return None, f"{key} is not a field the editor may change"
    if not isinstance(value, str):
        return None, f"{key} is not text"
    if _control_chars(value):
        return None, f"{key} holds a control character"
    text = " ".join(_strip_format(value).split())
    if key == "kind":
        return (text, None) if text in KINDS else (None, "kind is not one of " + ", ".join(KINDS))
    if not text and key != "note":
        return None, f"{key} is empty"
    if len(text) > _EDIT_LIMITS[key]:
        return None, f"{key} is over the limit of {_EDIT_LIMITS[key]} characters"
    if holds_date_or_address(text):
        return None, f"{key} holds a date or an address"
    return text, None


async def _edited_row(session: AsyncSession, entry: dict) -> FundingOpportunity | None:
    """The row an ``edit`` entry names: by ``id``, or by ``url``, the row
    whose own page that is (a dismissed one first, so it is refused; then an
    open one; then the latest closed one)."""
    if "id" in entry:
        try:
            return await session.get(FundingOpportunity, uuid.UUID(str(entry["id"])))
        except ValueError:
            return None
    rows = await _rows_for_keys(session, {url_key(entry.get("url"))})
    today = today_anywhere()
    rows.sort(key=lambda r: ({"dismissed": 0, "open": 1}.get(state(r, today), 2),
                             -_aware(r.first_seen_at).timestamp()))
    return rows[0] if rows else None


async def edit_rows(session: AsyncSession, issue: Issue, edits) -> None:
    """Apply the revise editor's ``edit`` entries (``{"id": <uuid>}`` or
    ``{"url": <its page>}``, and ``field: text, ...``, each already passed
    by ``editor_text``): the row takes the
    new words, so ``/grants`` shows them, and so does this edition's line
    when it lists the opportunity. A SENT edition keeps its own words (a
    ``Correction:`` changes those), and another unsent one keeps its line as
    assembled. A dismissed or unknown id changes nothing. Each change is
    logged with its before and after (the way back is another reply, or the
    old words from the journal), and one note says what changed, by id and
    field names only: the words are a page's and the editor's, and the
    revise editor reads the notes as ours."""
    done: set = set()
    for n, e in enumerate(edits or [], 1):
        row = await _edited_row(session, e)
        if row is None or row.dismissed_at is not None or row.id in done:
            note_anomaly("funding", f"the revise editor's funding change {n} was not made: "
                         + ("it names no opportunity we hold" if row is None else
                            f"opportunity {row.id} was removed earlier, and a removed "
                            "opportunity stays off" if row.dismissed_at is not None else
                            f"it is a second change to opportunity {row.id}"))
            continue
        done.add(row.id)
        changed = [k for k in EDITABLE if k in e and e[k] != (getattr(row, k) or "")]
        if not changed:
            continue
        for k in changed:
            logger.info("funding: the editor changed opportunity %s's %s from %r to %r",
                        row.id, k, getattr(row, k), e[k])
            setattr(row, k, e[k])
        listed = line_index(issue, row.id)
        if listed is not None:
            put_line(issue, row, issue.funding[listed].get("why") or "new")
        note_anomaly(
            "funding",
            f"opportunity {row.id}'s {' and '.join(changed)} reworded by the revise "
            "editor: /grants shows the new words"
            + (", and so does this edition's line" if listed is not None else "")
            + (", and the editions already sent keep theirs"
               if row.announced_issue_id is not None else ""),
        )
    await session.flush()


def closed_on(row) -> date | None:
    """When a closed row closed: its ``closed_at`` (UTC date), else its deadline."""
    if row.closed_at is not None:
        return _aware(row.closed_at).date()
    return row.deadline


async def public_rows(
    session: AsyncSession, *, now: datetime | None = None,
) -> tuple[list, list]:
    """``(open_rows, closed_rows)`` for /grants: rows whose announcing edition
    passes ``visibility``'s rule (so nothing reaches the site that did not
    first go out in a reviewed edition), never a dismissed one; open ones by
    closing date (undated last), closed ones of the last 12 months, newest
    first."""
    rows = (await session.execute(
        select(FundingOpportunity)
        .join(Issue, Issue.id == FundingOpportunity.announced_issue_id)
        .where(*visible_conditions(), FundingOpportunity.dismissed_at.is_(None))
    )).scalars().all()
    today = today_anywhere(now)
    since = today - timedelta(days=365)
    opened = [r for r in rows if state(r, today) == "open"]
    closed = [r for r in rows if state(r, today) == "closed" and (closed_on(r) or today) >= since]
    opened.sort(key=lambda r: (r.deadline is None, r.deadline or date.max, r.name.lower()))
    closed.sort(key=lambda r: (closed_on(r) or date.min, r.name.lower()), reverse=True)
    return opened, closed
