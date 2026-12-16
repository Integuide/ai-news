"""Funding and Fellowships: the daily step (docs/funding.md).

Runs after scoring and before assembly (``pipeline/run.py``), so the edition
assembled next can list what this run read. In order:

1. close undated rows nothing has confirmed for ``FUNDING_STALE_DAYS``;
2. the rechecks, every one a full read of the row's own page: rows inside
   their reminder window and not yet reminded (every run until reminded);
   rows closed by their date alone and not looked at since (the last look,
   which re-opens one only on a later date); then every open row whose
   ``FUNDING_RECHECK_DAYS`` × (failures + 1) came round;
3. the leads: our own ingest's (items of the last 48 hours matching
   ``funding.LEAD_PATTERN``), then the scout's (a scheduled run with
   ``FUNDING_SCOUT_ENABLED`` only). Leads left over from an earlier run (a
   page a read pointed at, an unreadable page's next attempt) go first within
   their source.

When this interpreter's html.parser fails its self-check
(``parser_reads_like_a_browser``), only step 1 runs, and an anomaly says so.

A "read" is one fetch of the page by our own guarded fetch plus ONE model
call; ``FUNDING_MAX_READS`` model calls a run is the feature's whole spend
ceiling. A page whose text is under ``FUNDING_MIN_PAGE_CHARS`` gets no model
call (unreadable, the attempt counted). A lead found but not read for want of
budget or time is kept as ``pending`` and read first next run. Each page's
work runs in its own SAVEPOINT: a fault in our code costs that page, with a
note and its attempt stamped, and the step goes on. Each fetch, model call
and shortlink resolution is cut at its ceiling or at what is left of
``STEP_TIME_BUDGET_S``.

Nothing here decides what a read means: ``funding.validate_read`` takes the
model's answer and finds the evidence for it in the WHOLE fetched page, and
``funding.record_read`` applies it.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config, funding
from ai_news.anomalies import note_anomaly
from ai_news.llm.prompts import FUNDING_SAME_AS_MAX
from ai_news.models import FundingLead, FundingOpportunity, Item
from ai_news.pipeline import itemops
from ai_news.sources.base import parse_status_url, resolve_short_urls, strip_tracking_params

logger = logging.getLogger(__name__)

# Ingest items this recent are lead candidates.
LEAD_WINDOW = timedelta(hours=48)
# Fetches a run may make, model call or not: a page that fails to load costs
# no model call but up to a minute, so this bounds the step's time on a day
# of dead links.
FETCHES_PER_READ = 3
# A run stops starting new pages after this long, and every call is cut at
# what is left of it: the step sits on the morning's critical path, before
# assembly. What it did not reach waits.
STEP_TIME_BUDGET_S = 8 * 60
_X_HOSTS = frozenset({"x.com", "twitter.com", "mobile.twitter.com", "www.twitter.com",
                      "www.x.com", "t.co"})
_TEXT_URL = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)


# --- The page as lines of text nodes, and its links ------------------------------------
#
# html.parser, which is linear on any input: the regexes this replaced took
# 349 s on 512 KB of unclosed <a> tags. Each string it hands to handle_data is
# one TEXT NODE (whitespace collapsed, empties dropped), and a date is read
# from inside one node only (funding._line), so a tag, a comment or a line
# break between two strings never makes them one. Two nodes of a line are
# joined by a space where the page had whitespace at that edge of either, or
# a cell boundary or dropped struck-out text between them, and by nothing
# otherwise ("Appli<b>cations</b>" is "Applications"). Lines break at block
# tags; a table row's cells and a term's descriptions share a line, which is
# harmless now that nodes stay apart, and lets "Deadline | 1 February 2027"
# read as one sentence. CDATA sections are off (``_set_support_cdata``, where
# this Python has it), as they are in an HTML page: "<![CDATA[" opens a bogus
# comment that ends at the next ">", not a section that swallows the page.
#
# What is dropped: what no browser draws, script, style, noscript, template
# and title, each to its own first end tag, and struck-out text (del, s,
# strike), to its own end tag or the end of the line, whichever comes first.
# One case drops more than a browser hides: a <style> or <script> left open
# inside a <noscript> reads the </noscript> as its own text, so everything to
# the style's end tag and on to the next </noscript> (or the page's end) is
# dropped, where a browser running scripts shows what follows the first.
# Nothing is dropped by attribute: hidden, aria-hidden and inline styles are
# not read, because sites ship real content in such elements (Manifund's
# whole page sits in <div hidden> blocks a script reveals) and guessing
# visibility from HTML is what kept going wrong. So text a browser hides is
# page text: a stated limit (docs/funding.md).

_SKIP = frozenset({"script", "style", "noscript", "template", "title"})
_STRUCK = frozenset({"del", "s", "strike"})
# Tags that end a line where they open or close.
_BLOCKS = frozenset({
    "address", "article", "aside", "blockquote", "body", "br", "center", "details",
    "dialog", "dir", "div", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2",
    "h3", "h4", "h5", "h6", "head", "header", "hgroup", "hr", "html", "iframe", "legend",
    "li", "listing", "main", "menu", "nav", "ol", "optgroup", "option", "p", "plaintext",
    "pre", "search", "section", "select", "summary", "textarea", "ul",
})
# Tags around rows: each ends the current row's line.
_TABLE_EDGES = frozenset({"table", "thead", "tbody", "tfoot", "caption", "dl"})
_ROW_PARTS = frozenset({"tr", "td", "th", "dt", "dd"})
# Any of these ends struck-out text that was never closed (a line ends there).
_LINE_ENDS = _BLOCKS | _TABLE_EDGES | _ROW_PARTS
# Where a newline in the text is a line break, as a browser shows it.
_PREFORMATTED = frozenset({"pre", "textarea", "listing", "plaintext"})
_LINK_TEXT_MAX = 200


class _Page(HTMLParser):
    """One pass over the page: ``lines`` (each a list of text nodes) and
    ``anchors`` (``(href, link text)``, in page order). Its own state is
    prefixed ``_pg`` so as never to meet html.parser's own."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        if hasattr(self, "_set_support_cdata"):
            self._set_support_cdata(False)   # an HTML page has no CDATA sections
        self.lines: list[tuple[str, ...]] = []
        self.joins: list[tuple[str, ...]] = []   # per line: " " or "" between its nodes
        self.anchors: list[tuple[str, str]] = []
        self._pg_cur: list[str] = []
        self._pg_cur_joins: list[str] = []
        self._pg_gap = False             # a space since the last node of this line
        self._pg_pending = False         # a block boundary since the last text
        self._pg_in_row = False          # inside a table row or a dt/dd item
        self._pg_cell_text = False       # the current cell has text yet
        self._pg_skip: str | None = None     # script, style, ... until its end tag
        self._pg_struck: str | None = None   # del, s, strike until its end tag or a line end
        self._pg_pre = 0
        self._pg_href: str | None = None
        self._pg_link_text: list[str] = []

    # lines
    def _flush(self) -> None:
        if self._pg_cur:
            self.lines.append(tuple(self._pg_cur))
            self.joins.append(tuple(self._pg_cur_joins))
        self._pg_cur = []
        self._pg_cur_joins = []
        self._pg_gap = False

    def _boundary(self) -> None:
        """A block opens or closes. Outside a row: a line break before the
        next text. Inside one: only between two texts of one cell, so a cell
        wrapping its text in a <p> stays on the row's line."""
        if not self._pg_in_row or self._pg_cell_text:
            self._pg_pending = True

    def _row_edge(self, *, opens: bool) -> None:
        self._flush()
        self._pg_pending = False
        self._pg_cell_text = False
        self._pg_in_row = opens

    def _cell(self) -> None:
        """A cell boundary inside a row: the row's line goes on, a space
        between the cells."""
        self._pg_pending = False
        self._pg_cell_text = False
        self._pg_gap = True

    def _text(self, data: str) -> None:
        node = funding.node_text(data)
        if not node:
            if data:
                self._pg_gap = True   # whitespace alone: a space on the page
            return
        if self._pg_pending:
            self._flush()
            self._pg_pending = False
        if self._pg_cur:
            spaced = self._pg_gap or data[0] in funding.SPACE_CHARS
            self._pg_cur_joins.append(" " if spaced else "")
        self._pg_cur.append(node)
        self._pg_gap = data[-1] in funding.SPACE_CHARS
        self._pg_cell_text = True

    # links
    def _close_anchor(self) -> None:
        if self._pg_href is not None:
            text = " ".join(" ".join(self._pg_link_text).split())[:_LINK_TEXT_MAX]
            self.anchors.append((self._pg_href, text))
        self._pg_href, self._pg_link_text = None, []

    # the parser's callbacks
    def handle_starttag(self, tag, attrs):
        if self._pg_skip is not None:
            return
        if tag in _SKIP:
            self._pg_skip = tag
            return
        if self._pg_struck is not None:
            if tag not in _LINE_ENDS:
                return
            self._pg_struck = None  # never closed: it ends with its line
        if tag in _STRUCK:
            self._pg_struck = tag
            self._pg_gap = True   # text a browser draws stood here: never join across it
            return
        if tag == "a":
            self._close_anchor()  # an <a> closes any open one, as in a browser
            href = next((v for k, v in attrs if k == "href" and v is not None), None)
            if href is not None:
                self._pg_href = href.strip()
        elif tag in ("tr", "dt"):
            self._row_edge(opens=True)
        elif tag in ("td", "th", "dd"):
            if self._pg_in_row:
                self._cell()
            else:
                self._row_edge(opens=True)
        elif tag in _TABLE_EDGES:
            self._row_edge(opens=False)
        elif tag in _BLOCKS:
            self._boundary()
        if tag in _PREFORMATTED:
            self._pg_pre += 1

    def handle_startendtag(self, tag, attrs):
        # ``<x/>``: a browser ignores the slash on anything but a void element.
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if self._pg_skip is not None:
            if tag == self._pg_skip:
                self._pg_skip = None
            return
        if self._pg_struck is not None:
            if tag == self._pg_struck:
                self._pg_struck = None
                return
            if tag not in _LINE_ENDS:
                return
            self._pg_struck = None
        if tag == "a":
            self._close_anchor()
        elif tag == "tr":
            self._row_edge(opens=False)
        elif tag in ("td", "th", "dd"):
            if self._pg_in_row:
                self._cell()
        elif tag in _TABLE_EDGES:
            self._row_edge(opens=False)
        elif tag in _BLOCKS:
            self._boundary()
        if tag in _PREFORMATTED and self._pg_pre:
            self._pg_pre -= 1

    def handle_data(self, data):
        if self._pg_skip is not None or self._pg_struck is not None:
            return
        if self._pg_href is not None:
            self._pg_link_text.append(data)
        if self._pg_pre:
            for n, part in enumerate(data.split("\n")):
                if n:
                    self._boundary()
                self._text(part)
        else:
            self._text(data)

    def finish(self) -> "_Page":
        self._close_anchor()
        self._flush()
        return self


def _parse(raw: str) -> _Page:
    page = _Page()
    try:
        page.feed(raw or "")
        page.close()
    except Exception:  # html.parser does not raise on bad markup; belt and braces
        logger.warning("funding: the page did not parse to its end; using what did")
    return page.finish()


def _resolve_links(anchors, base_url: str) -> list[tuple[str, str]]:
    """``anchors`` as ``(absolute URL, link text)``: http(s) only, resolved
    against where our fetch ended, tracking params shed, the first of any
    repeat kept. Links to other sites come first (a news page's link to the
    organiser is among them; its own navigation is not), then the page's own."""
    base_host = funding.host_of(base_url).removeprefix("www.")
    outside: list[tuple[str, str]] = []
    inside: list[tuple[str, str]] = []
    seen: set[str] = set()
    for href, text in anchors:
        try:
            url = strip_tracking_params(urljoin(base_url, href))
        except (ValueError, TypeError):
            continue
        if not funding.is_lead_url(url):
            continue
        key = funding.url_key(url)
        if key in seen:
            continue
        seen.add(key)
        host = funding.host_of(url).removeprefix("www.")
        (inside if host == base_host else outside).append((url, text))
    return outside + inside


def parse_page(raw: str) -> funding.PageText:
    """A fetched page as lines of text nodes and their joins (the comment
    above ``_SKIP``)."""
    page = _parse(raw)
    return funding.PageText(tuple(page.lines), tuple(page.joins))


def page_text(raw: str) -> str:
    """A fetched page as the text the model is shown: lines joined by
    newlines, each line's nodes as the page joins them; entities decoded,
    whitespace collapsed (``parse_page(raw).text``)."""
    return parse_page(raw).text


# The parser self-check. html.parser's handling of each of these has differed
# between Python builds (current security releases follow the HTML standard
# here; a build without those fixes may not): an end tag whose quoted
# attribute holds ">", a comment "closed" by "-- >", and character references
# inside <xmp> and <noembed>, which a browser shows undecoded. A browser shows
# no date in any of them; such a parser may make a text node holding "27
# January 2027" from one. The step asks this interpreter once per process
# (``parser_reads_like_a_browser``) and reads no page when any of them gives a
# date: fail closed.
_PARSER_PROBES = (
    '<p>x</p></span title=">Applications close 27 January 2027.">',
    "<p><!-- a -- >Applications close 27 January 2027. --></p>",
    "<xmp>Applications close 27 January &#50;027.</xmp>",
    "<noembed>Applications close 27 January &#50;027.</noembed>",
)
_parser_verdict: bool | None = None


def parser_reads_like_a_browser() -> bool:
    """Does this interpreter's html.parser read no date from any of
    ``_PARSER_PROBES``? Asked once per process (the answer is kept)."""
    global _parser_verdict
    if _parser_verdict is None:
        _parser_verdict = not any(
            line.runs for raw in _PARSER_PROBES for line in parse_page(raw)._lines)
    return _parser_verdict


def page_links(raw: str, base_url: str) -> list[tuple[str, str]]:
    """The page's links as ``(absolute URL, link text)`` (``_resolve_links``)."""
    return _resolve_links(_parse(raw).anchors, base_url)


def read_page(raw: str, base_url: str) -> tuple[funding.PageText, list[tuple[str, str]]]:
    """``(the page as lines of text nodes, its links)`` from one parse."""
    page = _parse(raw)
    return (funding.PageText(tuple(page.lines), tuple(page.joins)),
            _resolve_links(page.anchors, base_url))


_DATE_WORDS = re.compile(
    r"deadline|\bclos(?:e|es|ed|ing)\b|\bdue\b|\bapply\b|applications?|\bsubmi(?:t|ssions?)\b"
    r"|\buntil\b|\brolling\b|\bcohort\b|\bround\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
    re.IGNORECASE,
)
_WINDOW = 600
_GAP = "\n[…]\n"


def excerpt(text: str, limit: int | None = None) -> str:
    """What the read's model is shown of a long page: its head (a third of
    ``limit``), then windows of ``_WINDOW`` characters either side of each
    deadline-looking word, in page order, until ``limit``. The whole text is
    still what every quote is checked against."""
    limit = limit or config.FUNDING_PAGE_CHARS
    if len(text) <= limit:
        return text
    head_end = limit // 3
    spans: list[list[int]] = []
    for m in _DATE_WORDS.finditer(text, head_end):
        lo, hi = max(head_end, m.start() - _WINDOW), min(len(text), m.end() + _WINDOW)
        if spans and lo <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], hi)
        else:
            spans.append([lo, hi])
    out = text[:head_end]
    for lo, hi in spans:
        room = limit - len(out) - len(_GAP)
        if room <= 0:
            break
        out += _GAP + text[lo:min(hi, lo + room)]
    return out[:limit]


# --- Leads -----------------------------------------------------------------------


def _is_x(url: str) -> bool:
    return funding.host_of(url) in _X_HOSTS


async def ingest_leads(session: AsyncSession, now: datetime, run: "_Run | None" = None,
                       ) -> list[str]:
    """URLs from items fetched in the last 48 hours whose title or summary
    matches ``funding.LEAD_PATTERN``, oldest first. An X post's lead is the
    first link in its text that is not X's own (shortlinks resolved, inside
    ``run``'s time budget when given: with no time left, or past
    ``FUNDING_FETCH_TIMEOUT_S``, they stay unresolved and an X shortlink is
    then no lead); a post with none is skipped. A URL from an item's text is
    asked ``funding.is_lead_url`` before anything else parses it."""
    rows = (await session.execute(
        select(Item.url, Item.title, Item.summary)
        .where(Item.fetched_at >= now - LEAD_WINDOW)
        .order_by(Item.fetched_at, Item.id)
    )).all()
    urls: list[str] = []
    posts: list[list[str]] = []
    for url, title, summary in rows:
        text = f"{title or ''}\n{summary or ''}"
        if not funding.LEAD_PATTERN.search(text):
            continue
        if parse_status_url(url or "") is not None or _is_x(url or ""):
            found = [u.rstrip(".,;:!?…") for u in _TEXT_URL.findall(text)]
            posts.append([u for u in found if funding.is_lead_url(u)])
            urls.append("")  # placeholder, filled once shortlinks resolve
        else:
            urls.append(url or "")
    if posts:
        shorts = [u for found in posts for u in found]
        try:
            if run is None:
                resolved = await resolve_short_urls(shorts)
            else:
                resolved = await run._within(config.FUNDING_FETCH_TIMEOUT_S,
                                             lambda: resolve_short_urls(shorts))
        except _OutOfTime:
            logger.info("funding: no time left to resolve X shortlinks")
            resolved = {}
        except Exception:
            logger.exception("funding: resolving X shortlinks failed")
            resolved = {}
        it = iter(posts)
        for i, u in enumerate(urls):
            if u:
                continue
            found = next(it)
            urls[i] = next(
                (r for r in (resolved.get(f, f) for f in found)
                 if funding.is_lead_url(r) and not _is_x(r)), "")
    out, seen = [], set()
    for u in urls:
        if not funding.is_lead_url(u):
            continue
        u = strip_tracking_params(u.strip())
        if not funding.is_lead_url(u) or _is_x(u):
            continue
        key = funding.url_key(u)
        if key not in seen:
            seen.add(key)
            out.append(u)
    return out


async def _carried_leads(session: AsyncSession, source: str) -> list[str]:
    """Leads an earlier run left to read: ``pending`` ones, and unreadable
    ones with attempts left, oldest first."""
    rows = (await session.execute(
        select(FundingLead).where(
            FundingLead.source == source,
            or_(FundingLead.outcome == "pending",
                (FundingLead.outcome == "unreadable")
                & (FundingLead.attempts < funding.LEAD_ATTEMPTS_MAX)),
        ).order_by(FundingLead.first_seen_at, FundingLead.id)
    )).scalars().all()
    return [r.url for r in rows]


# --- The step ----------------------------------------------------------------------


@dataclass
class StepResult:
    reads: int = 0
    fetches: int = 0
    created: int = 0
    closed: int = 0
    pending: int = 0
    model_failures: int = 0
    faults: int = 0
    out_of_time: bool = False
    outcomes: dict = field(default_factory=dict)

    def tally(self, outcome: str) -> None:
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1


class _OutOfTime(Exception):
    """The step's time budget ran out before or during a call: not a failure
    of the page or of the model. A lead stays pending; a row is not counted
    against."""


class _Run:
    """One run's budgets and the provider: fetch, read, record."""

    def __init__(self, session, provider, now: datetime, run_date: date):
        self.session, self.provider = session, provider
        self.now, self.run_date = now, run_date
        self.today = funding.today_anywhere(now)
        self.result = StepResult()
        self.started = time.monotonic()

    # budgets
    def left(self) -> float:
        return STEP_TIME_BUDGET_S - (time.monotonic() - self.started)

    def _has_time(self) -> bool:
        if self.left() > 0:
            return True
        self.result.out_of_time = True
        return False

    def can_read(self) -> bool:
        return self.result.reads < config.FUNDING_MAX_READS and self._has_time()

    def can_fetch(self) -> bool:
        return (self.result.fetches < FETCHES_PER_READ * max(1, config.FUNDING_MAX_READS)
                and self._has_time())

    async def _within(self, ceiling: float, make):
        """``await make()`` cut at ``ceiling`` or at what is left of the
        budget, whichever is sooner. Cut by the budget: ``_OutOfTime``. Cut
        at its own ceiling: ``TimeoutError``, a failure like any other."""
        left = self.left()
        if left <= 0:
            self.result.out_of_time = True
            raise _OutOfTime
        limit = min(float(ceiling), left)
        start = time.monotonic()
        try:
            return await asyncio.wait_for(make(), timeout=limit)
        except TimeoutError:
            if limit < ceiling and time.monotonic() - start >= limit - 0.5:
                self.result.out_of_time = True
                raise _OutOfTime from None
            raise

    async def fetch(self, url: str) -> tuple[str, str] | None:
        """``(raw html, final url)`` through the guarded fetch, the final URL
        shed of tracking params; None when the page could not be read: the
        fetch failed, or it ended on an address we cannot store (not http(s),
        or longer than ``funding.URL_MAX``). Raises ``_OutOfTime``."""
        self.result.fetches += 1
        try:
            raw, final = await self._within(config.FUNDING_FETCH_TIMEOUT_S,
                                            lambda: itemops._fetch_page(url))
        except _OutOfTime:
            raise
        except Exception as exc:
            logger.info("funding: fetch of %s failed (%s)", url, type(exc).__name__)
            return None
        try:
            final = strip_tracking_params(str(final or "").strip())
        except Exception:
            final = ""
        if not funding.is_lead_url(final):
            logger.info("funding: the fetch of %s ended on an address we cannot store", url)
            return None
        return str(raw or ""), final

    async def model_read(self, raw: str, final: str):
        """One model call on a fetched page → ``(kind, Read | None, page)``.
        ``kind`` is ``"read"``; ``"short"`` when the page's text is under
        ``FUNDING_MIN_PAGE_CHARS`` (no model call: an unreadable page); or
        ``"failed"`` when the call failed (counted; no row changes). Raises
        ``_OutOfTime`` when the budget cut it short."""
        page, links = read_page(raw, final)
        text = page.text
        if len(text) < config.FUNDING_MIN_PAGE_CHARS:
            logger.info("funding: %s gave %d characters of text: unreadable", final, len(text))
            return "short", None, page
        known = await funding.same_as_rows(self.session, self.today, FUNDING_SAME_AS_MAX)
        given = [(str(r.id), r.name, r.funder, funding.state(r, self.today)) for r in known]
        self.result.reads += 1
        try:
            answer = await self._within(
                config.FUNDING_READ_TIMEOUT_S,
                lambda: self.provider.read_funding_page(
                    final, excerpt(text), links, given, self.today))
        except _OutOfTime:
            raise
        except Exception as exc:
            logger.warning("funding: the read of %s failed at the model call (%s)",
                           final, type(exc).__name__)
            answer = None
        if answer is None:
            self.result.model_failures += 1
            return "failed", None, page
        read = funding.validate_read(
            answer, page, [u for u, _ in links], self.today,
            given_ids=[g[0] for g in given])
        if read.problems:
            logger.info("funding: read of %s: %s (%s)", final, read.verdict,
                        "; ".join(read.problems))
        return "read", read, page


async def _guarded(run: _Run, what: str, work, stamp=None) -> bool:
    """``await work(notes)`` in its own SAVEPOINT: one page's reads and
    writes. A fault in our code rolls that page back, files one note in our
    own words, stamps the attempt (``await stamp()``, in a fresh SAVEPOINT,
    so the same page is not first in the queue, and paid for, every run), and
    the step goes on; the notes the work collected (a row closed, a date
    moved) are filed only once its writes have held. False when the step's
    time ran out (the caller stops)."""
    notes: list[str] = []
    try:
        async with run.session.begin_nested():
            await work(notes)
    except _OutOfTime:
        return False
    except Exception as exc:
        run.result.faults += 1
        logger.exception("funding: a %s failed in our code and was skipped", what)
        note_anomaly("funding", f"a funding {what} failed in our code ({type(exc).__name__}) "
                                "and was skipped; its writes were undone and the step went on")
        if stamp is not None:
            try:
                async with run.session.begin_nested():
                    await stamp()
            except Exception:
                logger.exception("funding: stamping the attempt after a fault failed too")
        return True
    for message in notes:
        note_anomaly("funding", message)
    return True


async def _recheck_row(run: _Run, row_id, kind: str, notes: list[str]) -> None:
    """One recheck: a full read of the row's own page."""
    row = await run.session.get(FundingOpportunity, row_id)
    if row is None:
        return
    last_look = kind == "last_look"
    got = await run.fetch(row.url)
    if got is None:
        await funding.record_read(run.session, None, url=row.url, now=run.now, row=row,
                                  last_look=last_look, notes=notes)
        run.result.tally("unreadable")
        return
    raw, final = got
    if funding.url_key(final) != row.url_key:
        others = [r for r in await funding._rows_for_keys(run.session, {funding.url_key(final)})
                  if r.id != row.id]
        if others:
            # Its page now sends readers to another row's own page: its own
            # page is gone, and reading the other one would give this row
            # that row's facts (or read a dismissed row's page).
            await funding.record_read(run.session, None, url=row.url, now=run.now, row=row,
                                      last_look=last_look, notes=notes)
            run.result.tally("moved_to_another_row")
            return
    kind_of, read, page = await run.model_read(raw, final)
    if kind_of == "short":
        await funding.record_read(run.session, None, url=row.url, now=run.now, row=row,
                                  last_look=last_look, notes=notes)
        run.result.tally("too_short")
        return
    if read is None:
        funding.attempted(row, run.now)
        run.result.tally("model_failed")
        return
    rec = await funding.record_read(run.session, read, url=row.url, final_url=final,
                                    page=page, now=run.now, row=row,
                                    last_look=last_look, notes=notes)
    run.result.tally(f"last_look_{rec.outcome}" if last_look else rec.outcome)


async def _stamp_row(run: _Run, row_id) -> None:
    """After a fault: the row's attempt, so its routine recheck waits."""
    row = await run.session.get(FundingOpportunity, row_id)
    if row is not None:
        funding.attempted(row, run.now)


async def _recheck(run: _Run) -> None:
    """The due rechecks, in order (docs/funding.md, "Rechecks"), each inside
    the read budget: the reminder window, the last look, the routine."""
    rows = await funding.rows_to_recheck(run.session)
    window = sorted((r for r in rows if funding.window_read_due(r, run.run_date, run.today)),
                    key=lambda r: (r.deadline, r.name.lower()))
    last = sorted((r for r in rows if funding.last_look_due(r, run.now)),
                  key=lambda r: r.deadline, reverse=True)
    taken = {r.id for r in window}
    routine = sorted((r for r in rows if r.id not in taken
                      and funding.routine_due(r, run.now, run.today)),
                     key=lambda r: (funding.last_tried(r), r.name.lower()))
    for kind, batch in (("window", window), ("last_look", last), ("routine", routine)):
        for row_id in [r.id for r in batch]:
            if not (run.can_read() and run.can_fetch()):
                return
            if not await _guarded(
                    run, "recheck",
                    lambda notes, rid=row_id, k=kind: _recheck_row(run, rid, k, notes),
                    stamp=lambda rid=row_id: _stamp_row(run, rid)):
                return


async def _held_by_row(run: _Run, url: str, page_url: str, source: str) -> bool:
    """Is ``page_url`` an open or dismissed row's own page? Then the lead is
    settled without a read: a dismissed row's page is never read, and an
    open row is read on its own schedule (``_recheck``). The lead is noted
    with that outcome (linked to the row) so the seen-set holds it and a
    carried ``pending`` lead stops being carried."""
    rows = await funding._rows_for_keys(run.session, {funding.url_key(page_url)})
    states = {funding.state(r, run.today) for r in rows}
    if not states & {"dismissed", "open"}:
        return False
    outcome = "dismissed" if "dismissed" in states else "open"
    row = next((r for r in rows if funding.state(r, run.today) == outcome), None)
    lead = await funding.get_lead(run.session, url)
    if lead is None or lead.outcome != outcome or lead.opportunity_id != row.id:
        await funding.note_lead(run.session, url, source=source, outcome=outcome,
                                opportunity=row, now=run.now, attempted=False)
        run.result.tally(f"held_{outcome}")
    return True


async def _settled(run: _Run, url: str, source: str) -> bool:
    """Is this lead's URL settled (not read): its address is an open or
    dismissed row's (``_held_by_row``), or the seen-set says so
    (``funding.lead_is_due``)."""
    if await _held_by_row(run, url, url, source):
        return True
    lead = await funding.get_lead(run.session, url)
    opp_state = None
    if lead is not None and lead.opportunity_id is not None:
        opp = await run.session.get(FundingOpportunity, lead.opportunity_id)
        opp_state = funding.state(opp, run.today) if opp is not None else None
    return not funding.lead_is_due(lead, opp_state, run.now)


async def _keep_pending(run: _Run, url: str, source: str) -> None:
    """A lead the run has no budget or time left for waits as ``pending``,
    a microsecond after the one before, so the next run reads them in the
    order this one found them (carried leads go oldest first)."""
    seen_at = run.now + timedelta(microseconds=run.result.pending)
    if await funding.add_pending_lead(run.session, url, source=source, now=seen_at):
        run.result.pending += 1


async def _read_lead(run: _Run, url: str, source: str, queue: list[str], done: set[str],
                     notes: list[str]) -> None:
    if await _settled(run, url, source):
        return
    if not (run.can_read() and run.can_fetch()):
        await _keep_pending(run, url, source)
        return
    got = await run.fetch(url)
    if got is None:
        rec = await funding.record_read(run.session, None, url=url, source=source,
                                        now=run.now, notes=notes)
        run.result.tally(rec.outcome)
        return
    raw, final = got
    if funding.url_key(final) != funding.url_key(url) and await _held_by_row(
            run, url, final, source):
        return  # redirected to an open or dismissed row's own page
    kind_of, read, page = await run.model_read(raw, final)
    if read is None:
        await funding.note_lead(run.session, url, source=source, outcome="unreadable",
                                now=run.now)
        run.result.tally("too_short" if kind_of == "short" else "model_failed")
        return
    rec = await funding.record_read(run.session, read, url=url, final_url=final,
                                    page=page, source=source, now=run.now, notes=notes)
    run.result.tally(rec.outcome)
    run.result.created += int(rec.created)
    # Official pages a read pointed at go straight after this one.
    queue[0:0] = [u for u in rec.official_urls if funding.url_key(u) not in done]


async def _read_leads(run: _Run, urls: list[str], source: str) -> None:
    """Read each due lead in order, each in its own SAVEPOINT; a
    ``points_elsewhere`` page's official links are read next (same source),
    or kept ``pending`` when the budget or the time is spent."""
    queue = list(urls)
    done: set[str] = set()
    while queue:
        url = queue.pop(0)
        if not funding.is_lead_url(url):
            continue
        key = funding.url_key(url)
        if key in done:
            continue
        done.add(key)
        if not await _guarded(
                run, "lead read",
                lambda notes, u=url: _read_lead(run, u, source, queue, done, notes),
                stamp=lambda u=url: funding.note_lead(run.session, u, source=source,
                                                      outcome="unreadable", now=run.now)):
            # Out of time mid-call: its savepoint is undone; it waits as pending.
            await _guarded(run, "lead read", lambda notes, u=url: _keep_pending(run, u, source))


async def _scout(run: _Run) -> list[str]:
    """The scout's lead URLs, or [] when it failed or the time ran out."""
    try:
        found = await run._within(
            config.FUNDING_SCOUT_TIMEOUT_S,
            lambda: run.provider.find_funding_leads(config.FUNDING_SCOUT_DIRECTORIES))
    except _OutOfTime:
        logger.info("funding: the scout was cut short by the step's time budget")
        return []
    except TimeoutError:
        logger.warning("funding: the scout gave no answer within %d s",
                       config.FUNDING_SCOUT_TIMEOUT_S)
        note_anomaly("funding", f"the funding scout gave no answer within "
                                f"{config.FUNDING_SCOUT_TIMEOUT_S} s; no scout leads today")
        return []
    except Exception as exc:  # find_funding_leads never raises; belt and braces
        logger.warning("funding: the scout failed (%s)", type(exc).__name__)
        return []
    return [r["url"] for r in found or [] if isinstance(r, dict)
            and funding.is_lead_url(r.get("url"))]


async def run_funding_step(
    session: AsyncSession, provider, *, run_date: date, scheduled_run: bool,
    now: datetime | None = None,
) -> StepResult:
    """The daily step (module docstring). Writes through ``session``; the
    caller owns the transaction (``pipeline/run.py`` wraps it in a SAVEPOINT
    and turns a raise into an anomaly note); each page's work has its own
    SAVEPOINT inside that one."""
    now = now or datetime.now(timezone.utc)
    run = _Run(session, provider, now, run_date)
    run.result.closed = len(await funding.close_stale(session, now))
    if not parser_reads_like_a_browser():
        logger.error("funding step: this Python's html.parser fails the self-check; "
                     "no page read")
        note_anomaly(
            "funding",
            "this Python's HTML parser read a date from a test page where a browser shows "
            "none (the funding parser self-check), so no funding page was read this run",
        )
        return run.result
    await _recheck(run)
    await _read_leads(run, await _carried_leads(session, "ingest")
                      + await ingest_leads(session, now, run), "ingest")
    await _read_leads(run, await _carried_leads(session, "scout"), "scout")
    if scheduled_run and config.FUNDING_SCOUT_ENABLED and run.can_read():
        await _read_leads(run, await _scout(run), "scout")
    if run.result.model_failures:
        note_anomaly(
            "funding",
            f"{run.result.model_failures} funding page read(s) failed at the model call; "
            "those pages are tried again on a later run",
        )
    await session.flush()
    logger.info(
        "funding step: %d read(s), %d fetch(es), %d new row(s), %d closed stale, "
        "%d lead(s) left pending, %d fault(s), %s, outcomes %s",
        run.result.reads, run.result.fetches, run.result.created, run.result.closed,
        run.result.pending, run.result.faults,
        "out of time" if run.result.out_of_time else "within its time",
        run.result.outcomes,
    )
    return run.result


async def snapshot_for_issue(
    session: AsyncSession, issue, *, now: datetime | None = None,
) -> None:
    """After assembly: the edition's funding lines onto ``issue.funding``
    (None when it lists none). A pure read of the table."""
    listings = await funding.select_for_edition(session, issue.run_date, now=now)
    issue.funding = funding.snapshot(listings) or None
