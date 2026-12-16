"""Read-only async client for the public Manifold API.

Manifold's GET endpoints need no auth (alpha read API). This wrapper fetches and
parses what the tracker needs — market search/discovery, full market details
(per-answer probabilities for multiple-choice), and recent comments (for the
swing investigation). Every network/parse failure degrades to ``[]``/``None``
with a log line, exactly like the RSS adapter: one flaky call never breaks a run
(and, like the RSS adapter, each GET gets one retry on a transient failure and
files an anomaly note on a terminal one — ``sources.base.get_with_retry``).

Pure parsing helpers (``parse_market``, ``comment_plaintext``) are module-level
so they're unit-testable without the network; the tracker accepts an injected
client so tests can substitute a fake with the same interface.
"""

from __future__ import annotations

import logging

import httpx
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ai_news import config
from ai_news.models import NUMERIC_OUTCOMES
from ai_news.sources.base import get_with_retry, _note_fetch_failure

logger = logging.getLogger(__name__)

_TIMEOUT = 20.0
# Manifold rate-limits aggressive clients; identify ourselves politely.
_USER_AGENT = "ai_news/0.1 (+https://news.integuide.com) Manifold market monitor"
# Seconds between retry attempts on transient failures (monkeypatched to 0 in tests).
_RETRY_WAIT = 2.0


# --- Parsed shapes ----------------------------------------------------------


@dataclass
class MarketData:
    """A parsed Manifold market (the subset the monitor needs).

    ``probability`` is the YES odds for binary markets. ``answers`` is the
    ``[{id, text, probability}, ...]`` list for multiple-choice markets (only
    populated by the full-market endpoint; search returns it empty).
    """

    id: str
    question: str
    url: str
    outcome_type: str
    slug: str | None = None
    probability: float | None = None
    answers: list[dict] = field(default_factory=list)
    group_slugs: list[str] = field(default_factory=list)
    volume: float | None = None
    unique_bettor_count: int | None = None
    close_time: datetime | None = None
    is_resolved: bool = False
    resolution: str | None = None
    # MULTIPLE_CHOICE / numeric markets: whether answer probabilities sum to one
    # (so adding an answer renormalises the rest). Drives renorm-swing suppression.
    should_answers_sum_to_one: bool = False
    # Numeric markets only: expected value over the range buckets (computed from
    # the bucket labels + probabilities by the full-market parse; None if it
    # could not be computed — e.g. unparseable labels or the lite search shape).
    expected_value: float | None = None

    @property
    def is_multiple_choice(self) -> bool:
        return self.outcome_type == "MULTIPLE_CHOICE"

    @property
    def is_numeric(self) -> bool:
        """A range-bucket market tracked by its expected value, not a probability."""
        return self.outcome_type in NUMERIC_OUTCOMES


@dataclass
class CommentData:
    text: str
    author: str | None = None
    likes: int = 0
    created_at: datetime | None = None


# --- Pure parsers (no network) ----------------------------------------------


def _ms_to_dt(ms) -> datetime | None:
    try:
        return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def parse_market(raw: dict) -> MarketData | None:
    """Parse a Manifold market JSON object into a :class:`MarketData`."""
    if not isinstance(raw, dict):
        return None
    mid = raw.get("id")
    question = (raw.get("question") or "").strip()
    if not mid or not question:
        return None
    answers = []
    for a in raw.get("answers") or []:
        if not isinstance(a, dict) or not a.get("id"):
            continue
        answers.append({
            "id": str(a["id"]),
            "text": (a.get("text") or "").strip()[:300],
            "probability": _as_float(a.get("probability")),
        })
    prob = _as_float(raw.get("probability"))
    outcome_type = raw.get("outcomeType") or "BINARY"
    expected_value = (
        numeric_expected_value(answers)
        if outcome_type in NUMERIC_OUTCOMES and answers
        else None
    )
    return MarketData(
        id=str(mid),
        question=question,
        url=(raw.get("url") or "").strip(),
        outcome_type=outcome_type,
        slug=raw.get("slug"),
        probability=prob,
        answers=answers,
        group_slugs=[str(s) for s in (raw.get("groupSlugs") or []) if s],
        volume=_as_float(raw.get("volume")),
        unique_bettor_count=_as_int(raw.get("uniqueBettorCount")),
        close_time=_ms_to_dt(raw.get("closeTime")),
        is_resolved=bool(raw.get("isResolved")),
        resolution=raw.get("resolution"),
        should_answers_sum_to_one=bool(raw.get("shouldAnswersSumToOne")),
        expected_value=expected_value,
    )


def _as_float(v) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _as_int(v) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


# Unsigned numbers (optional thousands separators / decimal) + an optional
# magnitude suffix (k/M/B/T). We deliberately don't match a leading "-" so a range
# label like "2024-2025" reads as two values (2024, 2025), not (2024, -2025).
# Trade-off: a genuinely signed range ("-5 to 0") is read as |5|..0 — acceptable
# since our numeric markets (years, counts, dollar amounts) are non-negative.
_NUMBER_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([kKmMbBtT])?")
_SUFFIX_MULT = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}

# Calendar-label detection for DATE-style buckets ("Before Jan 1, 2027",
# "Q1 2025", "Mar 14, 2031"). The day-of-month numbers in those labels are
# poison for the plain-number path: midpoint(1, 2027) = 1014, and a whole
# market of such labels "parses" 100% of its mass into confidently-wrong
# values that sail past the ≥60%-parsed guard below.
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
# Whole month tokens only — a bare prefix + [a-z]* would also match "Market"
# (mar), "Novel" (nov), "Maybe" (may), "Decade" (dec)…, silently dragging
# count labels onto the calendar path.
_MONTH_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?"
    r"|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(r"\bQ([1-4])\b", re.IGNORECASE)
_HALF_RE = re.compile(r"\bH([12])\b", re.IGNORECASE)
_MONTH_INDEX = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
)}


def _calendar_values(text: str) -> list[float]:
    """Year(+month/quarter/half fraction) values for a calendar-style label.

    Only engages when the label names a month, quarter, or half-year alongside
    a year — pure-year labels ("2024-2025") and counts ("2000-3000") stay on
    the plain-number path, which already reads them correctly. Each year token
    is paired with the closest month/quarter mention beside it — preferring one
    just BEFORE the year (date formats put the month first: "Jan 1, 2027"),
    falling back to one just AFTER it (Manifold's native DATE buckets trail the
    quarter: "2025 Q3") — so "Jan 1, 2027 - Jun 30, 2027" → [2027.0, 2027.417]
    and month-grain buckets within one year stay distinguishable.
    """
    years = [
        (m.start(), m.end(), float(m.group(0))) for m in _YEAR_RE.finditer(text or "")
    ]
    if not years:
        return []
    # (start, end, frac); proximity is measured between the two tokens' facing
    # edges. Real date labels put the month right next to the year ("Jan 1,
    # 2027", "May 2030", "2025 Q3"); "may" as an English verb ("AGI may arrive
    # by 2030") sits a clause away — the proximity cap keeps it off the
    # calendar path (the label then reads via the plain-number path).
    fracs = [
        (m.start(), m.end(), _MONTH_INDEX[m.group(1).lower()[:3]] / 12.0)
        for m in _MONTH_RE.finditer(text or "")
    ] + [
        (m.start(), m.end(), (int(m.group(1)) - 1) * 3 / 12.0)
        for m in _QUARTER_RE.finditer(text or "")
    ] + [
        (m.start(), m.end(), (int(m.group(1)) - 1) * 6 / 12.0)
        for m in _HALF_RE.finditer(text or "")
    ]
    if not fracs:
        return []
    _MAX_GAP = 10  # chars between the tokens' facing edges ("Jan 1, " = 7)
    out = []
    used: set[int] = set()
    paired_any = False
    for ystart, yend, year in years[:2]:
        # Each frac token pairs at most one year: in a range label ("2026 Q4 -
        # 2027 Q1") the second year would otherwise also see the FIRST year's
        # trailing quarter as a nearby "before" token and steal it.
        before = [
            (ystart - fend, i)
            for i, (fstart, fend, _f) in enumerate(fracs)
            if i not in used and 0 <= ystart - fend <= _MAX_GAP
        ]
        after = [
            (fstart - yend, i)
            for i, (fstart, _fend, _f) in enumerate(fracs)
            if i not in used and 0 <= fstart - yend <= _MAX_GAP
        ]
        pick = min(before) if before else (min(after) if after else None)
        if pick is None:
            out.append(year)
            continue
        paired_any = True
        used.add(pick[1])
        out.append(year + fracs[pick[1]][2])
    return out if paired_any else []


def _bucket_value(text: str) -> float | None:
    """The representative value of a numeric range-bucket label.

    ``"2024-2025"`` → 2024.5, ``"2026"`` → 2026, ``"2050+"`` → 2050, ``"10k-20k"``
    → 15000, ``"$1M"`` → 1e6, ``"Before Jan 1, 2027"`` → 2027, ``"Q1 2025"`` →
    2025, ``"2025 Q3"`` → 2025.5. Returns the midpoint of the first two values
    found (a range) or the single value; None if the label carries no readable
    number.

    Calendar labels (month/quarter + year) take a dedicated path because the
    plain-number midpoint poisons them with day-of-month digits — and NOTE:
    the ≥60%-parsed-mass guard in ``numeric_expected_value`` does NOT catch a
    misparse (the label "parses", just wrongly); only a number-free label
    trips it. The non-decreasing-order check there is the second layer.
    """
    cal = _calendar_values(text or "")
    if cal:
        return (cal[0] + cal[1]) / 2.0 if len(cal) >= 2 else cal[0]
    nums = []
    for m in _NUMBER_RE.finditer(text or ""):
        try:
            value = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        suffix = (m.group(2) or "").lower()
        if suffix in _SUFFIX_MULT:
            value *= _SUFFIX_MULT[suffix]
        nums.append(value)
        if len(nums) == 2:
            break
    if not nums:
        return None
    return (nums[0] + nums[1]) / 2.0 if len(nums) >= 2 else nums[0]


def _parsed_in_order(answers: list[dict]) -> bool:
    """Are the parsed bucket values non-decreasing in answer order?

    Manifold's numeric/date buckets are ordered ascending, so a parse that
    comes out shuffled means we mis-read the labels (the ≥60%-parsed-mass
    guard can't catch that — a misparse still "parses", just wrongly). Cheap
    second layer: skip the market rather than track garbage.
    """
    values = [v for a in answers if (v := _bucket_value(a.get("text") or "")) is not None]
    return all(a <= b for a, b in zip(values, values[1:]))


def numeric_expected_value(answers: list[dict]) -> float | None:
    """Expected value of a numeric market over its range buckets (Σ p·midpoint).

    Normalised over the probability mass whose bucket labels we could parse.
    Returns None if too little of the mass is parseable — or the parses come
    out out-of-order (a misparse signature) — so an unreadable market is
    skipped rather than given a bogus value.
    """
    if not _parsed_in_order(answers):
        return None
    total_p = 0.0
    parsed_p = 0.0
    acc = 0.0
    for a in answers:
        p = _as_float(a.get("probability"))
        if p is None or p <= 0:
            continue
        total_p += p
        value = _bucket_value(a.get("text") or "")
        if value is None:
            continue
        parsed_p += p
        acc += p * value
    if total_p <= 0 or parsed_p < 0.6 * total_p:
        return None
    return acc / parsed_p


def numeric_range_span(answers: list[dict]) -> float | None:
    """The width of a numeric market's value range (max−min bucket midpoint).

    Used to normalise an expected-value swing: a move is judged as a fraction of
    this span, not of the (often huge) absolute value. None if < 2 buckets parse.
    """
    values = [v for a in answers if (v := _bucket_value(a.get("text") or "")) is not None]
    if len(values) < 2:
        return None
    span = max(values) - min(values)
    return span if span > 0 else None


def comment_plaintext(content) -> str:
    """Flatten a Manifold comment's TipTap/ProseMirror ``content`` doc to text.

    Comments come back as a nested ``{type, content, text}`` document; we walk it
    collecting ``text`` leaves (Manifold has no plaintext field). Robust to the
    occasional plain-string content.
    """
    if isinstance(content, str):
        return content.strip()
    # Iterative (not recursive) walk: comments are third-party input, and a
    # pathologically deep doc shouldn't be able to blow the call stack. A node's
    # own text precedes its children; siblings stay left-to-right.
    out: list[str] = []
    stack = [content]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            txt = node.get("text")
            if isinstance(txt, str):
                out.append(txt)
            child = node.get("content")
            if child is not None:
                stack.append(child)
        elif isinstance(node, list):
            stack.extend(reversed(node))
    return " ".join(t.strip() for t in out if t.strip()).strip()


def parse_comment(raw: dict) -> CommentData | None:
    if not isinstance(raw, dict):
        return None
    text = comment_plaintext(raw.get("content"))
    if not text:
        return None
    return CommentData(
        text=text[:1000],
        author=raw.get("userName") or raw.get("userUsername"),
        likes=_as_int(raw.get("likes")) or 0,
        created_at=_ms_to_dt(raw.get("createdTime")),
    )


# --- Client -----------------------------------------------------------------


class ManifoldClient:
    """Thin async wrapper over the Manifold v0 REST API (read-only, no auth)."""

    def __init__(self, base_url: str | None = None, timeout: float = _TIMEOUT):
        self.base_url = (base_url or config.MANIFOLD_API_BASE).rstrip("/")
        self.timeout = timeout

    async def _get(self, path: str, params: dict | None = None):
        url = f"{self.base_url}{path}"
        try:
            # The shared adapter fetch: one retry on transient failures (a
            # burst 5xx/429 across ~100 polled markets used to zero the
            # day's swing detection with no second try), and a terminal
            # failure lands in the anomaly ledger (host only) so a Manifold
            # outage shows in OPERATIONAL NOTES instead of only as N
            # journald warnings.
            resp = await get_with_retry(
                url, params=params, timeout=self.timeout, user_agent=_USER_AGENT,
                retry_wait=_RETRY_WAIT, note_failures=False,
            )
            return resp.json()
        except Exception as exc:  # network / HTTP / JSON error — never abort a run
            logger.warning("Manifold GET %s failed: %s", path, exc)
            # A definitive 4xx is one market's problem (a creator deleted or
            # unlisted it → 404 every morning until discovery drops it), not an
            # outage — noting it would put the same line in OPERATIONAL NOTES
            # daily. 5xx / connection / timeout terminal failures are noted,
            # and so are 408/429: ``retry_transient`` re-raises those once the
            # retry is spent, and Manifold rate-limiting a ~100-market poll is
            # the likeliest way a day's swing detection zeroes out
            # (2026-09-02 review) — that must reach the ledger, not journald.
            status = (exc.response.status_code
                      if isinstance(exc, httpx.HTTPStatusError) else None)
            if not (status is not None and 400 <= status < 500 and status not in (408, 429)):
                _note_fetch_failure(url, exc)
            return None

    async def search_markets(
        self,
        *,
        term: str = "",
        topic_slug: str | None = None,
        sort: str = "most-popular",
        filter: str = "open",
        contract_type: str | None = None,
        limit: int = 100,
    ) -> list[MarketData]:
        """Search markets (used for discovery). Returns lite markets — for
        multiple-choice, per-answer probabilities are absent here; fetch the full
        market with :meth:`get_market` when those are needed."""
        params: dict = {"term": term, "sort": sort, "filter": filter, "limit": limit}
        if topic_slug:
            params["topicSlug"] = topic_slug
        if contract_type:
            params["contractType"] = contract_type
        data = await self._get("/search-markets", params)
        if not isinstance(data, list):
            return []
        return [m for m in (parse_market(raw) for raw in data) if m is not None]

    async def get_market(self, market_id: str) -> MarketData | None:
        """Full market details, including multiple-choice answers + probabilities."""
        data = await self._get(f"/market/{market_id}")
        return parse_market(data) if isinstance(data, dict) else None

    async def get_comments(self, contract_id: str, *, limit: int = 12) -> list[CommentData]:
        """Recent comments (newest first), flattened to plaintext for the LLM."""
        data = await self._get(
            "/comments", {"contractId": contract_id, "limit": limit, "order": "newest"}
        )
        if not isinstance(data, list):
            return []
        return [c for c in (parse_comment(raw) for raw in data) if c is not None]
