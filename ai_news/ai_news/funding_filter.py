"""The search, the type and the order of ``/grants`` (docs/funding.md, "Search,
type and order").

What the reader asked for (:func:`parse`, from the address), which rows answer
it (:func:`apply`), and the rows by amount (:func:`by_amount`). The search and
the type narrow the list; the order only reorders it, so no row leaves the
page for a date or an amount it doesn't give. Pure functions: no database, no
HTML.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from decimal import Decimal

from ai_news import archive_search, funding_facts

# Each type as it stands in the address, and its label; "" is all of them.
# Every kind a row can have counts as one of the two: a programme is something
# to join, like a fellowship, and a prize is money for work, like a grant.
KINDS = {"grant": "Grants", "fellowship": "Fellowships"}
COUNTS_AS = {"grant": "grant", "prize": "grant", "fellowship": "fellowship",
             "programme": "fellowship"}
# Each order as it stands in the address, and its label; "" is the page's own.
SORTS = {"": "Deadline", "amount": "Amount"}

# US dollars to one of each, as a rough guide (mid-2026) that only ever decides
# which of two sums comes first: no converted figure is printed. A bare "$"
# counts as a US one. No "¥": it is printed for yen and for yuan, which are
# twenty times apart, so such a sum has no total.
_DOLLARS = {sign: Decimal(rate) for sign, rate in {
    "$": "1", "US$": "1", "CA$": "0.72", "A$": "0.65", "NZ$": "0.6", "S$": "0.77", "HK$": "0.13",
    "€": "1.15", "£": "1.3", "CHF ": "1.2", "SEK ": "0.1", "NOK ": "0.1", "DKK ": "0.15",
    "₹": "0.011", "₩": "0.0007"}.items()}
# How many of each make a year. An hour's or a day's pay has no total: the page
# would have to say how many of them a week holds.
_A_YEAR = {"day": 365, "week": 52, "month": 12, "year": 1}
_PAID_BY = ("week", "month", "year")


@dataclass(frozen=True)
class Filters:
    """What the address asks for: words, a type, an order. Each "" by default."""

    q: str = ""
    kind: str = ""
    sort: str = ""

    def __bool__(self) -> bool:
        return bool(self.q or self.kind or self.sort)


def parse(q: str | None = None, kind: str | None = None, sort: str | None = None) -> Filters:
    """The choice an address spells; a value it doesn't know is the default,
    never an error, and a long ``q`` is cut as the archive's search cuts it."""
    return Filters(
        q=" ".join((q or "").split())[:archive_search.QUERY_MAX_CHARS],
        kind=kind if kind in KINDS else "",
        sort=sort if sort in SORTS else "",
    )


def _plain(text: str) -> str:
    """``text`` without accents, so "Tubingen" finds "Tübingen"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _holds(row, terms) -> bool:
    """Does the row hold every word asked for, in what the page shows of it?"""
    text = _plain(" | ".join(getattr(row, f, None) or "" for f in (
        "name", "funder", "kind", "place", "note")))
    return all(t.matches(text) for t in terms)


def apply(filters: Filters, rows) -> list:
    """The ``rows`` (in their order) that hold the words and are of the type
    asked for. The order asked for narrows nothing."""
    terms = archive_search.parse_query(_plain(filters.q)) if filters.q else []
    if filters.q and not terms:   # "!!!" holds no word, so nothing holds it
        return []
    return [r for r in rows
            if (not filters.kind or COUNTS_AS.get(r.kind) == filters.kind) and _holds(r, terms)]


def worth(size: str | None, length: str | None) -> Decimal | None:
    """The most one award comes to in US dollars, roughly, from its printed
    size and length: "Up to $100k/year" for "1–2 years" is 200,000. Pay by the
    week, month or year with no length to multiply it by counts one of them.
    None when there is no total to give."""
    pay = funding_facts.printed_amount(size)
    rate = _DOLLARS.get(pay.currency) if pay else None
    if rate is None or (pay.per and pay.per not in _PAID_BY):
        return None
    runs = funding_facts.printed_duration(length) if pay.per else None
    if runs is None:
        return pay.high * rate
    return pay.high * rate * runs.high * _A_YEAR[pay.per] / _A_YEAR[runs.unit]


def by_amount(rows) -> tuple[list, list]:
    """``rows`` split for the amount order: those that give an amount, the
    largest :func:`worth` first, and those that give none. Equal ones, and at
    the end of the first list those whose amount has no total, keep the order
    they came in."""
    said = [(worth(r.size, r.length), r) for r in rows if r.size]
    ranked = sorted(said, key=lambda pair: -(pair[0] or 0))   # no total: last
    return [r for _, r in ranked], [r for r in rows if not r.size]
