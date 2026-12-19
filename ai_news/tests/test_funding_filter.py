"""The search, the type and the order of /grants (docs/funding.md, "Search,
type and order"): what an address spells, which rows answer it, and what an
award comes to when rows are put in order of amount. Pure functions, no
database."""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace

import pytest

from ai_news import funding, funding_facts
from ai_news.funding_facts import Amount, Duration
from ai_news.funding_filter import (
    COUNTS_AS,
    KINDS,
    SORTS,
    _DOLLARS,
    Filters,
    apply,
    by_amount,
    parse,
    worth,
)


def _row(name="Row", **kw):
    return SimpleNamespace(**{**dict(
        name=name, funder="Example Foundation", kind="grant", note="for anyone", deadline=None,
        rolling=False, size=None, length=None, place=None), **kw})


def _names(rows) -> list[str]:
    return [r.name for r in rows]


# --- printed facts, read back -------------------------------------------------------------


@pytest.mark.parametrize("currency", sorted(
    {*funding_facts._CODES.values(), *funding_facts._SIGNS.values()}))
def test_every_printed_amount_reads_back_as_itself(currency):
    for low, high in ((None, 250), (None, 3000), (None, 19200), (None, 1_500_000),
                      (500, 5000), (3000, 4000), (250_000, 1_500_000), (None, Decimal("12.50"))):
        for per in ("", "hour", "day", "week", "month", "year"):
            for hedge in funding_facts._HEDGE:
                a = Amount(currency, None if low is None else Decimal(low), Decimal(high), per, hedge)
                assert funding_facts.printed_amount(a.text()) == a, a.text()


def test_every_printed_length_reads_back_as_itself():
    for unit in ("day", "week", "month", "year"):
        for low, high in ((None, 1), (None, 12), (6, 12), (1, 2)):
            for hedge in funding_facts._HEDGE:
                d = Duration(unit, low, high, hedge)
                assert funding_facts.printed_duration(d.text()) == d, d.text()


@pytest.mark.parametrize("text", [
    None, "", "20k", "$", "$20k or more", "about $20k", "$20k–€30k", "$20k/fortnight", "$20k ",
    "$10000", "$1,2,3", "$5k–$3k", "1 months", "12–6 weeks", "\n$20k",
    "$2٠k", "for anyone; up to $20,000"])
def test_anything_else_is_no_amount(text):
    assert funding_facts.printed_amount(text) is None
    assert funding_facts.printed_duration(text) is None


# --- what an award comes to ---------------------------------------------------------------


@pytest.mark.parametrize("size, length, total", [
    ("$20k–$200k", None, 200_000),                 # the most it can be
    ("Up to $100k/year", "1–2 years", 200_000),
    ("Typically $5k–$35k", None, 35_000),
    ("$3k–$4k/month", "Up to 3 months", 12_000),
    ("$1,000/week", "12 weeks", 12_000),
    ("$6,500/month", "12 weeks", 18_000),
    ("$8,000/month", "1 year", 96_000),
    ("$60k/year", "6 months", 30_000),
    ("$73k/year", "10 days", 2_000),
    ("$60k/year", None, 60_000),                   # one of them
    ("$20k", "12 weeks", 20_000),                  # a sum is the sum, however long
    ("CA$100k", None, 72_000),
])
def test_worth(size, length, total):
    assert worth(size, length) == total


@pytest.mark.parametrize("size", [None, "", "$40/hour", "$300/day", "¥900k", "lots"])
def test_what_has_no_total(size):
    assert worth(size, "12 weeks") is None


def test_every_sign_we_print_has_a_rate_but_the_ambiguous_one():
    assert {*funding_facts._CODES.values(), *funding_facts._SIGNS.values()} - set(_DOLLARS) == {"¥"}


def test_by_amount_puts_the_largest_first_and_loses_nothing():
    rows = [_row("none"), _row("small", size="$5,000"), _row("yen", size="¥900k"),
            _row("euro", size="€10k"), _row("big", size="Up to $100k/year", length="1–2 years"),
            _row("hourly", size="$40/hour"), _row("blank", size=""), _row("tie", size="$5,000"),
            _row("stipend", size="$1,000/week", length="12 weeks")]
    said, unsaid = by_amount(rows)
    # No total (yen or yuan? how many hours?) ends the list, in the order given.
    assert _names(said) == ["big", "stipend", "euro", "small", "tie", "yen", "hourly"]
    assert _names(unsaid) == ["none", "blank"]
    assert by_amount([]) == ([], [])


# --- which rows answer ---------------------------------------------------------------------


def test_every_kind_counts_as_one_of_the_two_types():
    assert set(COUNTS_AS) == set(funding.KINDS) and set(COUNTS_AS.values()) == set(KINDS)
    rows = [_row(k, kind=k) for k in funding.KINDS] + [_row("odd", kind="scholarship")]
    assert _names(apply(Filters(kind="grant"), rows)) == ["grant", "prize"]
    assert _names(apply(Filters(kind="fellowship"), rows)) == ["fellowship", "programme"]
    assert len(apply(Filters(), rows)) == len(apply(Filters(sort="amount"), rows)) == 5


def test_the_words_look_at_what_the_row_shows():
    row = _row("Deep Field", funder="Müller Trust", kind="fellowship", place="Zürich, remote",
               note="for PhD students in maths")
    for q in ("deep field", "muller", "Müller", "fellowships", "zurich", "remote phd",
              '"PhD students"', "student"):
        assert apply(Filters(q=q), [row]) == [row], q
    for q in ("remote zebra", '"students PhD"', "!!!"):
        assert apply(Filters(q=q), [row]) == [], q
    assert apply(Filters(q="deep", kind="grant"), [row]) == []


def test_parse_knows_its_own_values_and_nothing_else():
    assert parse() == Filters() and not Filters()
    assert parse("  deep \n field ", "grant", "amount") == Filters("deep field", "grant", "amount")
    assert parse(None, "Grant", "deadline") == Filters() and parse(kind="prize") == Filters()
    assert len(parse("x" * 5000).q) == 200
    assert all(Filters(**{field: "x"}) for field in ("q", "kind", "sort"))
    assert SORTS[""] == "Deadline"   # the page's own order needs no word in the address
