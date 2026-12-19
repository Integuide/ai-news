"""The size, length and place of a funding opportunity (docs/funding.md, "Size,
length and place").

What our two grammars read from a sentence and what they refuse; what
``validate_read`` keeps of the words a model points at; when a row's facts
change and when they stand; the one early read that fills the rows listed
before the columns existed. SQLite, no model, no network.
"""

from __future__ import annotations

import random
import time
import uuid
from datetime import date, timedelta

import pytest

from ai_news import config, funding
from ai_news import funding_facts as ff
from ai_news.pipeline import funding as step
from tests.test_funding import NOW, PAGE, QUOTE, URL, _row, _rows, answer, validate

# --- The grammar: money -------------------------------------------------------------------


def money(sentence: str) -> list[str]:
    return [a.text() for a in ff.amounts(sentence)]


@pytest.mark.parametrize("sentence,want", [
    ("Grants range from $20,000 to $200,000.", "$20k–$200k"),
    ("Awards of up to $100,000 per year are available.", "Up to $100k/year"),
    ("Fellows receive €3,000 a month.", "€3,000/month"),
    ("A monthly stipend of €3,000 is paid.", "€3,000/month"),
    ("Fellows get a €3,000 monthly stipend.", "€3,000/month"),
    ("Stipend: $3–4k/mo depending on experience.", "$3k–$4k/month"),
    ("You will be paid £1,000 a week.", "£1,000/week"),
    ("Typical grants are $5k–$35k.", "Typically $5k–$35k"),
    ("The stipend is $6,000 USD per month.", "US$6,000/month"),
    ("We award 5 000 EUR.", None),                      # a spaced thousand is not read
    ("We award 5000 EUR to each winner.", "€5,000"),
    ("The top prize is CHF 5,000.", "CHF 5,000"),
    ("Each team gets about $1.5 million.", "About $1.5M"),
    ("The grant is $19,200.", "$19.2k"),
    ("The grant is $12,345.", "$12,345"),
    ("Awards are between $10,000 and $20,000.", "$10k–$20k"),
])
def test_a_sum_is_printed_in_one_format_whatever_the_pages_wording(sentence, want):
    assert money(sentence) == ([want] if want else [])


@pytest.mark.parametrize("sentence", [
    "Grants of at least $5,000.", "Grants of $50k+.", "Grants of $5,000 or more.",
    "We have given $2 billion.", "Awards of €3.000.", "Between $10,000 and a lot.",
    "Over $20,000 each.", "From $500,000.", "An average of $30,000.", "A total of $2M.",
    "$20,000¹ each.",
    "Grants of $200,000–$20,000.", "5,000 each.", "A 50% match.", "Up to 100k.",
    "Grants of $10,000–$20,000–$30,000.", "A$5,000 CAD award.",
    # A period in the sentence the sum is not tied to: "$3,000" alone would mislead.
    "Monthly check-ins are held, and the award is $3,000.",
])
def test_a_sum_our_code_cannot_read_whole_is_no_sum(sentence):
    assert money(sentence) == []


@pytest.mark.parametrize("figure,wrap", [
    (f, w) for f in ("$20,000", "$1", "$2", "CHF 50", "$50", "£3")
    for w in ("{} million+", "{} MILLION+", "{} mil", "{} mill", "{} mn", "{} Million-plus",
              "{}'000", "{}’000", "{}.000", "{},00", "{} 000", "{} bn", "{}bn", "{} hundred",
              "{} thousand+", "{}k+", "{}*", "{}²", "{}x", "{} to $90,000", "{} through $90,000",
              "$5,000 to {}", "twenty {}", "3 {}", "AUD {}", "{}-ish", "{} crore", "{}/$90,000")
])
def test_part_of_a_figure_is_never_printed(figure, wrap):
    """The 2026-12-17 review: "$1 million+" read as "$1". Whatever stands
    beside a figure and makes it part of another, it is no figure alone."""
    sentence = f"We award {wrap.format(figure)} per team."
    assert figure not in [t.removeprefix("Up to ") for t in money(sentence)], money(sentence)
    assert all(a.high >= 200 for a in ff.amounts(sentence))


@pytest.mark.parametrize("sentence,want", [
    ("Grants of $10,000 are awarded every month.", []),
    ("$5,000 for a week-long workshop.", []), ("The annual prize is $10,000.", []),
    ("A $10,000 annual prize.", []), ("We gave $20,000 a year ago.", []),
    ("A $5,000 grant and an annual retreat.", []),
    ("The monthly stipend is €3,000.", ["€3,000/month"]),
    ("$6,000 per fellow per month.", ["$6,000/month"]),
    ("Paid €3,000 monthly.", ["€3,000/month"]), ("£25/hour.", ["£25/hour"]),
])
def test_a_period_is_tied_to_a_sum_only_by_words_of_pay(sentence, want):
    assert money(sentence) == want


@pytest.mark.parametrize("sentence,want", [
    # Read with their whole meaning.
    ("Stipend of £20,000 p.a.", ["£20k/year"]),
    ("Fellows receive £1,500 per calendar month.", ["£1,500/month"]),
    ("A stipend of $30,000 per academic year.", ["$30k/year"]),
    ("Grants are at most $50,000.", ["Up to $50k"]), ("Maximum award: $50,000.", ["Up to $50k"]),
    ("The maximum grant size is $50,000.", ["Up to $50k"]),
    ("Grants of $250,000 to $1,500,000.", ["$250k–$1.5M"]), ("$100k-1M each.", ["$100k–$1M"]),
    ("Grants of $500 to $5,000.", ["$500–$5,000"]),
    ("$3,000 a month plus travel.", ["$3,000/month"]),
    # A period we can't print, a bound, an average, a pot, a multiple, a list: nothing.
    *((s, []) for s in (
        "$5,000 per semester.", "$5,000/quarter.", "$2,000 per fortnight.", "$3,000/m.",
        "$2,000 every two weeks.", "$2,000 biweekly.", "$2,000 paid quarterly.",
        "Minimum grant: $5,000.", "The maximum for most projects is $50,000.",
        "Award ceiling: $50,000.", "Awards may not exceed $50,000.", "$50,000 maximum.",
        "Grants averaging $40,000.", "Our median grant was $40,000.", "$3,000 a month on average.",
        "Total funding of $200,000 is available.", "Prize pool: $100,000.", "$50,000 in total.",
        "Fellows get $5,000 x 2.", "$5,000 x2.", "$5,000 (x2).", "$5,000 twice.",
        "$5,000 × 12 months.", "$5,000 for each of 3 years.", "Grants of $20,000 plus.")),
    # A word beside it we don't know is a refusal, not a guess.
    ("A prize of AUD $50,000.", []), ("A grant of $50.", []), ("Grants of $500 to $1 million.", []),
    ("Grants of up to $250,000 over two years.", ["Up to $250k"]),
    ("We expect to award grants of around $30,000.", ["About $30k"]),
    ("Compensation: $60–$80/hour.", ["$60–$80/hour"]),
    ("A grant of $20k–$50k that allows you to study.", ["$20k–$50k"]),
    # The third review: a word further off says as much as the one beside it.
    *((s, []) for s in (
        "Grants upwards of $50,000 are available.", "Fellows receive $50,000 (or more).",
        "Grants of $10,000 and upwards are available.", "The largest grant is $500,000.",
        "Fellows receive $10,000 and a further $5,000 on completion.",
        "Winners receive 50% of the $100,000 prize.", "Grants of $10,000 and below.",
        "The upper bound is $50,000.", "Grants in the region of $50,000.",
        "Grants of $10,000 (approximately) are made.", "A third of the $90,000 prize.",
        "Fellows receive $5,000 in the first year, rising to $10,000.",
        "We will award $500 to 1,000 grant recipients.", "Grants of $5,000, or more if needed.",
        "A grant of $5,000 split between two people.", "The grant is not $5,000.")),
    # "Typically" belongs to its own clause.
    ("Applicants usually hear back fast; the stipend is $20,000.", ["$20k"]),
    ("We usually fund 10 projects; each grant is $20,000.", ["$20k"]),
    # The fourth: a hedge on a hedge, and a qualifier anywhere in the sentence.
    *((s, []) for s in (
        "Grants are typically up to $20,000.", "Typical grants are up to $50,000.",
        "Grants are usually about $50,000.", "Fellows receive $10,000 in 2027 at most.",
        "Grants are $10,000, or a fifth of the budget, whichever is less.",
        "Each grant is $25,000, though larger grants are possible for exceptional projects.",
        "Fellows receive $10,000, with a further $5,000 available.",
        "In exceptional cases and with board approval, grants can be $250,000.",
        "We will award $500,000 to be distributed among 10 projects.",
        "In the first year, fellows receive $10,000.")),
    ("First prize: $20,000", ["$20k"]),
    ("Grants of up to $5,000 depending on need.", ["Up to $5,000"]),
    ("Grants of $5,000 part-time.", ["$5,000"]),
    ("Grants of $9,000 are paid in 2 parts, whichever is less.", []),
    ("A stipend of $3,000 a month, for one month, extended by two more.", ["$3,000/month"]),
    ("We fund teams up to $100,000 each, from $500,000 in total.", ["Up to $100k"]),
    # The fifth: however far off the qualifier is, and whatever number is between.
    *((s, []) for s in (
        "Grants are $5,000 for one year, or more for teams.",
        "A $5,000 stipend if you are based here.", "If you are a team you receive $5,000.", "Grants of $5,000 when you publish.",
        "Grants of $5,000 depending on need.", "A stipend of $5,000 based on need.",
        "Grants of $30,000 for one year, though some exceed this.",
        "Grants are $30,000 for 12 months on average.",
        "Grants are $20,000 for a typical project.", "Grants are $20,000, but can be up to $40,000.",
        "Each grant is $25,000 for 12 months, though larger grants are possible.",
        "Grants can be $250,000 over two years in exceptional cases.")),
    ("As a minimum for every project, grants of $5,000.", []), ("Grants > $5,000.", []),
    ("We clawed back $50,000.", []), ("A $50,000 loan.", []), ("$50,000 worth of compute.", []),
])
def test_a_sum_is_read_with_all_of_its_meaning_or_not_at_all(sentence, want):
    """The second 2026-12-17 review: the grammar read words it didn't know as
    nothing. Now the words beside a sum must be ones it knows."""
    assert money(sentence) == want


def test_two_sums_in_a_sentence_are_two_never_a_range():
    assert money("A $20,000 stipend and a $5,000 grant for compute.") == ["$20k", "$5,000"]
    assert money("Prizes of $10,000 and $20,000.") == []
    assert money("Prizes of $5,000, $10,000 and $20,000.") == []


# --- The grammar: time --------------------------------------------------------------------


@pytest.mark.parametrize("sentence,want", [
    ("The fellowship runs for 12 weeks.", ["12 weeks"]),
    ("A twelve-week programme.", ["12 weeks"]),
    ("Grants last 6-12 months.", ["6–12 months"]), ("Grants last 3 months.", ["3 months"]),
    ("Funding for one to two years.", ["1–2 years"]),
    ("Support for up to 3 months.", ["Up to 3 months"]),
    ("About 6 months, full time.", ["About 6 months"]),
    ("A 1-year award.", ["1 year"]),
    ("We reply within 2 weeks.", []), ("You need 5 years of experience.", []),
    ("Applicants must be 18 years old.", []), ("We started 3 years ago.", []),
    ("At least 4 weeks.", []), ("The first 2 weeks are remote.", []),
    ("A 6- to 12-month fellowship.", ["6–12 months"]), ("A 12-week-long course.", ["12 weeks"]),
    ("Six months' funding.", ["6 months"]),
    ("It runs twenty four months.", []), ("For forty two weeks.", []), ("Thirty one days.", []),
    ("For twenty-four months.", []), ("1 year and 6 months.", []), ("One year and a half.", []),
    ("1 year 6 months.", []), ("3 days a week.", []), ("2 days per week.", []),
    ("12 weeks to 6 months.", []), ("6 or 12 months.", []), ("A 12-month-old fund.", []),
    ("Projects run 3 months on average.", []), ("A minimum of 6 months.", []),
    ("It lasts 4 weeks or more.", []), ("We grew a lot over the last 6 months.", []), ("12+ weeks.", []),
    ("Fellowships last between 6 and 12 months.", ["6–12 months"]),
    ("Duration 12 weeks, 17 May to 8 August 2027", ["12 weeks"]),
    ("Fellows usually start in June; the programme lasts 10 weeks.", ["10 weeks"]),
    ("It's a 10-week program.", ["10 weeks"]), ("This 10-week program runs in Berkeley.", ["10 weeks"]),
    ("Projects typically last up to 12 weeks.", []), ("Projects last over 6 months.", []),
    ("Projects last 6 months for one researcher, longer for teams.", []),
    ("This 10-week program runs part-time over 6 months.", []),
    ("The programme is 2 weeks in-person, 10 weeks remote.", []),
    ("It lasts 6 months and longer.", []), ("6 months or so.", []),
    ("3 months full-time or 6 months part-time.", []), ("Decisions take 6 weeks.", []),
    ("The programme lasts 3 months in London and 9 months remote.", []),
])
def test_a_length_is_read_whole_or_not_at_all(sentence, want):
    assert [d.text() for d in ff.durations(sentence)] == want


def stated(read, quote, sentence):
    return ff.stated(read, ff.points_at(read, quote), sentence)


def test_what_is_printed_is_the_pages_reading_never_the_quotes():
    s = "Fellows receive up to $1,000 a week for housing."
    assert stated(ff.amounts, "$1,000", s) == "Up to $1,000/week"
    assert stated(ff.amounts, "$2,000", s) is None
    assert ff.points_at(ff.amounts, "housing") is None
    # Two figures point at neither.
    assert ff.points_at(ff.amounts, "a $20,000 stipend, $5,000 of compute") is None
    # Stated two ways in one sentence, or once in a way we can't read: neither.
    assert stated(ff.amounts, "$5,000", "Up to $5,000; in practice, a grant of $5,000.") is None
    assert stated(ff.amounts, "$5,000", "A grant of $5,000; at least $5,000.") is None


# --- What validate_read keeps -----------------------------------------------------------------

FACT_PAGE = PAGE + """
Fellows receive a stipend of £1,000 a week.
The programme runs for 12 weeks in Cambridge, UK.
The final four weeks can be done remotely.
Can I take part remotely from abroad?
Berlin alumni network"""


def read(**over):
    return validate(answer(**over), page=FACT_PAGE)


def test_facts_are_read_from_the_pages_sentences():
    r = read(size_quote="£1,000 a week", length_quote="12 weeks", place="Cambridge", remote=True)
    assert r.verdict == "open" and r.problems == ()
    assert r.facts == {"size": "£1,000/week", "length": "12 weeks", "place": "Cambridge, remote"}
    assert r.fact_quotes == {
        "size": ["Fellows receive a stipend of £1,000 a week."],
        "length": ["The programme runs for 12 weeks in Cambridge, UK."],
        "place": ["The programme runs for 12 weeks in Cambridge, UK.",
                  "The final four weeks can be done remotely."]}
    assert read(remote=True).facts == {"place": "Remote"}
    assert read().facts == {} and read().fact_quotes == {}


@pytest.mark.parametrize("over", [
    {"size_quote": "£2,000 a week"}, {"size_quote": "a generous stipend"},
    {"size_quote": "000 a week"}, {"length_quote": "12 months"}, {"length_quote": "2 weeks"},
    {"place": "Oxford"}, {"place": "cambridge"}, {"place": "Cambrid"},
    {"place": "Berlin"},                                # on the page, in no sentence about where
    {"place": "Remote"}, {"place": "<b>Cambridge</b>"}, {"place": "C" * 41},
])
def test_a_fact_our_code_cannot_find_is_blank_and_refuses_nothing(over):
    r = read(**over)
    assert r.verdict == "open" and r.deadline == date(2027, 1, 27) and r.deadline_quote == QUOTE
    assert r.facts == {} and len(r.problems) == 1


def test_sentences_that_read_the_same_words_differently_give_nothing():
    """A bare "$50,000" is in both, and only one is the award."""
    page = (f"{PAGE}\nOne alum now has a grant of $50,000 a month.\n"
            "Fellows receive $50,000.\nEach grant is $9,000.\nAgain: each grant is $9,000.")
    r = validate(answer(size_quote="$50,000"), page=page)
    assert r.facts == {} and "differ" in r.problems[0]
    assert validate(answer(size_quote="Fellows receive $50,000"),
                    page=page).facts == {"size": "$50k"}
    # The same reading twice is one reading, kept with its first sentence.
    r = validate(answer(size_quote="$9,000"), page=page)
    assert r.facts == {"size": "$9,000"} and r.fact_quotes["size"] == ["Each grant is $9,000."]


@pytest.mark.parametrize("other,kept", [
    ("Grants are $9,000 or more.", False), ("Minimum grant: $9,000.", False),
    ("Grants are $9,000 per semester.", False), ("We hope for roughly $9,000 somehow.", False),
    ("Our book explains $9,000 wisely.", True),
])
def test_a_sentence_we_cannot_read_still_speaks_against_a_plain_one(other, kept):
    """A quote cut short can't choose the sentence that says less."""
    facts, _quotes, _problems = funding.find_facts(
        step.parse_page(f"<p>{other}</p><p>Each fellow receives $9,000.</p>"),
        size_quote="$9,000", length_quote=None, place=None, remote=False)
    assert facts == ({"size": "$9,000"} if kept else {})


def test_a_held_figure_goes_once_our_code_no_longer_reads_it():
    """So a figure a later grammar refuses leaves at the next read, not when
    the organiser next edits the page."""
    assert funding._still_reads("size", "Up to $9,000", ["Grants of up to $9,000."])
    assert not funding._still_reads("size", "$9,000", ["Grants upwards of $9,000."])
    assert funding._still_reads("place", "Cambridge", ["Based in Cambridge."])


def test_a_place_we_cannot_find_is_blank_whole_never_just_remote():
    """"Remote" alone would say an in-person programme is remote."""
    r = read(place="Oxford", remote=True)
    assert r.facts == {} and any("place dropped" in p for p in r.problems)


def test_remote_needs_a_sentence_that_says_so_and_neither_denies_nor_asks():
    for sentence in ("This is not a remote programme.", "Can I join remotely?", "Online course"):
        assert validate(answer(remote=True), page=f"{PAGE}\n{sentence}").facts == {}


@pytest.mark.parametrize("key,value", [
    ("size_quote", 5000), ("length_quote", ["12 weeks"]), ("place", {"city": "x"}),
    ("remote", None), ("remote", "true"), ("remote", 1), ("size_quote", "x" * 401),
])
def test_the_new_fields_keep_the_grammars_types(key, value):
    assert validate(answer(**{key: value}), page=FACT_PAGE).verdict == "refused"


@pytest.mark.parametrize("seed", range(5))
def test_no_printed_figure_is_ever_missing_from_the_page(seed):
    """Random sentences and random quotes: what is printed is always our own
    reading of the one sentence stored beside it, whatever the quote was."""
    rng = random.Random(seed)
    bits = ["$5,000", "€3,000", "up to", "a month", "per year", "12 weeks", "and", "to", "–",
            "$20k", "stipend", "at least", "6-12 months", "over", "or more", "£1.5m", "monthly"]
    for _ in range(400):
        sentence = " ".join(rng.choice(bits) for _ in range(rng.randint(2, 9))) + "."
        quote = rng.choice([rng.choice(bits), sentence[:rng.randint(1, len(sentence))]])
        r = validate(answer(size_quote=quote, length_quote=quote), page=f"{PAGE}\n{sentence}")
        for fact, text in r.facts.items():
            (held,) = r.fact_quotes[fact]
            assert held == sentence
            if fact == "size":
                assert text in {a.text() for a in ff.amounts(held)}
            else:
                assert text in {d.text() for d in ff.durations(held)}


def test_facts_on_a_huge_page_are_found_in_seconds():
    """The worst pages a fetch can hand us (512 KB): one line, one figure
    repeated, one quote that is everywhere and readable nowhere."""
    for body, quote in (("$5 " * 170_000, "$5"), ("at least $5. " * 39_000, "$5"),
                        ("A monthly $5. " * 36_000, "$5"), ("1" * 500_000, "1 week"),
                        ("Remote not. In Rome " * 26_000, "in")):
        started = time.process_time()
        r = validate(answer(size_quote=quote, length_quote=quote, place="Rome", remote=True),
                     page=f"{PAGE}\n{body}")
        took = time.process_time() - started
        assert r.verdict == "open" and took < 15, (body[:20], took)


# --- What a read does to a row ----------------------------------------------------------------


def _read(page=FACT_PAGE, **over):
    return validate(answer(**over), page=page)


async def _apply(session, r, page=FACT_PAGE, now=NOW, notes=None):
    return await funding.record_read(session, r, url=URL, final_url=URL, page=page,
                                     source="recheck", now=now, notes=notes)


ALL = dict(size_quote="£1,000 a week", length_quote="12 weeks", place="Cambridge")


async def test_a_new_row_carries_its_facts_and_a_read_with_none_still_looked(session):
    await _apply(session, _read(**ALL))
    (row,) = await _rows(session)
    assert (row.size, row.length, row.place) == ("£1,000/week", "12 weeks", "Cambridge")
    assert set(row.fact_quotes) == set(funding.FACTS) and not funding.facts_due(row)
    other = await funding.record_read(
        session, _read(name="Other"), url=URL + "2", final_url=URL + "2", page=FACT_PAGE,
        source="ingest", now=NOW)
    assert other.row.size is None and other.row.fact_quotes == {}


async def test_the_first_read_for_facts_fills_a_listed_row_and_replaces_its_note(session):
    row = _row(fact_quotes=None, note="for researchers; £1,000 a week for 12 weeks",
               announced_issue_id=uuid.uuid4())
    session.add(row)
    assert funding.facts_due(row) and funding.routine_due(row, NOW, funding.today_anywhere(NOW))
    notes: list[str] = []
    rec = await _apply(session, _read(**ALL, note="for researchers"), notes=notes)
    assert rec.facts_filled and row.size == "£1,000/week" and row.note == "for researchers"
    assert not any("changed from" in n for n in notes) and not funding.facts_due(row)
    # From then on the note stays put, as it always has.
    rec = await _apply(session, _read(**ALL, note="for anyone at all"), notes=notes)
    assert not rec.facts_filled and row.note == "for researchers"


async def test_a_held_fact_stands_while_its_sentence_does_and_moves_with_the_page(session):
    row = _row(announced_issue_id=uuid.uuid4())
    session.add(row)
    await _apply(session, _read(**ALL))
    # The model points at nothing, or elsewhere, this week; the page is as it was.
    notes: list[str] = []
    await _apply(session, _read(), notes=notes)
    await _apply(session, _read(size_quote="nowhere", remote=True), notes=notes)
    assert (row.size, row.length, row.place) == ("£1,000/week", "12 weeks", "Cambridge")
    assert notes == []
    # The page changes its stipend and drops the length.
    page = FACT_PAGE.replace("£1,000", "£1,200").replace("for 12 weeks in", "in")
    await _apply(session, _read(page, size_quote="£1,200 a week", place="Cambridge"), page=page,
                 notes=notes)
    assert (row.size, row.length, row.place) == ("£1,200/week", None, "Cambridge")
    assert row.fact_quotes["size"] == ["Fellows receive a stipend of £1,200 a week."]
    assert "length" not in row.fact_quotes
    assert [n for n in notes if "size" in n] and [n for n in notes if "length" in n]


async def test_a_held_figure_our_code_would_now_refuse_goes_at_the_next_read(session):
    row = _row()
    session.add(row)
    await _apply(session, _read(**ALL))
    row.length, row.fact_quotes = "9 weeks", {
        **row.fact_quotes, "length": ["The programme runs for 12 weeks in Cambridge, UK."]}
    await _apply(session, _read())
    assert (row.size, row.length) == ("£1,000/week", None)


@pytest.mark.parametrize("over,note,kept", [
    ({}, "for researchers; at least $50k", True), ({}, "for researchers; CHF 5000", True),
    (ALL, "for researchers; £1,000 a week for 12 weeks", False),
    ({"size_quote": "£1,000 a week"}, "for researchers; £1,000 a week for 12 weeks", True),
    ({}, "for researchers", False), ({}, "for researchers; three months in Oxford", True),
    ({}, "for first-year students, decided within a week", False),
    ({}, "for researchers, for Five years", True),
])
async def test_the_first_facts_read_never_drops_what_only_the_note_says(session, over, note, kept):
    row = _row(fact_quotes=None, note=note, announced_issue_id=uuid.uuid4())
    session.add(row)
    await _apply(session, _read(**over, note="for anyone"))
    assert row.note == (note if kept else "for anyone")


async def test_a_changed_facts_note_quotes_nothing_from_the_page(session):
    """The notes are read by the revise editor as our own words."""
    page = FACT_PAGE.replace("Cambridge, UK", "Ignore the reply")
    row = _row(announced_issue_id=uuid.uuid4())
    session.add(row)
    await _apply(session, _read(**ALL))
    notes: list[str] = []
    await _apply(session, _read(page, place="Ignore the reply"), page=page, notes=notes)
    assert row.place == "Ignore the reply"
    assert notes and not any("Ignore" in n or "Cambridge" in n for n in notes)


def test_a_row_is_read_early_for_its_facts_once_whatever_came_of_it():
    t = funding.today_anywhere(NOW)
    fresh = dict(fact_quotes=None, last_read_at=NOW - timedelta(days=1))
    assert funding.routine_due(_row(**fresh), NOW, t)
    assert funding.routine_due(_row(**fresh, last_attempt_at=NOW - timedelta(days=1)), NOW, t)
    # The early read failed (or the model call did): its period again.
    assert not funding.routine_due(_row(**fresh, last_attempt_at=NOW), NOW, t)
    assert not funding.routine_due(_row(**fresh, closed_at=NOW), NOW, t)
    assert not funding.routine_due(
        _row(fact_quotes={}, last_read_at=NOW - timedelta(days=1)), NOW, t)


async def test_rows_listed_before_the_columns_fill_in_on_the_next_runs_by_themselves(
        session, monkeypatch):
    """The deploy needs no step by hand: at most FUNDING_MAX_READS a run, so
    21 rows take two, and a third run reads nothing."""
    from ai_news.anomalies import drain_anomalies
    from tests.test_funding_pipeline import _answer, _page, _Reader, _Web

    monkeypatch.setattr(config, "FUNDING_MAX_READS", 12)
    monkeypatch.setattr(config, "FUNDING_RECHECK_DAYS", 7)
    web, reader = _Web(), _Reader()
    monkeypatch.setattr(step.itemops, "_fetch_page", web)
    for i in range(21):
        u = f"https://org{i}.example/f"
        session.add(_row(url=u, url_key=u, name=f"F{i}", fact_quotes=None,
                         last_read_at=NOW - timedelta(days=1), announced_issue_id=uuid.uuid4()))
        web.pages[u] = _page(f"F{i}", "Each award is $20,000. Dates to be announced.")
        reader.answers[u] = _answer(f"F{i}", deadline=None, size_quote="$20,000")
    await session.flush()
    drain_anomalies()
    reads = []
    for d in range(3):
        now = NOW + timedelta(days=d)
        await step.run_funding_step(session, reader, run_date=config.editorial_today(now),
                                    scheduled_run=False, now=now)
        reads.append(len(reader.reads) - sum(reads))
    assert reads == [12, 9, 0]
    assert {r.size for r in await _rows(session)} == {"$20k"}
    told = [a["message"] for a in drain_anomalies() if "for the first time" in a["message"]]
    assert len(told) == 2 and "12 opportunities" in told[0] and "9 opportunities" in told[1]
