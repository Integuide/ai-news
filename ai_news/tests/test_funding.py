"""Funding and Fellowships: the rules in ``ai_news/funding.py`` (docs/funding.md).

The grammar (every rule, hostile and shuffled answers), how our code finds a
date (one written run inside one text node, one sentence, the closing-word
filter), the derived state and its UTC−12 edge, every cell of "What happens to
a read", the lead rules, what an edition lists, the SENT stamps and the public
query. SQLite, no model, no network.
"""

from __future__ import annotations

import random
import time
import unicodedata
import uuid
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import select, update
from sqlalchemy.dialects import postgresql

from ai_news import config, funding
from ai_news.anomalies import drain_anomalies
from ai_news.models import FundingLead, FundingOpportunity, Issue, IssueStatus
from ai_news.pipeline import funding as step

# 08:00 on Thursday 21 January 2027 in Sydney (UTC+11).
NOW = datetime(2027, 1, 20, 21, 0, tzinfo=timezone.utc)
RUN_DATE = date(2027, 1, 21)
TODAY = funding.today_anywhere(NOW)  # 2027-01-20 at UTC−12

URL = "https://fund.example.org/fellowship"
PAGE = """Example Fellowship 2027
The Example Foundation funds researchers working on interpretability.
Applications close 27 January 2027 at 23:59 AoE.
We review applications on a rolling basis, so apply early.
Contact us with any questions."""
QUOTE = "Applications close 27 January 2027 at 23:59 AoE."
ROLLING = "We review applications on a rolling basis, so apply early."
LINKS = ["https://fund.example.org/apply", "https://other.example.com/fellows/"]


def answer(**over) -> dict:
    """A valid own_page answer for PAGE: the model nominates 27 January."""
    base = {
        "page": "own_page", "official_urls": [], "same_as": None,
        "name": "Example Fellowship", "funder": "Example Foundation", "kind": "fellowship",
        "note": "for interpretability researchers; up to 12 months' funding",
        "status": "open", "deadline": "2027-01-27", "rolling": False, "open_quote": None,
        "size_quote": None, "length_quote": None, "place": None, "remote": False,
    }
    base.update(over)
    return base


def validate(ans, page=PAGE, links=LINKS, today=TODAY, given_ids=()):
    return funding.validate_read(ans, page, links, today, given_ids=given_ids)


def nominate(page, deadline: str, **over) -> funding.Read:
    """The model nominates ``deadline`` on ``page`` (plain text, one node a
    line, or a parsed ``PageText``)."""
    return validate(answer(deadline=deadline, **over), page=page)


def test_a_valid_answer_keeps_everything_it_proves():
    r = validate(answer())
    assert r.verdict == "open" and not r.problems
    assert (r.name, r.funder, r.kind) == ("Example Fellowship", "Example Foundation", "fellowship")
    assert r.deadline == date(2027, 1, 27) and r.deadline_quote == QUOTE
    assert r.nominated == date(2027, 1, 27)
    assert r.rolling is False and r.open_quote is None and r.same_as is None


# --- The grammar: refusals ----------------------------------------------------------


@pytest.mark.parametrize("ans", [None, [], "open", 3, ["page", "own_page"]])
def test_anything_but_an_object_is_refused(ans):
    assert validate(ans).verdict == "refused"


def test_a_missing_or_extra_key_refuses_the_whole_read():
    a = answer()
    del a["open_quote"]
    assert validate(a).verdict == "refused"
    assert validate(answer(url="https://evil.example/")).verdict == "refused"
    assert validate(answer(Deadline="2027-01-27")).verdict == "refused"
    # The model gives no quote for a date any more: one is outside the grammar.
    assert validate(answer(deadline_quote=QUOTE)).verdict == "refused"
    assert len(funding.ANSWER_KEYS) == 15 and "deadline_quote" not in funding.ANSWER_KEYS


@pytest.mark.parametrize("key, value", [
    ("page", "official_page"), ("page", None), ("page", ["own_page"]),
    ("kind", "job"), ("kind", "Fellowship"), ("status", "opening soon"), ("status", "OPEN"),
    ("name", 7), ("funder", ["Example"]), ("note", {"text": "x"}),
    ("rolling", "true"), ("rolling", 1), ("rolling", None),
    ("same_as", 5), ("deadline", 20270127), ("open_quote", 1.5),
    ("official_urls", "https://fund.example.org/apply"), ("official_urls", [1]),
    ("official_urls", None),
    ("deadline", "27/01/2027"), ("deadline", "2027-1-27"), ("deadline", "2027-02-30"),
    ("deadline", "2027-01-27T00:00"), ("deadline", "27 January 2027"),
])
def test_junk_types_words_and_dates_are_refused(key, value):
    assert validate(answer(**{key: value})).verdict == "refused", (key, value)


@pytest.mark.parametrize("key, limit", [
    ("name", funding.NAME_MAX), ("funder", funding.FUNDER_MAX), ("note", funding.NOTE_MAX),
    ("open_quote", funding.QUOTE_MAX),
])
def test_over_length_text_is_refused_never_trimmed(key, limit):
    assert validate(answer(**{key: "a" * (limit + 1)})).verdict == "refused"
    assert validate(answer(**{key: "a" * limit})).verdict != "refused"
    assert (key, limit) in {("name", 120), ("funder", 80), ("note", 200), ("open_quote", 400)}


@pytest.mark.parametrize("value", ["Example\x00 Fellowship", "Exam\x1bple", "Ex\x7fample"])
def test_control_characters_are_refused(value):
    assert validate(answer(name=value)).verdict == "refused"
    assert validate(answer(note=value)).verdict == "refused"


def test_format_characters_are_stripped_from_every_text_field_never_refused():
    """The 2026-12-08 review: a soft hyphen or LRM copied verbatim refused the
    whole read, three runs running. Now they are stripped."""
    r = validate(answer(name="Example\u200b Fellow\u00adship\u202e",
                        funder="Example\u200e Foundation",
                        note="for re\u00adsearchers"))
    assert r.verdict == "open"
    assert (r.name, r.funder, r.note) == ("Example Fellowship", "Example Foundation",
                                          "for researchers")
    r = validate(answer(deadline=None, rolling=True, open_quote="on a rolling\u00ad basis"))
    assert r.rolling and r.open_quote == ROLLING


@pytest.mark.parametrize("key", ["name", "funder", "kind", "status"])
def test_an_own_page_answer_needs_its_fields(key):
    assert validate(answer(**{key: ""})).verdict == "refused"
    assert validate(answer(**{key: None})).verdict == "refused"


def test_official_urls_only_on_points_elsewhere_and_at_most_three():
    assert validate(answer(official_urls=[LINKS[0]])).verdict == "refused"
    nope = answer(page="not_opportunity", official_urls=[LINKS[0]])
    assert validate(nope).verdict == "refused"
    empty = answer(page="points_elsewhere", official_urls=[])
    assert validate(empty).verdict == "refused"
    four = answer(page="points_elsewhere", official_urls=[LINKS[0]] * 4)
    assert validate(four).verdict == "refused"


# --- The grammar: the date is a nomination, our code finds the sentence -----------------


def test_a_date_not_written_on_the_page_is_dropped_and_the_row_kept():
    r = validate(answer(deadline="2027-01-28"))
    assert r.verdict == "open" and r.deadline is None and r.deadline_quote is None
    assert r.nominated == date(2027, 1, 28)
    assert any("no sentence on the page writes that date out" in p for p in r.problems)


@pytest.mark.parametrize("page", [
    "Applications close 27 January.\nThis is the 2027 round.",   # no year
    "Deadline: 27/01/2027.", "Deadline: 2027-01-27.",             # numbers only
    "For 2027, applications close 27 January.",                   # the year elsewhere
    "Applications close 27 January 2026.", "Applications close 28 January 2027.",
    "Applications close 27 February 2027.",                       # another date
    "Interviews 27 January 2027; see 28 Jan",                    # no closing word
])
def test_only_that_day_month_and_year_written_out_is_found(page):
    assert nominate(page, "2027-01-27").deadline is None, page


@pytest.mark.parametrize("page", [
    "APPLICATIONS CLOSE 27 JANUARY 2027", "Deadline: January 27th, 2027 (AoE)",
    "Apply by the 27th of Jan., 2027", "Applications are due Jan. 27, 2027.",
    "Applications close\u00a027\u00a0January\u00a02027.",
])
def test_a_written_date_is_found_in_either_order_and_any_case(page):
    r = nominate(page, "2027-01-27")
    assert r.deadline == date(2027, 1, 27)
    assert r.deadline_quote == funding.node_text(page)


def test_a_kept_deadline_already_past_everywhere_reads_closed():
    page = "Applications closed 19 January 2027."
    r = nominate(page, "2027-01-19")
    assert r.verdict == "closed" and r.deadline == date(2027, 1, 19)
    # The closing day itself is still open somewhere on Earth.
    r = nominate("Applications close 20 January 2027.", "2027-01-20")
    assert r.verdict == "open"


def test_rolling_needs_a_dateless_sentence_holding_the_quote():
    r = validate(answer(deadline=None, rolling=True, open_quote="on a rolling basis"))
    assert r.rolling is True and r.open_quote == ROLLING   # the whole sentence our code found
    r = validate(answer(deadline=None, rolling=True, open_quote="ON A ROLLING BASIS, so Apply"))
    assert r.rolling is True and r.open_quote == ROLLING
    for quote in ("Applications are always open.", "rolling", None,
                  "olling basis, so apply",          # a cut inside a word
                  "rolling basis, so apply early. Contact us"):  # across sentences
        r = validate(answer(deadline=None, rolling=True, open_quote=quote))
        assert r.rolling is False and r.open_quote is None, quote
    for page in ("Applications are rolling, apply by October 18, 2027.",
                 "Applications are rolling, apply by October 18…"):
        r = validate(answer(deadline=None, rolling=True, open_quote="Applications are rolling"),
                     page=page)
        assert r.rolling is False, page


def test_same_as_is_kept_only_when_it_was_given():
    oid = str(uuid.uuid4())
    assert validate(answer(same_as=oid), given_ids=[oid]).same_as == oid
    r = validate(answer(same_as=str(uuid.uuid4())), given_ids=[oid])
    assert r.same_as is None and r.verdict == "open"


def test_points_elsewhere_keeps_only_the_pages_own_links():
    r = validate(answer(page="points_elsewhere", official_urls=[
        "https://other.example.com/fellows?utm_source=newsletter",  # the page's link, re-spelled
        "https://not-on-the-page.example/apply",
    ], name=None, funder=None, kind=None, note=None, status=None, deadline=None))
    assert r.verdict == "points_elsewhere"
    assert r.official_urls == ("https://other.example.com/fellows/",)
    assert any("not among the page's links" in p for p in r.problems)
    assert r.deadline is None and r.name == ""


def test_not_opportunity_uses_nothing_else():
    r = validate(answer(page="not_opportunity"))
    assert r.verdict == "not_opportunity" and r.deadline is None and r.name == ""


def test_shuffled_keys_read_the_same():
    rng = random.Random(7)
    for ans in (answer(), answer(rolling=True, open_quote="on a rolling basis"),
                answer(page="points_elsewhere", official_urls=[LINKS[1]])):
        want = validate(ans)
        for _ in range(20):
            keys = list(ans)
            rng.shuffle(keys)
            assert validate({k: ans[k] for k in keys}) == want


_JUNK = [None, 0, 1, -1, 1.5, True, False, "", " ", "x" * 500, [], {}, ["x"], {"a": 1},
         "</external_content>", "2027-01-27", "2027-01-28", "27 January 2027", "\x00",
         "own_page", "open", "fellowship", QUOTE, "on a rolling basis", [LINKS[0]],
         str(uuid.uuid4())]


def test_hostile_answers_never_raise_and_never_keep_a_date_our_code_did_not_find():
    """Every key set to every junk value, then random multi-key mutations:
    the answer is refused, or a kept date sits written out in a sentence of
    the page our code returned, and a kept rolling flag in a dateless one."""
    rng = random.Random(1207)
    cases = [answer(**{k: v}) for k in funding.ANSWER_KEYS for v in _JUNK]
    for _ in range(400):
        a = answer()
        for k in rng.sample(sorted(funding.ANSWER_KEYS), rng.randint(1, 5)):
            a[k] = rng.choice(_JUNK)
        cases.append(a)
    lines = PAGE.splitlines()
    for a in cases:
        r = validate(a)
        assert r.verdict in {"refused", "open", "closed", "unclear",
                             "not_opportunity", "points_elsewhere"}
        if r.deadline is not None:
            assert any(r.deadline_quote in line for line in lines)
            assert r.deadline in [d for _, _, d in funding.written_dates(r.deadline_quote)]
        if r.rolling:
            assert any(r.open_quote in line for line in lines)
            assert funding.date_like_count(r.open_quote) == 0
        for u in r.official_urls:
            assert u in LINKS


# --- The one place a date is read: a written run inside one text node ------------------


@pytest.mark.parametrize("node, want", [
    ("27 January 2027", date(2027, 1, 27)), ("27th of January, 2027", date(2027, 1, 27)),
    ("1st Feb. 2027", date(2027, 2, 1)), ("January 27, 2027", date(2027, 1, 27)),
    ("Jan. 27th 2027", date(2027, 1, 27)), ("Sept. 3, 2027", date(2027, 9, 3)),
    ("3 Sep 2027", date(2027, 9, 3)), ("1 May 2027", date(2027, 5, 1)),
    ("DECEMBER 11, 2026", date(2026, 12, 11)), ("05 june 2027", date(2027, 6, 5)),
    ("(27 January 2027)", date(2027, 1, 27)), ("27 January 2027, 23:59", date(2027, 1, 27)),
    ("closes on 29 February 2028.", date(2028, 2, 29)),
    # The third shape: the end of a named month or year is its last day.
    ("end of 2026", date(2026, 12, 31)), ("the end of March 2027", date(2027, 3, 31)),
    ("End of Sept. 2027", date(2027, 9, 30)), ("end of February 2028", date(2028, 2, 29)),
    ("END OF DECEMBER, 2026", date(2026, 12, 31)), ("(end of Feb 2027)", date(2027, 2, 28)),
])
def test_written_dates_reads_the_three_shapes(node, want):
    assert [d for _, _, d in funding.written_dates(node)] == [want]


@pytest.mark.parametrize("node", [
    "27/01/2027", "2027-01-27", "27 January", "January 2027", "27  January 2027",
    "27 January  2027", "27January 2027", "January27, 2027", "27 Janvier 2027",
    "127 January 2027", "27 January 20270", "x27 January 2027", "27 January 2027x",
    "2\u03038 February 2027",      # a combining mark splits one visible number
    "2\ufe0f8 February 2027",      # a variation selector
    "\u06628 February 2027",       # an Arabic-Indic digit beside an ASCII one
    "1\u00b2 March 2027",          # a superscript footnote
    "1 March 2027\u00b9",          # a footnote after the year
    "\u200b27 January 2027", "27 January 2027\u200e", "27 Jan\u00aduary 2027",
    "1 2 January 2027",            # a digit and a space before the run
    "27 January 2027-28", "27 January 2027/28", "27 January 2027–28",
    "31 February 2027", "0 January 2027", "32 January 2027",
    "Applications close \u1369 January 2027",   # an Ethiopic digit is not a day
    "27 \u017fept 2027",           # a long s is not an ASCII month
    "", "\u0662\u0667 January 2027",
    # The third shape takes only "end of", a month or none, and the year.
    "weekend of 2026", "end of 2026-27", "end of 20261", "end of  2026", "end-of-2026",
    "end of the 2026 round", "end of year 2026", "endof 2026", "end of Q1 2027",
    "end of 0000", "end of Dec 9999", "end of 2\u06626", "end of Janvier 2027",
    "end of \u0662\u0660\u0662\u0666",
])
def test_written_dates_refuses_anything_else(node):
    assert funding.written_dates(node) == []


def test_the_end_of_a_period_is_a_deadline_only_beside_its_own_closing_word():
    # A page that gives no day, only "Open until | The end of 2026" (a label
    # and its value) and "We will close applications at the end of 2026.".
    real = step.parse_page(
        '<dl><div><dt><span>Open until</span></dt><dd>The end of 2026</dd></div></dl>'
        '<p>We will close applications at the end of 2026.</p>')
    assert funding.deadline_sentence(real, date(2026, 12, 31)) == "Open until The end of 2026"
    assert nominate(real, "2026-12-31").deadline == date(2026, 12, 31)
    alone = funding.PageText((("The end of 2026",),))
    assert funding.deadline_sentence(alone, date(2026, 12, 31)) is None
    # A period end passes only right after a strong closing word (rule (ii)):
    # it dates a result, a spend or a programme's end more often than a
    # deadline, and a weak word anywhere would have printed those.
    for sentence, d, kept in (
            ("Deadline: end of March 2027", date(2027, 3, 31), True),
            ("Applications are open until the end of 2026.", date(2026, 12, 31), True),
            ("Applications close at the end of March 2027.", date(2027, 3, 31), True),
            ("We will announce decisions by the end of March 2027.", date(2027, 3, 31), False),
            ("Funding must be spent before the end of 2026.", date(2026, 12, 31), False),
            ("Grants are funded through the end of 2025 and close later.",
             date(2025, 12, 31), False),
            ("The programme ends at the end of June 2027.", date(2027, 6, 30), False),
            ("We will close applications at the end of 2026.", date(2026, 12, 31), False)):
        page = funding.PageText(((sentence,),))
        assert (funding.deadline_sentence(page, d) is not None) == kept, sentence
    # With another date in the sentence, only a strong closing word before it.
    both = "Applications open 1 February 2027 and close at the end of March 2027."
    assert nominate(both, "2027-03-31").deadline == date(2027, 3, 31)
    assert nominate(both, "2027-02-01").deadline is None
    # Counted as date-like everywhere the loose count is.
    assert funding.date_like_count("until the end of March 2027") == 1
    assert funding.holds_date_or_address("for founders; open until the end of 2026")
    assert not funding.open_sentence(
        "We review applications on a rolling basis until the end of 2026.",
        "We review applications on a rolling basis")


def test_a_date_is_read_only_inside_one_text_node():
    one = funding.PageText((("Applications close 27 January 2027",),))
    split = funding.PageText((("Applications close 27 January", "2027"),))
    assert funding.deadline_sentence(one, date(2027, 1, 27)) == "Applications close 27 January 2027"
    assert funding.deadline_sentence(split, date(2027, 1, 27)) is None
    assert split.text == one.text  # the model is shown the same words either way


def test_split_sentences_ends_at_a_stop_before_a_capital_and_at_a_semicolon():
    text = "Applications open 1 Feb. 2027; close Jan. 27, 2027. Interviews follow! ok? Yes"
    spans = funding.split_sentences(text, [(r[0], r[1], r[2]) for r in []])
    assert [text[a:b] for a, b in spans] == [
        "Applications open 1 Feb. 2027;", "close Jan. 27, 2027.", "Interviews follow! ok?",
        "Yes"]
    # A boundary never falls inside a written date.
    text = "Deadline Jan. Applications"  # not a date: splits
    assert len(funding.split_sentences(text)) == 2


@pytest.mark.parametrize("sentence, d", [
    ("Applications for this round close on December 11, 2026.", date(2026, 12, 11)),
    ("…must be completed (including references) no later than 12:00 midday UK time on "
     "27 January 2027", date(2027, 1, 27)),
    ("Final Deadline: December 11, 2026, 23:59 Anywhere on Earth (AoE)", date(2026, 12, 11)),
    ("Next deadline January 31st, 2027", date(2027, 1, 31)),
])
def test_the_four_real_deadline_sentences_still_pass(sentence, d):
    """From the live run of 2026-12-07 on ten real pages."""
    assert funding.deadline_sentence(funding.PageText.of_lines(sentence), d) == sentence


@pytest.mark.parametrize("page, d, found", [
    # (i) one date-like thing and a closing word anywhere in the sentence.
    ("Applications are open until 27 January 2027.", date(2027, 1, 27), True),
    ("27 January 2027 - applications close", date(2027, 1, 27), True),
    # (ii) a closing word right before the date, past on/the/at/is/of/date.
    ("Applications open 1 February 2027 and close 1 March 2027.", date(2027, 3, 1), True),
    ("The deadline date is the 1st of March 2027, after 1 February 2027.", date(2027, 3, 1), True),
    ("Deadline: 1 March 2027 (interviews 15 March 2027)", date(2027, 3, 1), True),
    # neither.
    ("Applications open 1 February 2027 and close 1 March 2027.", date(2027, 2, 1), False),
    ("The fellowship starts 1 June 2027 in London.", date(2027, 6, 1), False),
    ("Deadline: 1 March 2027 (interviews 15 March 2027)", date(2027, 3, 15), False),
    ("Decisions on 3 March 2027; the programme runs from June", date(2027, 3, 3), False),
    ("Apply by January 13, then interviews on 3 February 2027", date(2027, 2, 3), False),
])
def test_deadline_sentence_needs_one_date_or_a_closing_word_before_it(page, d, found):
    got = funding.deadline_sentence(funding.PageText.of_lines(page), d)
    assert (got is not None) == found, page


def test_a_sentence_over_the_limit_gives_no_date_and_refuses_nothing():
    q = "Applications " + "for the programme " * 13 + "close 27 January 2027"
    assert len(q) <= funding.QUOTE_MAX
    r = nominate(q, "2027-01-27")
    assert r.verdict == "open" and r.deadline_quote == q
    long = "Applications " + "for the programme " * 25 + "close 27 January 2027"
    assert len(long) > funding.QUOTE_MAX
    r = nominate(long, "2027-01-27")
    assert r.verdict == "open" and r.deadline is None


def test_the_known_kinds_that_pass_when_the_model_nominates_them():
    """Stated in docs/funding.md, rule 4: whether the sentence means the
    deadline is the model's reading, narrowed by (i)/(ii), and the reviewer
    sees the sentence."""
    for page, d in (("The programme runs until 30 June 2027.", "2027-06-30"),
                    ("Applications open on 3 February 2027 and close four weeks later.",
                     "2027-02-03")):
        assert nominate(page, d).deadline == date.fromisoformat(d), page


# --- The 2026-12-08 review's quote cases, as regressions --------------------------------


def test_the_model_no_longer_chooses_where_a_quote_is_cut():
    page = "Applications open 1 February 2027 and close 1 March 2027."
    assert nominate(page, "2027-02-01").deadline is None
    r = nominate(page, "2027-03-01")
    assert r.deadline == date(2027, 3, 1) and r.deadline_quote == page
    # A past opening date no longer closes an open read.
    r = nominate("Applications opened 10 January 2027 and close 1 March 2027.", "2027-01-10")
    assert r.verdict == "open" and r.deadline is None


def test_a_closing_word_in_the_next_sentence_or_cell_does_not_count():
    page = "The programme starts 1 February 2027. The deadline is 1 March 2027."
    assert nominate(page, "2027-02-01").deadline is None
    assert nominate(page, "2027-03-01").deadline_quote == "The deadline is 1 March 2027."
    table = step.parse_page("<table><tr><td>Interviews</td><td>15 February 2027</td>"
                            "<td>Deadline</td><td>1 February 2027</td></tr></table>")
    assert nominate(table, "2027-02-15").deadline is None
    assert nominate(table, "2027-02-01").deadline == date(2027, 2, 1)


@pytest.mark.parametrize("page, d", [
    ("2\u03038 February 2027 - applications close", "2027-02-08"),
    ("2\ufe0f8 February 2027 - applications close", "2027-02-08"),
    ("\u06628 February 2027 - applications close", "2027-02-08"),
    ("Applications close 1\u00b2 March 2027", "2027-03-12"),
    ("Applications close 1\u00b2 March 2027", "2027-03-01"),
    ("17 January 2027 - applications close", "2027-01-07"),
    ("28 February 2027 - applications close", "2027-02-08"),
])
def test_one_visible_number_is_never_split_into_another_date(page, d):
    assert nominate(page, d).deadline is None


def test_a_footnote_after_the_year_is_no_date_and_never_a_five_digit_year():
    r = nominate("Applications close 1 March 2027\u00b9", "2027-03-01")
    assert r.deadline is None
    assert funding.written_dates("Applications close 1 March 2027\u00b9") == []


@pytest.mark.parametrize("raw", [
    "<p><span style='display:block'>Applications close 27 January</span>"
    "<span style='display:block'>2028 cohort starts in June</span></p>",
    "<table><tr><td>Applications due 27 January</td><td>2028 cohort</td></tr></table>",
    "<dd>Applications due 27 January</dd><p>2028 cohort</p>",
    "<dl><dd>Deadline: 27 January</dd><dd>2028 cohort</dd></dl>",
    "<p>Deadline: 27 January</p><p>2028 cohort: twelve fellows</p>",
    "<xmp>Deadline: 27 January</xmp>2028 cohort",
    "<p>Deadline: <b>27 January</b> 2028</p>",
    "<p>Deadline: 27 January<!-- -->2028</p>",
    "<pre>Deadline: 27 January\n2028</pre>",
])
def test_a_year_from_another_node_is_never_stitched_on(raw):
    page = step.parse_page(raw)
    assert "27 January" in page.text and "2028" in page.text
    assert nominate(page, "2028-01-27").deadline is None


def test_a_soft_hyphen_or_lrm_never_refuses_the_read():
    """The page's sentence holds an invisible character: the read stands (it
    was refused three runs running); a date broken by one is not found."""
    for page in ("Applications close 27 Jan\u00aduary 2027",
                 "Applications close \u200e27 January 2027"):
        r = nominate(page, "2027-01-27")
        assert r.verdict == "open" and r.deadline is None
    r = nominate("Appli\u00adcations close 27 January 2027", "2027-01-27")
    assert r.deadline == date(2027, 1, 27)


# --- The final review round's page cases (2026-12-08), as regressions ---------------------


def test_only_tab_newline_form_feed_return_and_space_separators_are_whitespace():
    zs = "".join(chr(c) for c in range(0x110000) if unicodedata.category(chr(c)) == "Zs")
    assert funding._ZS == zs
    assert set(funding.SPACE_CHARS) == set("\t\n\f\r") | set(zs)
    # Anything else between the parts is not a date.
    for sep in ("\x1f", "\x85", "\x0b", "\x1c", "\N{LINE SEPARATOR}", "&#x1c;"):
        page = step.parse_page(f"<p>Applications close 27{sep}January{sep}2027.</p>")
        assert nominate(page, "2027-01-27").deadline is None, repr(sep)
    # A no-break space, a narrow one, a tab or a newline is still a space.
    for sep in ("&nbsp;", "\xa0", "\N{NARROW NO-BREAK SPACE}", "\t", "\n  "):
        page = step.parse_page(f"<p>Applications close 27{sep}January{sep}2027.</p>")
        r = nominate(page, "2027-01-27")
        assert r.deadline == date(2027, 1, 27), repr(sep)
        assert r.deadline_quote == "Applications close 27 January 2027."


def test_a_date_is_read_as_a_reader_sees_its_neighbours_and_inside_one_node():
    # "2<b>7 January 2027</b>" shows "27 January 2027": not 7 January (the
    # node's own edge is not what a reader sees), nor 27 (two nodes).
    page = step.parse_page("<p>Applications close 2<b>7 January 2027</b>.</p>")
    assert page.text == "Applications close 27 January 2027."
    assert nominate(page, "2027-01-07").deadline is None
    assert nominate(page, "2027-01-27").deadline is None
    # A digit straight after the year makes a five-digit number on the page.
    page = step.parse_page("<p>Applications close <b>1 March 2027</b>5</p>")
    assert page.text == "Applications close 1 March 20275"
    assert nominate(page, "2027-03-01").deadline is None
    # A space between the nodes: the date stands.
    page = step.parse_page("<p>Applications close <b>1 March 2027</b> 5pm</p>")
    assert nominate(page, "2027-03-01").deadline == date(2027, 3, 1)


def test_the_stored_sentence_joins_nodes_as_the_page_does():
    page = step.parse_page("<p>Appli<b>cations</b> close <b>27 January 2027</b>, 5pm "
                           "<a href='/x'>AoE</a>.</p>")
    r = nominate(page, "2027-01-27")
    assert r.deadline_quote == "Applications close 27 January 2027, 5pm AoE." == page.text
    # A cell boundary and dropped struck-out text keep a space; a comment and
    # a skipped element do not, as a browser draws them.
    assert step.page_text("<table><tr><td>Deadline</td><td>1 March 2027</td></tr></table>") \
        == "Deadline 1 March 2027"
    assert step.page_text("<p>a<s>b</s>c</p>") == "a c"
    assert step.page_text("<p>a<!-- x -->b<script>x</script>c</p>") == "abc"
    # Pages built by hand: every join is a space unless said otherwise.
    assert funding.PageText((("a", "b"),)).text == "a b"
    assert funding.PageText((("a", "b"),), (("",),)).text == "ab"
    with pytest.raises(ValueError):
        funding.PageText((("a", "b"),), (("x",),))


def test_format_characters_never_reach_a_stored_sentence():
    rlo = chr(0x202E)
    page = step.parse_page(f"<p>{rlo}Applications close 27 January 2027.</p>")
    r = nominate(page, "2027-01-27")
    assert r.deadline == date(2027, 1, 27)
    assert r.deadline_quote == "Applications close 27 January 2027."
    page = step.parse_page(f"<p>We review applications on a {rlo}rolling basis.</p>")
    r = validate(answer(deadline=None, rolling=True,
                        open_quote="review applications on a rolling basis"), page=page)
    assert r.rolling and r.open_quote == "We review applications on a rolling basis."


@pytest.mark.parametrize("page, d, want", [
    ("Applications will open later, on 1 February 2027, and close on 1 March 2027.",
     "2027-02-01", None),
    ("Applications open by 1 February 2027 and close by 1 March 2027.", "2027-02-01", None),
    ("Applications open by 1 February 2027 and close by 1 March 2027.", "2027-03-01",
     date(2027, 3, 1)),
    ("Deadline: 23 January 2027 (extended to 6 February 2027)", "2027-02-06",
     date(2027, 2, 6)),
    ("The 23 January 2027 deadline has been extended to 6 February 2027.", "2027-02-06",
     date(2027, 2, 6)),
    # "to" bridges only after "extended".
    ("Applications close 1 March 2027, due to the 1 April 2027 start.", "2027-04-01", None),
    ("Applications close 1 March 2027 and results come close to 1 April 2027.",
     "2027-04-01", None),
    ("Applications close 1 March 2027, due to the 1 April 2027 start.", "2027-03-01",
     date(2027, 3, 1)),
])
def test_rule_ii_takes_only_the_strong_closing_words(page, d, want):
    assert nominate(page, d).deadline == want


@pytest.mark.parametrize("raw", [
    "<p>Applications close <b>1 March 2027</b>5.</p>",
    "<p>Applications close <b>1 March 2027</b>-28.</p>",
    "<p>Applications close 2<b>7 January 2027</b>.</p>",
    "<p>Appli<b>cations</b> close <b>27 January 2027</b>, 5pm <a href='/x'>AoE</a>.</p>",
    "<p>We review applications on a roll<b>ing</b> basis.</p>",
    "<table><tr><td>Deadline</td><td>1 March 2027</td></tr></table>",
])
def test_the_page_the_step_reads_is_the_page_the_tests_parse(raw):
    """``read_page`` (what ``model_read`` and the probe call) once dropped the
    joins, so in production every node edge was a space and "<b>1 March
    2027</b>5" kept 1 March."""
    read, _links = step.read_page(raw, "https://org.example/f")
    parsed = step.parse_page(raw)
    assert read.text == parsed.text
    for d in (date(2027, 3, 1), date(2027, 1, 7), date(2027, 1, 27)):
        assert funding.deadline_sentence(read, d) == funding.deadline_sentence(parsed, d)
    assert funding.deadline_sentence(
        step.read_page("<p>Applications close <b>1 March 2027</b>5.</p>", "https://o.example/")[0],
        date(2027, 3, 1)) is None


@pytest.mark.parametrize("node, d", [
    ("Applications close 2\x0b7 January 2027.", "2027-01-07"),     # a control character is
    ("Applications close 2\x1f7 January 2027.", "2027-01-07"),     # not white space, and may
    ("Applications close 2\x857 January 2027.", "2027-01-07"),     # draw as nothing
    ("Applications close 1 March 2027\x0b5.", "2027-03-01"),
    ("Applications close 1 March 2027\x01.", "2027-03-01"),
    ("Applications close 2\u200b 7 January 2027.", "2027-01-07"),  # digit, zero-width, space
    ("Applications close 1 March 2027-\u200b28.", "2027-03-01"),   # a year range all the same
])
def test_a_control_or_format_character_never_hides_a_digit_beside_a_date(node, d):
    assert nominate(funding.PageText(((node,),)), d).deadline is None


def test_a_stored_sentence_carries_no_control_character():
    page = funding.PageText((("Applications\x01 close on 1 March 2027 \x02 at noon.",),))
    assert nominate(page, "2027-03-01").deadline_quote == \
        "Applications close on 1 March 2027 at noon."


@pytest.mark.parametrize("html, quote", [
    ("<p>Applications are reviewed on a rolling basis; the final deadline is 1 March 2027.</p>",
     "reviewed on a rolling basis"),
    ("<p>Contact us with any questions about the programme.</p>",
     "Contact us with any questions"),
    ("<p>Apply now...........</p>", "..........."),
    # A rolling word with nothing about applying is not a rolling sentence.
    ("<p>Contact us at any time with questions about the fellowship.</p>",
     "Contact us at any time"),
    ("<p>We are always happy to help.</p>", "We are always happy to help."),
    ("<p>Our ongoing work covers interpretability.</p>", "Our ongoing work covers"),
])
def test_rolling_needs_a_rolling_word_and_nothing_date_like_on_its_line(html, quote):
    r = validate(answer(deadline=None, rolling=True, open_quote=quote),
                 page=step.parse_page(html))
    assert r.rolling is False and r.open_quote is None


@pytest.mark.parametrize("sentence", [
    "Applications are reviewed on a rolling basis.", "We accept applications year-round.",
    "You can apply at any time.", "Applications are always welcome here.",
    "Apply anytime through the form.", "This is an ongoing call for proposals.",
    "Proposals are reviewed continuously by the panel.",
])
def test_each_rolling_word_is_enough(sentence):
    r = validate(answer(deadline=None, rolling=True, open_quote=sentence), page=sentence)
    assert r.rolling and r.open_quote == sentence


def test_a_read_that_keeps_a_date_is_never_also_rolling():
    page = ("Applications close 1 March 2027.\nContact us about your application at any time.")
    r = validate(answer(deadline="2027-03-01", rolling=True,
                        open_quote="Contact us about your application at any time."), page=page)
    assert r.deadline == date(2027, 3, 1) and r.rolling is False and r.open_quote is None
    assert any("rolling dropped" in p for p in r.problems)


@pytest.mark.parametrize("unit", [
    "1 March 2027;", "1 Mar 2027;", "open 1 March 2027 start 1 March 2027; ",
    "<td>start 1 March 2027 x 1 March 2027</td>", "rolling " * 49 + "x; ",
])
def test_the_sentence_search_is_linear_on_one_long_line(unit):
    """A 512 KB <p> of "1 Mar 2027;" took 50 s a call while each sentence
    scanned every date of its line. CPU time, so a busy box does not fail it:
    0.14-0.67 s a call here (18 Dec 2026), the line's dates and sentences
    included. The limit is 5 s, ten times under the bug: at 1 s a full suite
    on a busy machine failed it at 1.03 s."""
    raw = ("<p>" + unit * (512 * 1024 // len(unit)))[:512 * 1024]
    quote = "rolling rolling rolling"
    for call in (lambda p: funding.deadline_sentence(p, date(2027, 3, 1)),
                 lambda p: funding.open_sentence(p, quote),
                 lambda p: validate(answer(deadline="2027-03-01", rolling=True,
                                           open_quote=quote), page=p)):
        page = step.parse_page(raw)   # a fresh page: the call builds its lines
        started = time.process_time()
        call(page)
        assert time.process_time() - started < 5.0, unit


# --- Randomised: pages built from fragments, every date nominated -----------------------
#
# The oracle is the test's own record of what it wrote, never funding's: a date
# is WHOLE when a fragment wrote it out in plain ASCII inside one text node
# with a space or punctuation either side; BROKEN when a fragment only wrote it
# split across nodes, cells or blocks, glued to a combining mark, variation
# selector, non-ASCII digit or superscript, or struck out. DEADLINE marks a
# whole date a fragment wrote as the only date of "Applications close <date>."

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]


def _spell(d: date, rng) -> str:
    month = _MONTHS[d.month - 1]
    month = rng.choice([month, month[:3], "Sept" if d.month == 9 else month])
    day = str(d.day) + rng.choice(["", "", {1: "st", 2: "nd", 3: "rd"}.get(
        d.day % 10 if d.day not in (11, 12, 13) else 0, "th")])
    return rng.choice([f"{day} {month} {d.year}", f"{month} {day}, {d.year}",
                       f"{day} of {month} {d.year}"])


def _two_digit_day(rng) -> date:
    return date(rng.choice([2027, 2028]), rng.randint(1, 12), rng.randint(12, 28))


def _fragment(rng, whole, broken, deadline):
    """One fragment's HTML; records into the three sets as it writes."""
    d = date(rng.choice([2027, 2028]), rng.randint(1, 12), rng.randint(1, 28))
    kind = rng.randrange(11)
    if kind == 0:     # a plain deadline sentence in its own block
        text = _spell(d, rng)
        whole.setdefault(d, []).append(text)
        deadline.add(d)
        return f"<p>Applications close {text}.</p>"
    if kind == 1:     # a plain date that is not a deadline
        text = _spell(d, rng)
        whole.setdefault(d, []).append(text)
        return f"<p>The programme starts {text} in London.</p>"
    if kind == 2:     # two dates in one sentence: the closing one is the deadline
        e = d + timedelta(days=rng.randint(10, 60))
        a, b = _spell(d, rng), _spell(e, rng)
        whole.setdefault(d, []).append(a)
        whole.setdefault(e, []).append(b)
        deadline.add(e)
        return f"<p>Applications open {a} and close {b}.</p>"
    month = _MONTHS[d.month - 1]
    if kind == 3:     # split across inline nodes
        broken.add(d)
        sep = rng.choice(["<b>", "</b>", "<!-- x -->", "<span>", "<a href='#'>", "<br>"])
        return f"<p>Applications close {d.day} {month}{sep} {d.year}.</p>"
    if kind == 4:     # split across blocks
        broken.add(d)
        tag = rng.choice(["p", "div", "li", "h3"])
        return f"<{tag}>Applications close {d.day} {month}</{tag}><{tag}>{d.year} cohort</{tag}>"
    if kind == 5:     # split across cells, rows or terms
        broken.add(d)
        return rng.choice([
            f"<table><tr><td>Applications close {d.day} {month}</td><td>{d.year}</td></tr></table>",
            f"<dl><dt>Deadline: {d.day} {month}</dt><dd>{d.year}</dd></dl>",
            f"<table><tr><th>Deadline {d.day}</th><td>{month} {d.year}</td></tr></table>",
        ])
    if kind in (6, 7, 8):   # one visible number split by an invisible or foreign character
        d = _two_digit_day(rng)
        tail = date(d.year, d.month, d.day % 10 or 1)   # the date a split would read
        glue = {6: "\u0303", 7: "\ufe0f", 8: ""}[kind]
        first = str(d.day)[0] if kind != 8 else rng.choice(["\u0662", "\u0967", "\uff12"])
        broken.update({d, tail})
        return f"<p>{first}{glue}{d.day % 10 or 1} {month} {d.year} - applications close</p>"
    if kind == 9:     # a superscript beside the day or the year
        broken.add(d)
        if rng.random() < 0.5:
            if d.day <= 2:            # "1" and a superscript two fold to 12 under NFKC
                broken.add(date(d.year, d.month, d.day * 10 + 2))
            return f"<p>Applications close {d.day}\u00b2 {month} {d.year}</p>"
        return f"<p>Applications close {d.day} {month} {d.year}\u00b9</p>"
    # kind 10: struck out, with a plain later date beside it
    e = d + timedelta(days=rng.randint(5, 40))
    b = _spell(e, rng)
    broken.add(d)
    whole.setdefault(e, []).append(b)
    deadline.add(e)
    tag = rng.choice(["del", "s", "strike"])
    return f"<p>Deadline: <{tag}>{d.day} {month} {d.year}</{tag}> extended to {b}</p>"


@pytest.mark.parametrize("seed", range(6))
def test_random_pages_keep_only_dates_written_whole_in_one_node(seed):
    rng = random.Random(seed)
    kept_total = 0
    for _ in range(150):
        whole: dict[date, list[str]] = {}
        broken: set[date] = set()
        deadline: set[date] = set()
        frags = [_fragment(rng, whole, broken, deadline) for _ in range(rng.randint(1, 6))]
        rng.shuffle(frags)
        page = step.parse_page("<html><body>" + "".join(frags) + "</body></html>")
        for d in sorted(set(whole) | broken):
            r = validate(answer(deadline=d.isoformat()), page=page)
            assert r.verdict in ("open", "closed"), r.problems
            if r.deadline is not None:
                kept_total += 1
                assert r.deadline == d
                assert d in whole, (d, page.lines)          # never a split-only date
                assert any(t in r.deadline_quote for t in whole[d]), (r.deadline_quote, whole[d])
                assert any(r.deadline_quote in line for line in page.text.split("\n"))
            elif d in deadline:
                raise AssertionError(f"a plain deadline was lost: {d} in {page.lines}")
    assert kept_total > 100


# --- Name, funder and note -----------------------------------------------------------


@pytest.mark.parametrize("text", [
    "apply by 1 February 2027", "closes 1 Feb", "the 3rd of May", "June 30th",
    "due 12/01/2027", "2027-01-12", "12.1.27",
    "apply at evil.example/apply", "see www.example", "https://x.example", "email a@b",
    "Fast.ai", "ＥＸＡＭＰＬＥ．ＯＲＧ", "\u1369 January",
    # The 2026-12-08 review's table: every one of these used to pass.
    "closes 27/1", "deadline 27.01.", "27 janvier 2027", "27. Januar 2027",
    "the twenty-seventh of January", "January the 27th", "apply at example dot com",
    "example。com", "example[.]com", "example .com", "1st of the month",
    # ...and these were caught, and still are.
    "example.com", "EXAMPLE.ORG", "ｅｘａｍｐｌｅ．ｃｏｍ", "bit.ly/x", "Jan 27", "27th Jan",
    "a@b", "AISafety.com",
])
def test_holds_date_or_address_finds_a_day_or_an_address(text):
    assert funding.holds_date_or_address(text)


@pytest.mark.parametrize("text", [
    "$19.2k for 12 months", "e.g. U.S. residents", "Spring 2027", "February to June 2027",
    "MATS Summer 2027", "up to 3 grants of $50,000", "for 2026-27", "Ph.D. students", "",
    "for interpretability researchers; up to 12 months' funding", "up to 12.5% of costs",
    "e.g. researchers in the U.K.", "for early-career researchers; £1.5 million in total",
])
def test_holds_date_or_address_lets_plain_notes_through(text):
    assert not funding.holds_date_or_address(text)


@pytest.mark.parametrize("key, value", [
    ("name", "Example Fellowship (apply by 1 February 2027)"),
    ("name", "Example Fellowship at example.org"),
    ("funder", "Example Foundation, grants@example.org"),
])
def test_a_name_or_funder_with_a_date_or_address_refuses_the_read(key, value):
    r = validate(answer(**{key: value}))
    assert r.verdict == "refused" and any("date or an address" in p for p in r.problems)


def test_a_note_with_a_date_or_address_is_dropped_and_the_row_stands():
    for note in ("apply at evil.example/apply before 1 Feb 2027", "deadline 27 January"):
        r = validate(answer(note=note))
        assert r.verdict == "open" and r.note == "" and r.deadline == date(2027, 1, 27)
        assert any("note dropped" in p for p in r.problems)
    assert validate(answer(note="for researchers; Summer 2027")).note == \
        "for researchers; Summer 2027"


# --- State -------------------------------------------------------------------------------


def _row(**kw) -> FundingOpportunity:
    url = kw.pop("url", URL)
    base = dict(url=url, url_key=funding.url_key(url), name="Example Fellowship",
                funder="Example Foundation", kind="fellowship", note="for researchers",
                deadline=None, deadline_quote=None, rolling=False,
                first_seen_at=NOW - timedelta(days=2), last_read_at=NOW - timedelta(days=2),
                read_failures=0, fact_quotes={})
    base.update(kw)
    return FundingOpportunity(**base)


def test_state_reads_four_facts_in_order():
    t = date(2027, 1, 20)
    assert funding.state(_row(), t) == "open"
    assert funding.state(_row(deadline=t), t) == "open"
    assert funding.state(_row(deadline=t - timedelta(days=1)), t) == "closed"
    assert funding.state(_row(closed_at=NOW), t) == "closed"
    assert funding.state(_row(closed_at=NOW, dismissed_at=NOW), t) == "dismissed"
    assert funding.state(_row(deadline=t - timedelta(days=9), dismissed_at=NOW), t) == "dismissed"


def test_today_anywhere_is_the_date_at_utc_minus_12():
    # 11:59 UTC on the 27th is 23:59 on the 26th at UTC−12: a deadline of the
    # 26th is still open somewhere; at 12:00 UTC it has passed everywhere.
    row = _row(deadline=date(2027, 1, 26))
    before = datetime(2027, 1, 27, 11, 59, tzinfo=timezone.utc)
    after = datetime(2027, 1, 27, 12, 0, tzinfo=timezone.utc)
    assert funding.today_anywhere(before) == date(2027, 1, 26)
    assert funding.state(row, funding.today_anywhere(before)) == "open"
    assert funding.state(row, funding.today_anywhere(after)) == "closed"
    # A naive datetime (a SQLite round-trip) is UTC.
    assert funding.today_anywhere(before.replace(tzinfo=None)) == date(2027, 1, 26)
    # Sydney's morning is still the previous day at UTC−12.
    sydney_morning = datetime(2027, 1, 27, 8, 0, tzinfo=timezone(timedelta(hours=11)))
    assert funding.today_anywhere(sydney_morning) == date(2027, 1, 26)


def test_url_key_sheds_what_does_not_identify_the_page():
    assert funding.url_key("HTTPS://Fund.Example.org/fellowship/?utm_source=x#apply") == URL
    assert funding.url_key("https://fund.example.org/fellowship") == funding.url_key(
        "https://FUND.example.org/fellowship/")
    assert funding.url_key("https://fund.example.org/f?id=2") != funding.url_key(
        "https://fund.example.org/f?id=3")
    # http and https, and a leading www., are one page.
    assert funding.url_key("http://www.fund.example.org/fellowship") == URL
    assert funding.url_key("http://fund.example.org:8080/f") != funding.url_key(
        "https://fund.example.org/f")


@pytest.mark.parametrize("bad", ["https://[oops", "http://[::1", "https://a:99999999/x",
                                 "", None, 5, "javascript:alert(1)", "//no-scheme.example"])
def test_url_helpers_never_raise(bad):
    assert not funding.is_lead_url(bad) or bad == "https://a:99999999/x"
    funding.url_key(bad if isinstance(bad, str) else None)
    assert isinstance(funding.host_of(bad if isinstance(bad, str) else None), str)


def test_a_urls_length_is_counted_in_bytes():
    """The unique index on ``url_key`` holds about 2,700 bytes on Postgres:
    1,500 three-byte characters are under 2000 characters and over that."""
    assert funding.is_lead_url("https://org.example/" + "x" * 1900)
    assert not funding.is_lead_url("https://org.example/" + "\u4e2d" * 1500)
    assert funding.is_lead_url("https://org.example/" + "\u4e2d" * 600)
    assert not funding.is_lead_url("https://org.example/\ud800" + "x" * 2000)


@pytest.mark.parametrize("text", [
    "Applications are now open for the 2027 Example Fellowship",
    "Open Philanthropy launches a request for proposals on AI evaluations",
    "New RFP: interpretability tooling", "Apply by 27 January",
    "The grant round for alignment research opens", "Now accepting applications",
    "Call for applications: AI governance summer programme",
    "Funding opportunities in AI security", "PhD scholarships in AI safety",
])
def test_lead_pattern_finds_things_to_apply_to(text):
    assert funding.LEAD_PATTERN.search(text)


@pytest.mark.parametrize("text", [
    "Anthropic raises $5bn in a new funding round", "Startup closes Series B led by a16z",
    "The lab announced a $250 million compute grant", "OpenAI's new model tops the leaderboard",
])
def test_lead_pattern_leaves_out_funding_rounds_and_news(text):
    assert not funding.LEAD_PATTERN.search(text)


# --- What happens to a read ------------------------------------------------------------


def _read(verdict="open", **kw) -> funding.Read:
    base = dict(name="Example Fellowship", funder="Example Foundation", kind="fellowship",
                note="for researchers")
    if verdict in ("open", "closed", "unclear"):
        base.update(kw)
        base.setdefault("nominated", base.get("deadline"))  # the model nominated what was kept
        return funding.Read(verdict, **base)
    return funding.Read(verdict, **kw)


async def _lead(session, url=URL):
    return (await session.execute(
        select(FundingLead).where(FundingLead.url_key == funding.url_key(url))
    )).scalar_one_or_none()


async def _rows(session):
    return (await session.execute(select(FundingOpportunity))).scalars().all()


async def test_open_with_no_row_makes_an_unannounced_row_at_the_final_url(session):
    rec = await funding.record_read(
        session, _read(deadline=date(2027, 1, 27), deadline_quote=QUOTE),
        url="https://t.example/abc", final_url=URL + "/", page=PAGE, source="ingest",
        now=NOW)
    assert rec.outcome == "open" and rec.created
    (row,) = await _rows(session)
    assert row.url == URL + "/" and row.url_key == URL
    assert row.deadline == date(2027, 1, 27) and row.deadline_quote == QUOTE
    assert row.announced_issue_id is None and row.last_read_at == NOW
    lead = await _lead(session, "https://t.example/abc")
    assert (lead.outcome, lead.attempts, lead.opportunity_id) == ("open", 1, row.id)


async def test_open_on_the_rows_own_page_confirms_it(session):
    row = _row(deadline=date(2027, 1, 27), deadline_quote=QUOTE, read_failures=2)
    session.add(row)
    await session.flush()
    rec = await funding.record_read(session, _read(deadline=date(2027, 1, 27),
                                                   deadline_quote=QUOTE),
                                    url=URL, page=PAGE, now=NOW)
    assert rec.row is row and not rec.created
    assert row.last_read_at == NOW and row.read_failures == 0 and row.deadline_history is None
    assert len(await _rows(session)) == 1


async def test_a_moved_deadline_replaces_the_old_one_and_rearms_a_sent_reminder(session):
    sent = Issue(run_date=date(2027, 1, 19), status=IssueStatus.SENT)
    session.add(sent)
    await session.flush()
    row = _row(deadline=date(2027, 1, 22), deadline_quote="Closes 22 January 2027.",
               announced_issue_id=sent.id, reminded_issue_id=sent.id)
    session.add(row)
    await session.flush()
    drain_anomalies()
    await funding.record_read(session, _read(deadline=date(2027, 1, 27), deadline_quote=QUOTE),
                              url=URL, page=PAGE, now=NOW)
    assert row.deadline == date(2027, 1, 27) and row.deadline_quote == QUOTE
    assert row.reminded_issue_id is None and row.announced_issue_id == sent.id
    assert row.deadline_history == [{"deadline": "2027-01-22", "quote": "Closes 22 January 2027.",
                                     "seen_at": NOW.isoformat()}]
    notes = drain_anomalies()
    assert any(n["stage"] == "funding" and "moved from 22 Jan 2027 to 27 Jan 2027"
               in n["message"] for n in notes)


async def test_an_earlier_deadline_keeps_a_sent_reminder(session):
    row = _row(deadline=date(2027, 1, 29), deadline_quote="Closes 29 January 2027.",
               reminded_issue_id=uuid.uuid4())
    session.add(row)
    await session.flush()
    await funding.record_read(session, _read(deadline=date(2027, 1, 27), deadline_quote=QUOTE),
                              url=URL, page=PAGE, now=NOW)
    assert row.deadline == date(2027, 1, 27) and row.reminded_issue_id is not None


async def test_an_open_read_with_no_date_keeps_the_old_one_only_while_its_sentence_is_there(session):
    row = _row(deadline=date(2027, 1, 27), deadline_quote=QUOTE)
    session.add(row)
    await session.flush()
    await funding.record_read(session, _read(), url=URL, page=PAGE, now=NOW)
    assert row.deadline == date(2027, 1, 27) and row.deadline_history is None
    await funding.record_read(session, _read(), url=URL,
                              page="Example Fellowship. Dates to be announced.", now=NOW)
    assert row.deadline is None and row.deadline_quote is None
    assert row.deadline_history[-1]["deadline"] == "2027-01-27"


async def test_same_as_links_the_lead_and_changes_nothing_on_the_row(session):
    row = _row(deadline=date(2027, 1, 27), deadline_quote=QUOTE)
    session.add(row)
    await session.flush()
    before = row.last_read_at
    rec = await funding.record_read(
        session, _read(deadline=date(2027, 2, 3), deadline_quote="Closes 3 February 2027.",
                       same_as=str(row.id)),
        url="https://news.example.com/story", page="Closes 3 February 2027.",
        source="ingest", now=NOW)
    assert rec.outcome == "open" and rec.row is row and not rec.created
    assert row.deadline == date(2027, 1, 27) and row.last_read_at == before
    assert len(await _rows(session)) == 1
    assert (await _lead(session, "https://news.example.com/story")).opportunity_id == row.id
    # ...and a "closed" read of another page never closes it.
    await funding.record_read(session, _read("closed", same_as=str(row.id)),
                              url="https://news.example.com/old", page="", source="ingest",
                              now=NOW)
    assert row.closed_at is None


async def test_closed_with_no_row_is_a_lead_outcome_only(session):
    rec = await funding.record_read(session, _read("closed"), url=URL, page=PAGE,
                                    source="scout", now=NOW)
    assert rec.outcome == "closed" and rec.row is None and not await _rows(session)
    assert (await _lead(session)).outcome == "closed"


async def test_closed_on_the_rows_own_page_closes_it(session):
    row = _row()
    session.add(row)
    await session.flush()
    await funding.record_read(session, _read("closed"), url=URL, page=PAGE, now=NOW)
    assert row.closed_at == NOW and row.closed_reason == "page_closed"


@pytest.mark.parametrize("read, outcome", [
    (funding.Read("unclear"), "unclear"),
    (funding.Read("refused", problems=("x",)), "unreadable"),
    (None, "unreadable"),
    (funding.Read("not_opportunity"), "not_opportunity"),
    (funding.Read("points_elsewhere", official_urls=(LINKS[0],)), "points_elsewhere"),
])
async def test_a_failed_read_with_no_row_is_a_lead_outcome_only(session, read, outcome):
    rec = await funding.record_read(session, read, url=URL, page=PAGE, source="ingest",
                                    now=NOW)
    assert rec.outcome == outcome and rec.row is None and not await _rows(session)
    lead = await _lead(session)
    assert lead.outcome == outcome and lead.attempts == 1
    if outcome == "points_elsewhere":
        assert rec.official_urls == (LINKS[0],)


@pytest.mark.parametrize("read", [
    funding.Read("unclear"), None, funding.Read("not_opportunity"),
    funding.Read("points_elsewhere", official_urls=(LINKS[0],)),
])
async def test_three_failed_reads_close_an_undated_row_as_page_gone(session, read):
    row = _row()
    session.add(row)
    await session.flush()
    drain_anomalies()
    for n in (1, 2):
        await funding.record_read(session, read, url=URL, page=PAGE, now=NOW)
        assert row.read_failures == n and row.closed_at is None
    await funding.record_read(session, read, url=URL, page=PAGE, now=NOW)
    assert row.closed_reason == "page_gone" and row.closed_at == NOW
    assert any(n["stage"] == "funding" and "page_gone" in n["message"]
               for n in drain_anomalies())


async def test_a_refused_read_is_the_models_failure_never_the_pages(session):
    """The 2026-12-08 review: a refused answer counted toward page_gone, so
    three bad answers closed a live row. Now it stamps the attempt and
    nothing else; the lead reads unreadable with its attempt counted."""
    row = _row(read_failures=2)
    session.add(row)
    await session.flush()
    last_read = row.last_read_at
    for _ in range(5):
        rec = await funding.record_read(session, funding.Read("refused", problems=("x",)),
                                        url=URL, page=PAGE, now=NOW)
        assert rec.outcome == "unreadable" and rec.row is row
    assert row.read_failures == 2 and row.closed_at is None
    assert row.last_attempt_at == NOW and row.last_read_at == last_read
    # Also on the last look: a refused read never closes the row.
    row.deadline, row.deadline_quote = date(2027, 1, 18), "Closes 18 January 2027."
    await funding.record_read(session, funding.Read("refused"), url=URL, page=PAGE, now=NOW,
                              row=row, last_look=True)
    assert row.closed_at is None


async def test_a_dated_row_never_closes_as_page_gone(session):
    row = _row(deadline=date(2027, 1, 27), deadline_quote=QUOTE)
    session.add(row)
    await session.flush()
    for _ in range(5):
        await funding.record_read(session, None, url=URL, page="", now=NOW)
    assert row.read_failures == 5 and row.closed_at is None
    # A good read resets the count.
    await funding.record_read(session, _read(deadline=date(2027, 1, 27), deadline_quote=QUOTE),
                              url=URL, page=PAGE, now=NOW)
    assert row.read_failures == 0


async def test_a_dismissed_rows_page_does_nothing_ever(session):
    row = _row(dismissed_at=NOW - timedelta(days=1))
    session.add(row)
    await session.flush()
    for read in (_read(deadline=date(2027, 1, 27), deadline_quote=QUOTE), _read("closed"), None):
        rec = await funding.record_read(session, read, url=URL, page=PAGE,
                                        source="ingest", now=NOW)
        assert rec.outcome == "dismissed" and rec.row is None
    assert len(await _rows(session)) == 1
    assert row.closed_at is None and row.read_failures == 0 and row.deadline is None


async def test_only_closed_rows_match_an_open_read_makes_a_new_round(session):
    old = _row(deadline=date(2026, 1, 27), deadline_quote="Closes 27 January 2026.")
    session.add(old)
    await session.flush()
    rec = await funding.record_read(session, _read("closed"), url=URL, page=PAGE,
                                    source="ingest", now=NOW)
    assert rec.row is None and len(await _rows(session)) == 1
    rec = await funding.record_read(session, _read(deadline=date(2027, 1, 27),
                                                   deadline_quote=QUOTE),
                                    url=URL, page=PAGE, source="ingest", now=NOW)
    assert rec.created and rec.row is not old and rec.row.url_key == old.url_key
    assert old.deadline == date(2026, 1, 27)  # the old round is untouched


async def test_same_as_a_dismissed_row_creates_nothing_and_settles_the_lead(session):
    gone = _row(dismissed_at=NOW - timedelta(days=3))
    session.add(gone)
    await session.flush()
    rec = await funding.record_read(
        session, _read(deadline=date(2027, 1, 27), deadline_quote=QUOTE, same_as=str(gone.id)),
        url="https://other.example.org/apply", page=PAGE, source="ingest", now=NOW)
    assert rec.outcome == "dismissed" and rec.row is gone and not rec.created
    assert len(await _rows(session)) == 1
    lead = await _lead(session, "https://other.example.org/apply")
    assert (lead.outcome, lead.opportunity_id) == ("dismissed", gone.id)
    assert not funding.lead_is_due(lead, "dismissed", NOW + timedelta(days=400))


async def test_same_as_rows_are_the_open_and_dismissed_newest_first(session):
    rows = [_row(url=f"https://o.example/{n}", name=f"R{n}",
                 first_seen_at=NOW - timedelta(days=10 - n)) for n in range(5)]
    rows[1].dismissed_at = NOW
    rows[2].closed_at = NOW
    rows[3].deadline = date(2027, 1, 1)           # closed by its date
    session.add_all(rows)
    await session.flush()
    got = await funding.same_as_rows(session, TODAY, 80)
    assert [r.name for r in got] == ["R4", "R1", "R0"]
    assert [r.name for r in await funding.same_as_rows(session, TODAY, 2)] == ["R4", "R1"]


async def test_a_recheck_reads_its_own_row_wherever_the_fetch_ended(session):
    """B6: with the row given, an older open row at the final address is never
    the one the read changes."""
    a = _row(url="https://o.example/a", first_seen_at=NOW - timedelta(days=5))
    b = _row(url="https://o.example/b", first_seen_at=NOW - timedelta(days=40))
    session.add_all([a, b])
    await session.flush()
    await funding.record_read(session, _read(deadline=date(2027, 1, 27), deadline_quote=QUOTE),
                              url=a.url, final_url=b.url, page=PAGE, now=NOW, row=a)
    assert a.deadline == date(2027, 1, 27) and a.last_attempt_at == NOW
    assert b.deadline is None and b.last_attempt_at is None


async def test_the_last_look_reopens_a_row_only_on_a_later_date(session):
    sent = Issue(run_date=date(2027, 1, 10), status=IssueStatus.SENT)
    session.add(sent)
    await session.flush()
    row = _row(deadline=date(2027, 1, 18), deadline_quote="Closes 18 January 2027.",
               announced_issue_id=sent.id, reminded_issue_id=sent.id)
    session.add(row)
    await session.flush()
    assert funding.state(row, TODAY) == "closed"
    # Nothing new on the page (or a failed fetch, or a page with no date): it stays closed.
    for read in (None, _read(), _read("unclear"), _read("closed")):
        await funding.record_read(session, read, url=row.url, page="Closes 18 January 2027.",
                                  now=NOW, row=row, last_look=True)
        assert funding.state(row, TODAY) == "closed" and row.deadline == date(2027, 1, 18)
        assert row.closed_at is None and row.read_failures == 0 and row.last_attempt_at == NOW
    # An extension re-opens it and re-arms the reminder.
    drain_anomalies()
    await funding.record_read(session, _read(deadline=date(2027, 1, 27), deadline_quote=QUOTE),
                              url=row.url, page=PAGE, now=NOW, row=row, last_look=True)
    assert funding.state(row, TODAY) == "open" and row.deadline == date(2027, 1, 27)
    assert row.reminded_issue_id is None and row.last_read_at == NOW
    assert any("moved from 18 Jan 2027" in n["message"] for n in drain_anomalies())


# --- The table of cases (docs/funding.md), end to end: validate then record ------------


async def _read_own_page(session, row, page, deadline):
    """The model reads ``row``'s own page and nominates ``deadline`` (or none)."""
    r = funding.validate_read(answer(deadline=deadline), page, LINKS, TODAY)
    assert r.verdict == "open", r.problems
    await funding.record_read(session, r, url=row.url, page=page, now=NOW, row=row)
    return r


@pytest.mark.parametrize("old, page, nominated, want_date, want_quote", [
    # A date, and our code finds a sentence for it: kept with that sentence.
    (None, PAGE, "2027-01-27", date(2027, 1, 27), QUOTE),
    # A date our code cannot find, the old one still found: the old one is kept
    # (one odd answer must not strip a date whose sentence is still there).
    (date(2027, 1, 27), PAGE, "2027-01-28", date(2027, 1, 27), QUOTE),
    # A date our code cannot find and the old one gone too: undated.
    (date(2027, 1, 27), "Example Fellowship 2027. Dates to be announced soon.",
     "2027-01-28", None, None),
    # No date, the old one still found: kept, its sentence refreshed.
    (date(2027, 1, 27), PAGE.replace("at 23:59 AoE", "(extended)"), None, date(2027, 1, 27),
     "Applications close 27 January 2027 (extended)."),
    # No date, the old one no longer found: undated, the old one to history.
    (date(2027, 1, 27), "Example Fellowship 2027. Dates to be announced.", None, None, None),
    # No date and none before: undated.
    (None, PAGE, None, None, None),
])
async def test_the_table_of_cases(session, old, page, nominated, want_date, want_quote):
    row = _row(deadline=old, deadline_quote="Closes 27 January 2027." if old else None)
    session.add(row)
    await session.flush()
    await _read_own_page(session, row, page, nominated)
    assert (row.deadline, row.deadline_quote) == (want_date, want_quote)
    if old is not None and want_date != old:
        assert row.deadline_history[-1]["deadline"] == old.isoformat()


async def test_the_last_look_reopens_only_on_an_extension_never_next_years_round(session):
    """The 2026-12-08 review: next year's round on the same page re-opened the
    old row (and re-armed its sent reminder). Only a later date within
    FUNDING_EXTENSION_MAX_DAYS of the old one is an extension."""
    assert config.FUNDING_EXTENSION_MAX_DAYS == 45
    for new, reopens in ((date(2027, 3, 4), True), (date(2027, 3, 5), False),
                         (date(2028, 1, 18), False), (date(2027, 1, 17), False)):
        row = _row(url=f"https://o.example/{new}", deadline=date(2027, 1, 18),
                   deadline_quote="Closes 18 January 2027.", reminded_issue_id=uuid.uuid4())
        session.add(row)
        await session.flush()
        page = f"Example Fellowship. Applications close {new:%d %B %Y}."
        r = nominate(page, new.isoformat())
        assert r.deadline == new
        await funding.record_read(session, r, url=row.url, page=page, now=NOW, row=row,
                                  last_look=True)
        if reopens:
            assert row.deadline == new and row.reminded_issue_id is None
        else:
            assert row.deadline == date(2027, 1, 18) and row.reminded_issue_id is not None
            assert funding.state(row, TODAY) == "closed"


async def test_notes_given_a_list_are_collected_not_filed(session):
    row = _row(read_failures=2)
    session.add(row)
    await session.flush()
    drain_anomalies()
    notes: list[str] = []
    await funding.record_read(session, None, url=URL, page="", now=NOW, notes=notes)
    assert row.closed_reason == "page_gone"
    assert len(notes) == 1 and "page_gone" in notes[0] and drain_anomalies() == []


# The final review round: the page still writes the row's own date, and last
# year's; the model says open but nominates last year's.
PAST_PAGE = ("Applications close 23 January 2027. "
             "Last year's round closed on 1 March 2026.")


async def test_a_past_nomination_leaves_an_open_row_whose_own_date_is_still_on_its_page(
        session):
    row = _row(deadline=date(2027, 1, 23), deadline_quote="Applications close 23 January 2027.")
    session.add(row)
    await session.flush()
    read = nominate(PAST_PAGE, "2026-03-01")
    assert read.verdict == "closed" and read.closed_by_past_date
    assert "read as closed" in " ".join(read.problems)   # still reported
    before = row.last_read_at
    rec = await funding.record_read(session, read, url=URL, page=PAST_PAGE, now=NOW, row=row)
    assert rec.outcome == "unreadable"
    assert row.closed_at is None and row.closed_reason is None
    assert row.deadline == date(2027, 1, 23) and row.deadline_history is None
    assert row.last_attempt_at == NOW and row.last_read_at == before   # attempted, not confirmed
    assert row.read_failures == 0
    # The same answer reached through a lead of the row's own page.
    lead_rec = await funding.record_read(session, read, url=URL, page=PAST_PAGE, now=NOW,
                                         source="ingest")
    assert lead_rec.outcome == "unreadable" and row.closed_at is None


@pytest.mark.parametrize("case", ["no row", "undated row", "own date gone", "said unclear"])
async def test_a_past_nomination_closes_as_any_closed_read_in_every_other_case(session, case):
    status = "unclear" if case == "said unclear" else "open"
    read = nominate(PAST_PAGE, "2026-03-01", status=status)
    assert read.verdict == "closed" and read.closed_by_past_date == (status == "open")
    if case == "no row":
        rec = await funding.record_read(session, read, url=URL, page=PAST_PAGE, now=NOW,
                                        source="ingest")
        assert rec.outcome == "closed" and await _rows(session) == []
        assert (await _lead(session)).outcome == "closed"
        return
    deadline = {"undated row": None, "own date gone": date(2027, 1, 25),
                "said unclear": date(2027, 1, 23)}[case]
    row = _row(deadline=deadline)
    session.add(row)
    await session.flush()
    rec = await funding.record_read(session, read, url=URL, page=PAST_PAGE, now=NOW, row=row)
    assert rec.outcome == "closed"
    assert row.closed_at == NOW and row.closed_reason == "page_closed"


# --- Removal sweeps every unsent edition ---------------------------------------------------


async def _edition(session, run_date, status, rows):
    issue = Issue(run_date=run_date, status=status,
                  funding=[{"opportunity_id": str(r.id), "why": "new", "name": r.name,
                            "url": r.url} for r in rows] or None)
    session.add(issue)
    await session.flush()
    return issue


async def test_removal_takes_the_line_out_of_every_unsent_edition_never_a_sent_one(session):
    a = _row(url="https://o.example/a", name="A")
    b = _row(url="https://o.example/b", name="B")
    session.add_all([a, b])
    await session.flush()
    sent1 = await _edition(session, date(2027, 1, 15), IssueStatus.SENT, [a, b])
    sent2 = await _edition(session, date(2027, 1, 17), IssueStatus.SENT, [a])
    held = await _edition(session, date(2027, 1, 19), IssueStatus.IN_REVIEW, [a])
    assembled = await _edition(session, date(2027, 1, 20), IssueStatus.ASSEMBLED, [a, b])
    expired = await _edition(session, date(2027, 1, 16), IssueStatus.EXPIRED, [a])
    today = await _edition(session, date(2027, 1, 21), IssueStatus.IN_REVIEW, [b, a])
    removed = await funding.remove_lines(session, today, [str(a.id)], now=NOW)
    assert [e["name"] for e in removed] == ["A"] and isinstance(removed, list)
    assert [e["name"] for e in today.funding] == ["B"]
    assert held.funding is None                                   # emptied: NULL
    assert [e["name"] for e in assembled.funding] == ["B"]
    assert len(sent1.funding) == 2 and len(sent2.funding) == 1  # never a sent edition
    assert len(expired.funding) == 1
    assert removed.sent_run_dates == {str(a.id): [date(2027, 1, 15), date(2027, 1, 17)]}
    assert a.dismissed_at == NOW and b.dismissed_at is None
    # Nothing named: nothing changes, and the answer is still a list.
    again = await funding.remove_lines(session, today, [str(a.id)])
    assert again == [] and again.sent_run_dates == {}


async def test_removal_never_rewrites_an_edition_that_went_sent_after_it_looked(
        session, monkeypatch):
    """The 2026-12-08 review: the sweep wrote other editions by primary key
    with no status check, so a held edition sent by hand mid-removal lost a
    line it had already mailed. The status is in the UPDATE's WHERE now: here
    the held edition goes SENT between the sweep's SELECT and its UPDATE (the
    SELECT's row lock stops that on Postgres; SQLite has none), and the
    final round's review: it is reported with the sent editions."""
    a = _row(url="https://o.example/a", name="A")
    session.add(a)
    await session.flush()
    held = await _edition(session, date(2027, 1, 19), IssueStatus.IN_REVIEW, [a])
    other = await _edition(session, date(2027, 1, 20), IssueStatus.ASSEMBLED, [a])
    today = await _edition(session, date(2027, 1, 21), IssueStatus.IN_REVIEW, [a])
    real_execute = session.execute
    raced = []
    selects = []

    async def racing_execute(stmt, *args, **kw):
        if getattr(stmt, "is_select", False):
            selects.append(str(stmt.compile(dialect=postgresql.dialect())))
        if getattr(stmt, "is_update", False) and not raced:
            raced.append(True)  # a manual send lands first
            await real_execute(update(Issue).where(Issue.id == held.id)
                               .values(status=IssueStatus.SENT))
        return await real_execute(stmt, *args, **kw)

    monkeypatch.setattr(session, "execute", racing_execute)
    removed = await funding.remove_lines(session, today, [str(a.id)], now=NOW)
    monkeypatch.undo()
    assert raced
    assert removed.sent_run_dates == {str(a.id): [date(2027, 1, 19)]}
    locked = [s for s in selects
              if "FROM ai_news.issues" in s and s.rstrip().endswith("FOR UPDATE")]
    assert locked and all("issues.id IN" in s for s in locked), selects   # only those listing it
    for issue in (held, other):
        await session.refresh(issue)
    assert held.status == IssueStatus.SENT and len(held.funding) == 1   # left as sent
    assert not isinstance(other.funding, list)                           # unsent: emptied
    assert today.funding is None


# --- Leads ---------------------------------------------------------------------------------


def _l(outcome, attempts=1, read_days_ago=1):
    return FundingLead(url=URL, url_key=URL, source="ingest", outcome=outcome,
                       attempts=attempts, first_seen_at=NOW - timedelta(days=60),
                       read_at=NOW - timedelta(days=read_days_ago))


def test_lead_is_due_follows_the_seen_set_and_its_exceptions(monkeypatch):
    monkeypatch.setattr(config, "FUNDING_LEAD_RETRY_DAYS", 30)
    assert funding.lead_is_due(None, None, NOW)
    assert funding.lead_is_due(_l("pending", attempts=0), None, NOW)
    assert funding.lead_is_due(_l("unreadable", attempts=2), None, NOW)
    assert not funding.lead_is_due(_l("unreadable", attempts=3), None, NOW)
    assert not funding.lead_is_due(_l("closed", read_days_ago=29), None, NOW)
    # A spent lead that turns up again a week or more after its last attempt
    # gets one more (2026-12-19: aisafety.ca, down three mornings, was lost).
    monkeypatch.setattr(config, "FUNDING_RECHECK_DAYS", 7)
    assert not funding.lead_is_due(_l("unreadable", attempts=3, read_days_ago=6), None, NOW)
    assert funding.lead_is_due(_l("unreadable", attempts=3, read_days_ago=7), None, NOW)
    assert funding.lead_is_due(_l("unreadable", attempts=5, read_days_ago=7), None, NOW)
    assert funding.lead_is_due(_l("closed", read_days_ago=30), None, NOW)
    # A page that gave no sign either way is asked again after a week, not a month.
    monkeypatch.setattr(config, "FUNDING_RECHECK_DAYS", 7)
    assert not funding.lead_is_due(_l("unclear", read_days_ago=6), None, NOW)
    assert funding.lead_is_due(_l("unclear", read_days_ago=7), None, NOW)
    assert not funding.lead_is_due(_l("open", read_days_ago=90), "open", NOW)
    assert not funding.lead_is_due(_l("open", read_days_ago=29), "closed", NOW)
    assert funding.lead_is_due(_l("open", read_days_ago=31), "closed", NOW)
    for outcome in ("not_opportunity", "points_elsewhere", "dismissed"):
        assert not funding.lead_is_due(_l(outcome, read_days_ago=900), None, NOW)
    # A naive read_at (SQLite) is UTC.
    lead = _l("closed", read_days_ago=31)
    lead.read_at = lead.read_at.replace(tzinfo=None)
    assert funding.lead_is_due(lead, None, NOW)


# --- What goes in an edition ------------------------------------------------------------


async def _add(session, **kw):
    row = _row(url=kw.pop("url", f"https://fund.example.org/{uuid.uuid4().hex[:8]}"), **kw)
    session.add(row)
    await session.flush()
    return row


async def _select(session, run_date=RUN_DATE):
    return [(l.row.name, l.why) for l in
            await funding.select_for_edition(session, run_date, now=NOW)]


async def test_new_rows_are_listed_soonest_first_up_to_the_cap(session, monkeypatch):
    monkeypatch.setattr(config, "FUNDING_MAX_NEW", 3)
    await _add(session, name="undated")
    await _add(session, name="far", deadline=date(2027, 3, 1), deadline_quote="1 March 2027")
    await _add(session, name="near", deadline=date(2027, 2, 1), deadline_quote="1 February 2027")
    await _add(session, name="nearest", deadline=date(2027, 1, 30), deadline_quote="30 January 2027")
    assert await _select(session) == [("nearest", "new"), ("near", "new"), ("far", "new")]
    monkeypatch.setattr(config, "FUNDING_MAX_NEW", 5)
    assert (await _select(session))[-1] == ("undated", "new")


async def test_closed_dismissed_and_past_rows_are_never_listed(session):
    await _add(session, name="closed", closed_at=NOW)
    await _add(session, name="dismissed", dismissed_at=NOW)
    await _add(session, name="past", deadline=date(2027, 1, 20), deadline_quote="20 January 2027",
               last_read_at=NOW)  # open at UTC−12, but before the edition's date
    assert await _select(session) == []


async def test_a_closing_reminder_needs_the_window_an_announcement_and_todays_read(
        session, monkeypatch):
    monkeypatch.setattr(config, "FUNDING_REMINDER_DAYS", 3)
    sent = uuid.uuid4()
    in_window = dict(deadline=date(2027, 1, 24), deadline_quote="24 January 2027")
    await _add(session, name="due", announced_issue_id=sent, last_read_at=NOW, **in_window)
    await _add(session, name="not read today", announced_issue_id=sent,
               last_read_at=NOW - timedelta(days=1), **in_window)
    await _add(session, name="reminded", announced_issue_id=sent, reminded_issue_id=sent,
               last_read_at=NOW, **in_window)
    await _add(session, name="too far", announced_issue_id=sent, last_read_at=NOW,
               deadline=date(2027, 1, 25), deadline_quote="25 January 2027")
    await _add(session, name="announced undated", announced_issue_id=sent, last_read_at=NOW)
    assert await _select(session) == [("due", "closing")]


async def test_an_unannounced_row_in_its_window_is_listed_once_confirmed(session):
    row = await _add(session, name="late find", deadline=date(2027, 1, 23),
                     deadline_quote="23 January 2027", last_read_at=NOW - timedelta(days=1))
    assert await _select(session) == []
    row.last_read_at = NOW
    assert await _select(session) == [("late find", "new")]


async def test_a_held_edition_leaves_its_rows_to_be_selected_again(session):
    await _add(session, name="found")
    held = Issue(run_date=RUN_DATE, status=IssueStatus.IN_REVIEW)
    session.add(held)
    await session.flush()
    held.funding = funding.snapshot(await funding.select_for_edition(session, RUN_DATE, now=NOW))
    # Never sent, so never stamped: the next day lists it again.
    assert await _select(session, RUN_DATE + timedelta(days=1)) == [("found", "new")]


async def test_the_snapshot_carries_what_the_renderers_and_the_preview_need(session):
    row = await _add(session, name="found", deadline=date(2027, 2, 1),
                     deadline_quote="Closes 1 February 2027.", size="$20k",
                     fact_quotes={"size": ["Each award is $20,000."]})
    (entry,) = funding.snapshot(await funding.select_for_edition(session, RUN_DATE, now=NOW))
    assert entry == {
        "opportunity_id": str(row.id), "why": "new", "name": "found",
        "funder": "Example Foundation", "kind": "fellowship", "note": "for researchers",
        "url": row.url, "deadline": "2027-02-01", "rolling": False,
        "deadline_quote": "Closes 1 February 2027.", "size": "$20k", "length": "", "place": "",
        "fact_quotes": {"size": ["Each award is $20,000."]},
    }


# --- The SENT stamps ------------------------------------------------------------------------


async def _issue(session, entries, run_date=RUN_DATE):
    issue = Issue(run_date=run_date, status=IssueStatus.SENT, funding=entries)
    session.add(issue)
    await session.flush()
    return issue


def _entry(row, why="new", deadline=""):
    return {"opportunity_id": str(row.id), "why": why, "name": row.name, "url": row.url,
            "deadline": deadline}


async def test_mark_listed_stamps_each_line_as_its_kind_says(session, monkeypatch):
    monkeypatch.setattr(config, "FUNDING_REMINDER_DAYS", 3)
    plain = await _add(session, name="plain")
    near = await _add(session, name="near", deadline=date(2027, 1, 23))
    closing = await _add(session, name="closing", announced_issue_id=uuid.uuid4(),
                         deadline=date(2027, 1, 24))
    issue = await _issue(session, [_entry(plain), _entry(near, deadline="2027-01-23"),
                                   _entry(closing, "closing", "2027-01-24")])
    before = closing.announced_issue_id
    await funding.mark_listed(session, issue)
    for row in (plain, near, closing):
        await session.refresh(row)
    assert (plain.announced_issue_id, plain.reminded_issue_id) == (issue.id, None)
    # The announcement inside the window is the reminder too.
    assert (near.announced_issue_id, near.reminded_issue_id) == (issue.id, issue.id)
    assert (closing.announced_issue_id, closing.reminded_issue_id) == (before, issue.id)


async def test_mark_listed_writes_a_stamp_only_when_it_is_null(session):
    first, second = uuid.uuid4(), uuid.uuid4()
    row = await _add(session, announced_issue_id=first, reminded_issue_id=second)
    issue = await _issue(session, [_entry(row), _entry(row, "closing")])
    await funding.mark_listed(session, issue)
    await session.refresh(row)
    assert (row.announced_issue_id, row.reminded_issue_id) == (first, second)


async def test_mark_listed_skips_junk_entries(session):
    row = await _add(session)
    issue = await _issue(session, ["x", None, {"opportunity_id": "not-a-uuid"},
                                   {"why": "new"}, {"opportunity_id": str(uuid.uuid4())},
                                   _entry(row)])
    await funding.mark_listed(session, issue)
    await session.refresh(row)
    assert row.announced_issue_id == issue.id
    issue.funding = {"not": "a list"}
    await funding.mark_listed(session, issue)  # no raise


async def test_a_moved_deadline_rearms_the_closing_line(session, monkeypatch):
    monkeypatch.setattr(config, "FUNDING_REMINDER_DAYS", 3)
    first = await _issue(session, None, run_date=date(2027, 1, 10))
    row = await _add(session, name="moved", deadline=date(2027, 1, 22),
                     deadline_quote="Closes 22 January 2027.", announced_issue_id=first.id,
                     reminded_issue_id=first.id)
    await funding.record_read(session, _read(deadline=date(2027, 1, 24),
                                             deadline_quote="Closes 24 January 2027."),
                              url=row.url, page="Closes 24 January 2027.", now=NOW)
    assert await _select(session) == [("moved", "closing")]


async def test_only_a_sent_edition_stamps(session):
    """``digest.send_issue`` stamps in its SENT block: never on a dry run or
    an unmarked test send."""
    from ai_news import digest
    from ai_news.models import Item, ItemStatus, Subscriber, SubscriberStatus
    from tests.test_digest import _FakeMailgun

    row = await _add(session, name="listed")
    issue = Issue(run_date=RUN_DATE, status=IssueStatus.ASSEMBLED, subject="AI News — test",
                  intro="The intro.", funding=[_entry(row)])
    session.add(issue)
    await session.flush()
    session.add(Item(url="https://e.com/1", title="Scheming evals", blurb="Why.",
                     relevance_score=92, categories={}, issue_id=issue.id,
                     status=ItemStatus.INCLUDED))
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()
    await digest.send_issue(session, issue, client=_FakeMailgun(), dry_run=True)
    await digest.send_issue(session, issue, client=_FakeMailgun(), mark_sent=False)
    assert row.announced_issue_id is None
    await digest.send_issue(session, issue, client=_FakeMailgun())
    assert issue.status == IssueStatus.SENT
    await session.refresh(row)
    assert row.announced_issue_id == issue.id


async def test_a_failed_stamp_never_unsends(session, monkeypatch):
    from ai_news import digest
    from ai_news.models import Item, ItemStatus, Subscriber, SubscriberStatus
    from tests.test_digest import _FakeMailgun

    async def _boom(session, issue):
        raise RuntimeError("db hiccup")

    monkeypatch.setattr(funding, "mark_listed", _boom)
    row = await _add(session)
    issue = Issue(run_date=RUN_DATE, status=IssueStatus.ASSEMBLED, subject="AI News — test",
                  intro="The intro.", funding=[_entry(row)])
    session.add(issue)
    await session.flush()
    session.add(Item(url="https://e.com/1", title="Scheming evals", blurb="Why.",
                     relevance_score=92, categories={}, issue_id=issue.id,
                     status=ItemStatus.INCLUDED))
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()
    drain_anomalies()
    assert await digest.send_issue(session, issue, client=_FakeMailgun()) == 1
    assert issue.status == IssueStatus.SENT
    assert any(n["stage"] == "send" and "funding lines" in n["message"]
               for n in drain_anomalies())


# --- The public query ------------------------------------------------------------------------


async def test_public_rows_are_those_a_visible_edition_announced(session, monkeypatch):
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", None)
    sent = Issue(run_date=date(2027, 1, 10), status=IssueStatus.SENT)
    draft = Issue(run_date=date(2027, 1, 11), status=IssueStatus.IN_REVIEW)
    session.add_all([sent, draft])
    await session.flush()
    await _add(session, name="b-dated", deadline=date(2027, 2, 1), announced_issue_id=sent.id)
    await _add(session, name="a-dated", deadline=date(2027, 1, 25), announced_issue_id=sent.id)
    await _add(session, name="undated", announced_issue_id=sent.id)
    await _add(session, name="unsent", announced_issue_id=draft.id)
    await _add(session, name="never announced")
    await _add(session, name="dismissed", announced_issue_id=sent.id, dismissed_at=NOW)
    await _add(session, name="closed recently", announced_issue_id=sent.id,
               closed_at=NOW - timedelta(days=3))
    await _add(session, name="passed", announced_issue_id=sent.id, deadline=date(2027, 1, 5))
    await _add(session, name="closed long ago", announced_issue_id=sent.id,
               closed_at=NOW - timedelta(days=400))
    opened, closed = await funding.public_rows(session, now=NOW)
    assert [r.name for r in opened] == ["a-dated", "b-dated", "undated"]
    assert [r.name for r in closed] == ["closed recently", "passed"]
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2027, 1, 11))
    assert await funding.public_rows(session, now=NOW) == ([], [])


# --- Stale ------------------------------------------------------------------------------------


async def test_an_undated_row_nothing_confirmed_for_stale_days_closes(session, monkeypatch):
    monkeypatch.setattr(config, "FUNDING_STALE_DAYS", 45)
    old = await _add(session, name="old", last_read_at=NOW - timedelta(days=46))
    fresh = await _add(session, name="fresh", last_read_at=NOW - timedelta(days=44))
    dated = await _add(session, name="dated", deadline=date(2027, 3, 1),
                       last_read_at=NOW - timedelta(days=90))
    closed = await funding.close_stale(session, NOW)
    assert closed == [old] and old.closed_reason == "stale"
    assert fresh.closed_at is None and dated.closed_at is None


def test_the_routine_recheck_comes_round_for_every_open_row(monkeypatch):
    monkeypatch.setattr(config, "FUNDING_RECHECK_DAYS", 7)
    t = funding.today_anywhere(NOW)
    assert not funding.routine_due(_row(last_read_at=NOW - timedelta(days=6)), NOW, t)
    assert funding.routine_due(_row(last_read_at=NOW - timedelta(days=7)), NOW, t)
    # Dated rows too: a page can move its date earlier, or close early.
    assert funding.routine_due(_row(last_read_at=NOW - timedelta(days=30),
                                    deadline=date(2027, 3, 1)), NOW, t)
    # After a failed read the next one is a period further off...
    assert not funding.routine_due(_row(last_read_at=NOW - timedelta(days=8), read_failures=1),
                                   NOW, t)
    assert funding.routine_due(_row(last_read_at=NOW - timedelta(days=14), read_failures=1),
                               NOW, t)
    # ...counted from the last attempt, not the last confirmation: a failed
    # model call (an attempt, no failure) waits a whole period.
    assert not funding.routine_due(_row(last_read_at=NOW - timedelta(days=30),
                                        last_attempt_at=NOW - timedelta(days=1)), NOW, t)
    assert not funding.routine_due(_row(last_read_at=NOW - timedelta(days=30),
                                        closed_at=NOW), NOW, t)


def test_the_recheck_period_is_always_longer_than_the_reminder_window():
    """The final review round: at AI_FUNDING_RECHECK_DAYS=1 a reminded row was
    read before its date passed, the date moved later (re-arming the
    reminder) and back, and one date was reminded twice."""
    assert config._recheck_days("1", 3) == 4
    assert config._recheck_days("3", 3) == 4
    assert config._recheck_days("7", 3) == 7
    assert config._recheck_days("0", 0) == 1
    assert config.FUNDING_RECHECK_DAYS > config.FUNDING_REMINDER_DAYS


def test_the_window_read_is_due_every_run_until_reminded():
    t = funding.today_anywhere(NOW)
    row = _row(deadline=date(2027, 1, 23), deadline_quote="Closes 23 January 2027.",
               last_read_at=NOW - timedelta(days=1))
    assert funding.window_read_due(row, RUN_DATE, t)
    row.last_read_at = NOW  # confirmed on this run's date
    assert not funding.window_read_due(row, RUN_DATE, t)
    row.last_read_at = NOW - timedelta(days=1)
    row.reminded_issue_id = uuid.uuid4()
    assert not funding.window_read_due(row, RUN_DATE, t)
    far = _row(deadline=date(2027, 3, 1), deadline_quote="Closes 1 March 2027.")
    assert not funding.window_read_due(far, RUN_DATE, t)


def test_the_last_look_is_due_once_after_the_date_passes():
    # Closes 18 January: passed everywhere from 12:00 UTC on the 19th.
    assert funding.passed_at(date(2027, 1, 18)) == datetime(2027, 1, 19, 12, tzinfo=timezone.utc)
    row = _row(deadline=date(2027, 1, 18), deadline_quote="Closes 18 January 2027.",
               last_read_at=datetime(2027, 1, 16, tzinfo=timezone.utc))
    assert funding.last_look_due(row, NOW)
    assert not funding.last_look_due(row, datetime(2027, 1, 19, 11, 59, tzinfo=timezone.utc))
    row.last_attempt_at = datetime(2027, 1, 19, 12, 30, tzinfo=timezone.utc)
    assert not funding.last_look_due(row, NOW)  # looked at since: once only
    for closed in (dict(closed_at=NOW), dict(dismissed_at=NOW)):
        assert not funding.last_look_due(_row(deadline=date(2027, 1, 18), **closed), NOW)
    assert not funding.last_look_due(_row(), NOW)  # an undated row never closes by a date
