"""The size and the length of a funding opportunity, read from page text.

docs/funding.md, "Size, length and place", is the contract. The model only
copies the words of the page that state a figure; everything a reader is
shown is read from the page's own sentence here: the currency, the figures,
"up to", "a month". So a surface prints ``$20k–$200k`` or ``Up to 3 months``
in one format whatever the page's own wording, and never a figure that is not
on the page.

Two small grammars, :func:`amounts` and :func:`durations`, over ONE sentence,
with one rule: **a figure is read only when every word of its clause is one
this module knows.** Part of a figure's meaning looks just as sure as all of
it ("$1" of "$1 million+", "£20k" of "£20,000 p.a.", "$10k" of "$10,000 and
upwards"), and lists of words that refuse a figure were found short three times
(the reviews of 2026-12-17), so an unknown word is a refusal. To read more,
add a word to a list, with a test. Nothing here knows what the figure is FOR
(the award, the whole pot, a past grant): that is the model's reading, and the
reviewer sees the sentence. Pure functions: no page walking
(``ai_news/funding.py``, which passes sentences of at most 400 characters:
some of these patterns are slow on far longer text), no model, no network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

# --- A figure's clause ------------------------------------------------------------

# A range's joiner: a dash (any) or "to", with "6- to 12-month"'s spare hyphen.
_JOIN = r"(?:\s?[-‐‑‒–—−]\s?|[-‐‑]?\sto\s)"
# What may stand straight before and straight after a figure, besides the
# sentence's edge. After a mark other than a space, no digit either ("5,000,50").
_OPEN = r"(?:(?<=[\s(\[\"“'‘:~—])|(?<![\s\S]))"
_SHUT = r"(?=\s|[.,;:!?)\]\"”'’/—](?![0-9])|(?![\s\S]))"

NUMBER_WORDS = {w: n for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), 1)}
NUMBER_WORDS |= {"fifteen": 15, "sixteen": 16, "eighteen": 18, "twenty": 20}

# Of "first", only "First prize: $20,000": "in the first year" is a condition.
_FIRST_PRIZE = re.compile(r"\bfirst\s(?=(?:prize|place)\b)", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+(?:[.'’\-‐‑][^\W\d_]+)*")
# A clause holds words, spaces and these; a "%", "×" or "+" in it is no clause we know.
_PLAIN = re.compile(r"[^\W\d_]|[\s.,:;!?'’\"“”()\[\]/&–—‐‑~-]")
_FIGURE = re.compile(r"[^\s0-9]*[0-9]\S*")
# The start of another figure, or of the rest of this one: "$5,000 USD to
# $50,000", "$5,000, $10,000 and $20,000", "$5,000 (x2)", "1 year 6 months".
_NEXT_FIGURE = re.compile(
    r"(?!,?\s\(?[0-9]{1,2}\s(?:jan|feb|mar|apr|may|june?|july?|aug|sep|oct|nov|dec))"   # a date
    r"\s?(?:,|to|through|and|or|/|&|plus)?(?:\s(?:and|or|to))?\s?\S{0,4}[0-9]", re.IGNORECASE)
# "$20,000 plus." is a floor; "$3,000 plus travel" is not.
_OR_MORE = re.compile(r"\splus\s?(?:[.,;:)]|$)", re.IGNORECASE)
# Phrases of real pages in which such a word is about something else:
# "$200,000 over two years", "one month, extended by two more", and, of another
# sum than the one being read, "from $500,000 in total".
_INNOCENT = re.compile(
    r"\bover\s(?=(?:the\s)?(?:" + "|".join(NUMBER_WORDS)
    + r"|[0-9]+)[\s-](?:day|week|month|year)s?\b)"
    r"|(?<=\bby\s)(?:one|two|three)\smore\b|(?<=[0-9]\s)in\stotal\b", re.IGNORECASE)
# Any of these can make a figure a bound, an average, a pot, a multiple, one of
# several or a rule with exceptions ("$5,000 for one year, or more for teams"),
# so one ANYWHERE in the sentence refuses it, bar what _INNOCENT and _RARELY
# (below) take out of a sum's sentence first. How far such a word reaches was
# guessed at three ways and each guess printed a false figure (reviews 2 to 5).
_QUALIFIERS = frozenset(
    "min minimum minimums max maximum maximums least most more less fewer higher lower longer "
    "shorter larger largest smaller smallest bigger biggest greater cap caps capped ceiling floor "
    "limit limits limited exceed exceeds exceeding exceeded over above under below than beyond "
    "upwards onwards whichever average averages averaged averaging avg median mean total totals "
    "totaling totalling totalled totaled combined altogether pool pot split shared divided "
    "distributed further additional extra another rare rarely exceptional exceptionally "
    "occasionally sometimes seldom but though although however except unless excess twice thrice "
    "double triple times half".split())

_UP_TO = (("up", "to", "a", "maximum", "of"), ("up", "to"), ("maximum", "of"), ("max", "of"),
          ("as", "much", "as"), ("at", "most"))
# "Maximum award: $50,000", "The maximum grant size is $50,000": the sentence opens so.
_UP_TO_LABEL = re.compile(
    r"\s*(?:the\s)?max(?:imum)?\s(?:award|grant|stipend|prize|funding|amount|length|duration)"
    r"(?:\s(?:size|amount))?(?:\s?:|\sis|\sof)?\s?", re.IGNORECASE)
_ABOUT = frozenset({"about", "around", "approximately", "approx", "roughly", "circa"})
_TYPICAL = frozenset({"typical", "typically", "usually", "generally", "normally", "commonly"})
_HEDGE = {"up_to": "Up to ", "about": "About ", "typical": "Typically ", "": ""}


def _words(text: str) -> list[str]:
    return [w.lower().replace("’", "'") for w in _WORD.findall(text)]


def _since(before: str) -> str | None:
    """The text since the figure before this one (or the sentence's start, or
    a ";"), or None when that figure is a share ("50% of the $100,000")."""
    last = None
    for last in _FIGURE.finditer(before):
        pass
    if last is not None:
        if "%" in last.group():
            return None
        before = before[last.end():]
    return before.rsplit(";", 1)[-1]


def _clause_before(text: str) -> str:
    """The figure's own clause, of the text before it: from the last comma or
    colon, unless the few words before that mark are the figure's label
    ("Smallest award: $5,000")."""
    i = max(text.rfind(","), text.rfind(":"))
    return text if i < 0 or len(_words(text[:i])) <= 4 else text[i + 1:]


def _hedge(before: str, known: frozenset) -> str | None:
    """``up_to`` / ``about`` / ``typical`` / ``""`` for a figure with
    ``before`` in front of it, or None when its clause holds a word outside
    ``known``."""
    if _UP_TO_LABEL.fullmatch(before):
        return "up_to"
    since = _since(before)
    if since is None:
        return None
    clause = _clause_before(since).lstrip("•■●▪◦·*- ")
    if len(_PLAIN.findall(clause)) != len(clause):
        return None
    words, hedge = _words(_FIRST_PRIZE.sub("", clause)), ""
    if not known.union(_TYPICAL, _ABOUT, *_UP_TO).issuperset(words):
        return None
    for phrase in _UP_TO:
        if tuple(words[-len(phrase):]) == phrase:
            words, hedge = words[:-len(phrase)], "up_to"
            break
    else:
        if clause.endswith("~") or (words and words[-1] in _ABOUT):
            words, hedge = (words if clause.endswith("~") else words[:-1]), "about"
        elif _TYPICAL.intersection(words):
            hedge = "typical"
    if not known.union(_TYPICAL).issuperset(words):
        return None
    if hedge in ("up_to", "about") and _TYPICAL.intersection(words):
        return None   # "typically up to $20,000" is neither
    if _QUALIFIERS.intersection(_words(before)[:-len(phrase) if hedge == "up_to" else None]):
        return None
    return hedge


def _ends_well(after: str, known: frozenset, stop: frozenset) -> bool:
    """Is all that follows a figure in its clause known? The clause runs to a
    comma, a full stop, a dash, the next figure, or a word of ``stop``, after
    which comes something else: a purpose, a span, a place, what a range
    depends on ("for travel", "for 2 years", "in London"). The
    rest of the sentence is only looked over for ``_QUALIFIERS`` and a late
    "typically"."""
    if _NEXT_FIGURE.match(after) or _OR_MORE.match(after):
        return False
    if _QUALIFIERS.union(_TYPICAL).intersection(_words(after)):
        return False
    clause = _FIGURE.split(after, maxsplit=1)[0]
    clause = re.split(r"[,;.!?](?=[\s)\"”’]|$)|\s?[–—]\s?|\s-\s", clause, maxsplit=1)[0]
    if len(_PLAIN.findall(clause)) != len(clause):
        return False
    words = _words(clause)
    for i, w in enumerate(words):
        if w in stop:
            # "$5,000 for each of 3 years"
            return w != "for" or words[i + 1:i + 2] not in (["each"], ["every"])
        if w == "that" and words[i + 1:i + 2] in (["allows"], ["lets"], ["covers"]):
            return True
        if w not in known:
            return False
    return True


# --- Money ---------------------------------------------------------------------

# How a currency is printed: the page's own sign, or its code's. A bare "$" is
# printed bare (the page does not say whose), and "$6,000 USD" as "US$6,000".
_CODES = {"USD": "US$", "EUR": "€", "GBP": "£", "CAD": "CA$", "AUD": "A$", "NZD": "NZ$",
          "SGD": "S$", "HKD": "HK$", "CHF": "CHF ", "JPY": "¥", "SEK": "SEK ", "NOK": "NOK ",
          "DKK": "DKK "}
_SIGNS = {"US$": "US$", "CA$": "CA$", "C$": "CA$", "AU$": "A$", "A$": "A$", "NZ$": "NZ$",
          "S$": "S$", "HK$": "HK$", "$": "$", "€": "€", "£": "£", "¥": "¥", "₹": "₹", "₩": "₩"}
_DOLLARS = frozenset(v for v in _CODES.values() if v.endswith("$"))
_CODE = "(?:" + "|".join(_CODES) + ")"
_PRE = r"(?:(?:US|CA|C|AU|A|NZ|S|HK)?\$|[€£¥₹₩]|" + _CODE + r"\s?)"
_NUM = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?"
_MULT = r"(?:\s?(?:[kK]|[mM]|[mM]illion|MILLION|[tT]housand|THOUSAND)(?!\w))"
_AMOUNT = re.compile(
    _OPEN + r"(?P<pre>" + _PRE + r")?(?P<n1>" + _NUM + r")(?P<k1>" + _MULT + r")?"
    r"(?:(?P<join>" + _JOIN + r"|\sand\s)(?P<pre2>" + _PRE + r")?(?P<n2>" + _NUM + r")"
    r"(?P<k2>" + _MULT + r")?)?"
    r"(?P<post>\s?(?:€|" + _CODE + r"))?" + _SHUT
)
# The words a sum's clause may hold before it...
_PAID_AS = (
    "award awards grant grants stipend stipends prize prizes scholarship scholarships bursary "
    "bursaries salary salaries allowance allowances funding fellowship fellowships payment "
    "payments honorarium compensation ")
_BEFORE_SUM = frozenset((_PAID_AS + (
    "a an the of to is are be with in and for from between range ranges ranging expect size "
    "sizes amount amounts budget value worth awarded each every all per our your their this these "
    "we we'll you you'll they will can may receive receives get gets offer offers offering "
    "provide provides pay pays paid give gives giving win wins request apply fund funds selected "
    "successful fellow fellows participant participants person people project projects team teams "
    "winner winners recipient recipients applicant applicants grantee grantees student students "
    "researcher researchers individual individuals it it's top grand main living travel housing "
    "research generous competitive taxable tax-free compute monthly weekly annual yearly hourly "
    "full-time part-time month week year")).split())
# ...and after it, and after its period.
_AFTER_SUM = frozenset((_PAID_AS + (
    "a an and in is are available paid offered provided each per person fellow participant "
    "project team applicant recipient winner student range cash plus travel travel-and-housing "
    "housing accommodation relocation compute living expenses benefits support full-time "
    "part-time rfp")).split())
# No "if" or "when", here or before a sum: they open a condition on the sum itself.
_SUM_STOPS = frozenset("for to through toward towards".split())
# These explain a range or a ceiling ("$3–4k depending on experience"), and take
# a flat sum back.
_RANGE_STOPS = _SUM_STOPS | {"based", "depending"}
# "...in the $10k-$150k range and rarely exceed $300k" says no more than "typically".
_RARELY = re.compile(r"(\srange),?\sand\srarely\sexceed(?:s|ing)?\b.*", re.IGNORECASE | re.DOTALL)
# The least a single award can plausibly be, by period: under it, what we hold
# is a piece of a figure written some way this grammar doesn't know.
_LEAST = {"": 200, "year": 200, "month": 50, "week": 20, "day": 5, "hour": 5}
# And a range whose ends are further apart than this has lost a multiplier.
_WIDEST = 1000

_UNITS = {"hour": "hour", "hr": "hour", "day": "day", "week": "week", "wk": "week",
          "month": "month", "mo": "month", "year": "year", "yr": "year", "annum": "year",
          "hourly": "hour", "daily": "day", "weekly": "week", "monthly": "month",
          "yearly": "year", "annual": "year", "annually": "year",
          "p.a": "year", "pa": "year", "pcm": "month"}
# The words of pay that may stand between a sum and its period.
_PAY = (r"(?:gross|net|taxable|living|travel|housing|travel-and-housing|stipends?|salary|salaries"
        r"|wages?|allowances?|payments?|pay|compensation|per\s(?:person|fellow|participant))")
# The period itself, and not the start of "a week-long workshop" or "a year ago".
_WHOLE_PERIOD = r"(?![\w\-‐‑]|\s(?:ago|earlier|later|before|after)\b)"
_EVERY = (r"(?:(?<!\w)(?:per|a|an|each|every)\s(?:(?:calendar|academic)\s)?|/\s?)"
          r"(hour|hr|day|week|wk|month|mo|year|yr|annum)" + _WHOLE_PERIOD)
_ADVERB = (r"(?<!\w)(hourly|daily|weekly|monthly|yearly|annual|annually|p\.a|pa|pcm)"
           + _WHOLE_PERIOD)
# Any mention of a period, tied to the sum or not, and of ones this module
# can't print (a term, a fortnight): those can be tied to nothing.
_PERIOD = re.compile(
    r"(?:(?<!\w)(?:per|a|an|each|every)\s|/\s?)"
    r"(?:(?:calendar|academic|other|two|three|four|six|[0-9]+)\s)?"
    r"(?:hour|hr|day|week|wk|month|mo|m|year|yr|annum|fortnight|quarter|semester|trimester|term)s?\b"
    r"|\b(?:hourly|daily|weekly|monthly|yearly|annual|annually|p\.a|pa|pcm|fortnightly|quarterly"
    r"|bi-?weekly|bi-?monthly|bi-?annual|semi-?annual)\b", re.IGNORECASE)
# "£1,000 a week", "$3–4k/mo", "$6,000 travel-and-housing allowance per month",
# "€3,000 monthly stipend", "€3,000 monthly."
_PERIOD_AFTER = re.compile(
    r"\s?(?:" + _PAY + r"\s){0,3}(?:" + _EVERY + "|" + _ADVERB
    + r"(?=\s" + _PAY + r"\b|\s(?:for|plus)\b|[.,;:)]|$))", re.IGNORECASE)
# "a monthly stipend of €3,000", "Monthly stipend: up to €3,000"
_PERIOD_BEFORE = re.compile(
    _ADVERB + r"(?:\s" + _PAY + r"){1,3}(?:\s(?:of|is)|:|\sis:)?\s"
    r"(?:up\sto\s|about\s|around\s)?$", re.IGNORECASE)


@dataclass(frozen=True)
class Amount:
    """One sum of money as a sentence states it."""

    currency: str          # as printed: "$", "US$", "€"
    low: Decimal | None    # None unless it is a range
    high: Decimal
    per: str = ""          # "" (in all), "hour", "day", "week", "month", "year"
    hedge: str = ""        # "", "up_to", "about", "typical"

    @property
    def figures(self) -> tuple:
        return (self.currency, self.low, self.high)

    def text(self) -> str:
        """``$20k–$200k``, ``Up to $100k/year``, ``€3,000/month``."""
        values = [v for v in (self.low, self.high) if v is not None]
        shown = "–".join(self.currency + v for v in _money(values))
        if self.per:
            shown += f"/{self.per}"
        return _HEDGE[self.hedge] + shown


def _money(values: list[Decimal]) -> list[str]:
    """The figures of one amount: as M from 1,000,000 and as k below it, when
    the sum is 10,000 or more (a range, 2,000 or more at its top) and every
    figure is exact to one decimal place so ("$19.2k", "$3k–$4k",
    "$250k–$1.5M"), else all written out ("$3,000", "$500–$5,000")."""
    units = [(1_000_000, "M") if v >= 1_000_000 else (1_000, "k") for v in values]
    if (max(values) >= (10_000 if len(values) == 1 else 2_000)
            and all(v >= unit and v * 10 % unit == 0 for v, (unit, _) in zip(values, units))):
        return [f"{(v / unit).normalize():f}{mark}" for v, (unit, mark) in zip(values, units)]
    return [f"{v:,.2f}" if v % 1 else f"{int(v):,}" for v in values]


def _value(number: str, mult: str | None) -> Decimal:
    value = Decimal(number.replace(",", ""))
    mark = (mult or "").strip().lower()[:1]
    return value * {"": 1, "k": 1000, "t": 1000, "m": 1_000_000}[mark]


def _currency(pre: str | None, post: str | None) -> str | None:
    """The sign to print, or None when there is none or the two disagree."""
    before = _SIGNS.get((pre or "").strip()) or _CODES.get((pre or "").strip())
    after = (post or "").strip()
    after = "€" if after == "€" else _CODES.get(after)
    if before and after and before != after:
        return after if before == "$" and after in _DOLLARS else None
    return before or after


def amounts(sentence: str, *, bare: bool = False) -> list[Amount]:
    """Every sum of money in ``sentence`` our code can read with all of its
    meaning, in order.

    A sentence that speaks of a period ("a month", "quarterly") gives only the
    sums that period is written beside: printing "€3,000" for what is paid
    monthly is wrong, so a sum it can't tie to the period is left out.
    ``bare`` gives the figures alone, whatever stands beside them: which ones
    some words hold, never what one means."""
    found: list[Amount] = []
    periodic = _PERIOD.search(sentence) is not None
    for m in _AMOUNT.finditer(sentence):
        before, after = sentence[:m.start()], sentence[m.end():]
        n2, k1, k2 = m.group("n2"), m.group("k1"), m.group("k2")
        between = before.lower().endswith("between ")
        if (m.group("join") == " and ") != between or (between and n2 is None):
            continue   # "$10,000 and $20,000" are two sums: neither is the one
        pre, pre2 = m.group("pre"), m.group("pre2")
        if pre2 and (pre or "").strip() != pre2.strip():
            continue
        currency = _currency(pre, m.group("post"))
        if currency is None:
            continue
        low, high = None, _value(m.group("n1"), k1)
        if n2 is not None:
            # "$3–4k" is $3k–$4k: the first figure takes the second's multiplier.
            if k2 and not k1 and _value(m.group("n1"), None) < _value(n2, None):
                k1 = k2
            low, high = _value(m.group("n1"), k1), _value(n2, k2)
            if low >= high or high > low * _WIDEST:
                continue
        if bare:
            found.append(Amount(currency, low, high))
            continue
        per = ""
        if periodic:
            p = _PERIOD_AFTER.match(after)
            if p:
                after = after[p.end():]
            else:
                p = _PERIOD_BEFORE.search(before)
            if p is None:
                continue
            per = _UNITS[next(g for g in p.groups() if g).lower()]
        if (low or high) < _LEAST[per]:
            continue
        if n2 is None and re.search(r"\bfrom\s$", before, re.IGNORECASE):
            continue   # "Grants from $5,000" is a floor
        hedge = _hedge(before, _BEFORE_SUM)
        if hedge == "typical":
            after = _RARELY.sub(r"\1", after)
        stops = _RANGE_STOPS if low or hedge == "up_to" else _SUM_STOPS
        if hedge is None or not _ends_well(_INNOCENT.sub("for ", after), _AFTER_SUM, stops):
            continue
        found.append(Amount(currency, low, high, per, hedge))
    return found


# --- Time ----------------------------------------------------------------------

_COUNT = r"(?:[0-9]{1,3}|" + "|".join(NUMBER_WORDS) + ")"
_DURATION = re.compile(
    _OPEN + r"(?P<n1>" + _COUNT + r")(?:(?P<join>" + _JOIN + r"|\sand\s)(?P<n2>" + _COUNT + r"))?"
    r"[\s\-‐‑](?P<unit>day|week|month|year)s?(?:[-‐‑]long)?" + _SHUT, re.IGNORECASE)
# The words a length's clause may hold before it, and after it.
_RUNS = (
    "fellowship fellowships programme programmes program programs residency residencies course "
    "courses school bootcamp incubator accelerator cohort project projects grant grants funding "
    "support research full-time part-time in-person remote residential paid intensive position "
    "positions ")
_BEFORE_LENGTH = frozenset((_RUNS + (
    "a an the it it's for of is are be will can may last lasts lasting run runs running span "
    "spans spend spends spending takes pay length duration our your this each we we'll you you'll "
    "fellow fellows participant participants successful receive award awards from between per "
    "year month")).split())
_AFTER_LENGTH = frozenset((_RUNS + (
    "long runs lasts takes and of orientation execution remotely mentorship work award "
    "awards")).split())
_LENGTH_STOPS = frozenset("in for on at to toward with starting beginning from".split())
# One length of several: "3 months in London and 9 months remote".
_ADDED = re.compile(
    r"(?:\b(?:and|then|or|plus|by)|,)\s(?:(?:a|an|another|for|up\sto|further|final)\s)*" + _COUNT
    + r"(?:" + _JOIN + _COUNT + r")?[\s\-‐‑](?:day|week|month|year)s?\b", re.IGNORECASE)


@dataclass(frozen=True)
class Duration:
    """One length of time as a sentence states it."""

    unit: str              # "day", "week", "month", "year"
    low: int | None
    high: int
    hedge: str = ""

    @property
    def figures(self) -> tuple:
        return (self.unit, self.low, self.high)

    def text(self) -> str:
        """``12 weeks``, ``6–12 months``, ``Up to 3 months``."""
        shown = str(self.high) if self.low is None else f"{self.low}–{self.high}"
        return f"{_HEDGE[self.hedge]}{shown} {self.unit}{'' if shown == '1' else 's'}"


def durations(sentence: str, *, bare: bool = False) -> list[Duration]:
    """Every length of time in ``sentence`` our code can read with all of its
    meaning, in order; ``bare`` as for :func:`amounts`."""
    found: list[Duration] = []
    if not bare and _ADDED.search(re.sub(r"\b[Bb]etween\s\w+\sand\s", "", sentence)):
        return []
    for m in _DURATION.finditer(sentence):
        before, after = sentence[:m.start()], sentence[m.end():]

        def count(text: str) -> int:
            return int(text) if text.isdigit() else NUMBER_WORDS[text.lower()]

        low, high = None, count(m.group("n1"))
        between = before.lower().endswith("between ")
        if (m.group("join") == " and ") != between or (between and not m.group("n2")):
            continue
        if m.group("n2"):
            low, high = high, count(m.group("n2"))
        if high <= 0 or (low is not None and low >= high):
            continue
        unit = m.group("unit").lower()
        if bare:
            found.append(Duration(unit, low, high))
            continue
        if low is None and re.search(r"\bfrom\s$", before, re.IGNORECASE):
            continue
        # "Grants last 6 months" is a length; "the last 6 months" is a past.
        if re.search(r"\b(?:the|our|your|this)\slast\s$", before, re.IGNORECASE):
            continue
        # A figure straight before is this one's first half: "1 year 6 months".
        if re.search(r"[0-9]\s?(?:(?:day|week|month|year)s?\s)?$", before):
            continue
        hedge = _hedge(before, _BEFORE_LENGTH)
        if hedge is None or not _ends_well(after, _AFTER_LENGTH, _LENGTH_STOPS):
            continue
        found.append(Duration(unit, low, high, hedge))
    return found


# --- A printed fact, read back --------------------------------------------------------
# /grants sorts by amount (``funding_filter``) and the row holds only the text we
# print, so these two read exactly what ``text()`` writes, and nothing else.

_PRINTED_HEDGE = "(?P<hedge>" + "|".join(h for h in _HEDGE.values() if h) + ")?"
_PRINTED_VALUE = r"([0-9][0-9,]*(?:\.[0-9]+)?)([kM])?"
_PRINTED_AMOUNT = re.compile(
    _PRINTED_HEDGE + "(?P<currency>" + "|".join(sorted(
        map(re.escape, {*_CODES.values(), *_SIGNS.values()}), key=len, reverse=True)) + ")"
    + _PRINTED_VALUE + "(?:–(?P=currency)" + _PRINTED_VALUE + ")?"
    r"(?:/(?P<per>hour|day|week|month|year))?")
_PRINTED_DURATION = re.compile(
    _PRINTED_HEDGE + r"([0-9]{1,3})(?:–([0-9]{1,3}))? (day|week|month|year)s?")
_HEDGE_NAMES = {text: name for name, text in _HEDGE.items()}


def _rises(figure) -> bool:
    return figure.low is None or figure.low < figure.high


def printed_amount(text: str | None) -> Amount | None:
    """The :class:`Amount` whose ``text()`` is ``text``; None for anything else,
    a range that doesn't rise included."""
    m = _PRINTED_AMOUNT.fullmatch(text or "")
    if m is None:
        return None
    n1, k1, n2, k2 = m.group(3, 4, 5, 6)
    values = [_value(n, k) for n, k in ((n1, k1), (n2, k2)) if n]
    amount = Amount(m["currency"], values[0] if n2 else None, values[-1], m["per"] or "",
                    _HEDGE_NAMES[m["hedge"] or ""])
    return amount if amount.text() == text and _rises(amount) else None


def printed_duration(text: str | None) -> Duration | None:
    """As :func:`printed_amount`, for a :class:`Duration`."""
    m = _PRINTED_DURATION.fullmatch(text or "")
    if m is None:
        return None
    n1, n2, unit = m.group(2, 3, 4)
    length = Duration(unit, int(n1) if n2 else None, int(n2 or n1), _HEDGE_NAMES[m["hedge"] or ""])
    return length if length.text() == text and _rises(length) else None


# --- The fact a quote points at ---------------------------------------------------


def points_at(read, quote: str) -> tuple | None:
    """The one figure some words hold, by ``read`` (:func:`amounts` or
    :func:`durations`), or None when they hold none or several."""
    figures = {f.figures for f in read(_RARELY.sub(r"\1", quote), bare=True)}
    return figures.pop() if len(figures) == 1 else None


def stated(read, figure: tuple, sentence: str) -> str | None:
    """``figure`` as ``sentence`` states it: what is printed is the
    sentence's reading, so words cut short ("$1,000" of "up to $1,000 a week")
    can't change it. None when the sentence states it in a way ``read`` can't
    read whole, or in two ways."""
    held = [f for f in read(sentence, bare=True) if f.figures == figure]
    texts = [f.text() for f in read(sentence) if f.figures == figure]
    return texts[0] if len(texts) == len(held) and len(set(texts)) == 1 else None


def speaks_against(read, figure: tuple, sentence: str, text: str) -> bool:
    """Does a sentence we can't read whole give ``figure`` another meaning
    than ``text``, what a sentence we can read makes of it: a bound within four
    words, a period ``text`` lacks, a different hedge? "Grants are $50,000 or
    more" stands against a plain "$50k"; "Food for the eight weeks" says
    nothing against "8 weeks". This is a second look, over a list of words, and
    proves nothing: what is printed is what the stored sentence says whole."""
    if read is amounts and "/" not in text and _PERIOD.search(sentence):
        return True
    spans = _AMOUNT if read is amounts else _DURATION
    for m in spans.finditer(sentence):
        if figure not in {f.figures for f in read(m.group(), bare=True)}:
            continue
        before = _words(re.sub(r"\bover\sthe\s", " ", sentence[:m.start()], flags=re.IGNORECASE))
        if _QUALIFIERS.intersection(before[-4:] + _words(sentence[m.end():])[:4]):
            return True
        hedge = ("up_to" if any(tuple(before[-len(p):]) == p for p in _UP_TO)
                 else "about" if _ABOUT.intersection(before[-1:]) else "")
        if hedge and not text.startswith(_HEDGE[hedge]):
            return True
    return False
