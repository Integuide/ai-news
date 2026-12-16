"""The archive's reader search: query parsing (phrases, synonyms, stemming),
the corpus (every reader-facing passage), matching/ranking/snippets, and the
two routes over the real archive rows."""

import html as html_lib
import json
import re
from datetime import date, datetime, timezone
from urllib.parse import unquote

import pytest
from fastapi import Request, Response

from ai_news import archive_search as s
from ai_news import config
from ai_news.models import Issue, IssueStatus, Item, ItemStatus
from server import archive_routes, templates


# --- helpers ----------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_search_cache():
    """The corpus cache key is (count, newest sent, newest update) — not
    DB-scoped, so two test databases of the same shape would share a corpus."""
    archive_routes.reset_search_cache()
    archive_routes._search_limiter._hits.clear()
    yield
    archive_routes.reset_search_cache()


def _req(ip="203.0.113.9") -> Request:
    return Request({"type": "http", "method": "GET", "path": "/archive/search",
                    "headers": [], "client": (ip, 40000), "query_string": b""})


def _terms(q, **kw):
    return s.parse_query(q, **kw)


def _doc(subject="Digest: a day", run_date=date(2026, 9, 1), stories=(), **extra):
    """A corpus doc from plain dicts, bypassing the ORM."""

    class _Issue:
        pass

    iss = _Issue()
    iss.id = extra.pop("id", f"id-{run_date.isoformat()}")
    iss.run_date = run_date
    iss.subject = subject
    iss.vibes = extra.pop("vibes", None)
    iss.intro = extra.pop("intro", None)
    iss.lighter_side = extra.pop("lighter_side", None)
    iss.quick_takes = extra.pop("quick_takes", None)
    iss.icymi = extra.pop("icymi", None)
    iss.checkins = extra.pop("checkins", None)
    items = [
        Item(url=f"https://e/{i}", title=t, blurb=b, source=None, status=ItemStatus.INCLUDED)
        for i, (t, b) in enumerate(stories)
    ]
    return s.build_edition_doc(iss, items)


async def _sent_issue(session, *, run_date, subject, stories, **cols):
    issue = Issue(
        run_date=run_date, status=IssueStatus.SENT, subject=subject,
        sent_at=datetime(run_date.year, run_date.month, run_date.day, 13, tzinfo=timezone.utc),
        item_count=len(stories), **cols,
    )
    session.add(issue)
    await session.flush()
    for pos, (title, blurb) in enumerate(stories):
        session.add(Item(
            url=f"https://e/{issue.id}/{pos}", title=title, blurb=blurb,
            relevance_score=90, categories={}, status=ItemStatus.INCLUDED,
            issue_id=issue.id, position=pos,
        ))
    await session.flush()
    return issue


def _body(resp) -> str:
    return resp.body.decode("utf-8")


# --- parse_query --------------------------------------------------------------


def test_bare_words_are_separate_terms_and_stopwords_drop():
    terms = _terms("the safety of agents")
    assert [t.raw for t in terms] == ["safety", "agents"]
    assert not any(t.phrase for t in terms)


def test_all_stopwords_keeps_the_words():
    assert [t.raw for t in _terms("the and of")] == ["the", "and", "of"]


def test_quoted_span_is_one_exact_phrase_without_synonyms():
    (phrase, china) = _terms('"open source" china')
    assert phrase.phrase and phrase.variants == ("open source",)
    assert not china.phrase and "chinese" in china.variants
    # curly quotes work too
    assert _terms("“prompt injection”")[0].phrase


def test_adjacent_words_forming_a_synonym_key_merge():
    terms = _terms("export controls EU")
    assert [t.raw for t in terms] == ["export controls", "EU"]
    assert "chip controls" in terms[0].variants


def test_longer_synonym_keys_merge_whole_including_their_stopwords():
    """A three-word key is one term, not its first word AND a two-word tail:
    'large language model' parsed as 'large' AND 'language model' excluded
    every edition that only said 'LLM'. 'of' is a stopword, but inside
    'chain of thought' it is part of the key."""
    terms = _terms("large language model safety")
    assert [t.raw for t in terms] == ["large language model", "safety"]
    assert "llm" in terms[0].variants
    (t,) = _terms("artificial general intelligence")
    assert t.raw == "artificial general intelligence" and "agi" in t.variants
    (t,) = _terms("chain of thought")
    assert t.raw == "chain of thought" and "reasoning" in t.variants
    # the lone stopword still drops around a merged key
    terms = _terms("the ai safety institute in london")
    assert [t.raw for t in terms] == ["ai safety institute", "london"]
    assert "aisi" in terms[0].variants
    # and the search finds the edition that only used the acronym
    doc = _doc(subject="Digest: a new LLM ships", stories=[("A model", "No other words.")])
    assert s.search([doc], "large language model").total == 1
    assert s.search([doc], "chain of thought").total == 0


def test_synonyms_off_keeps_the_typed_word_only():
    (t,) = _terms("llm", synonyms=False)
    assert t.variants == ("llm",)


def test_term_cap_and_dedupe():
    q = " ".join(f"w{i}" for i in range(20)) + " w0 w0"
    assert len(_terms(q)) == s.QUERY_MAX_TERMS


def test_empty_query_gives_no_terms():
    assert _terms("") == [] and _terms('""') == [] and _terms(None) == []


# --- matching ----------------------------------------------------------------


def test_prefix_stemming_on_words_of_four_or_more_chars():
    (t,) = _terms("regulation", synonyms=False)
    assert t.matches("a regulatory push") and t.matches("new regulations")
    assert t.matches("the regulator")
    assert not t.matches("regular")
    (t,) = _terms("policies", synonyms=False)
    assert t.matches("one policy") and t.matches("policies")
    (t,) = _terms("agent", synonyms=False)
    assert t.matches("agentic agents")


def test_stem_never_shortens_below_the_floor():
    assert s.stem("uses") == "uses" and s.stem("use") is None and s.stem("chips") == "chip"
    assert s.stem("regulations") == "regulat" and s.stem("safety") == "safety"


def test_homograph_stems_match_whole_words_only():
    """'bill' (in the regulation group) must not reach 'billion' — the
    commonest word in a funding story — nor 'minor' 'minority', 'meta' 'metadata'."""
    assert s.stem("bill") is None and s.stem("bills") is None and s.stem("meta") is None
    (t,) = _terms("policy")
    assert "bill" in t.variants
    assert t.matches("a bill in the House") and not t.matches("a $3 billion round")
    (t,) = _terms("children")
    assert t.matches("minors online") and not t.matches("a minority of users")
    (t,) = _terms("election")
    assert t.matches("the vote passed") and t.matches("voters and voting")


def test_short_words_match_whole_words_only():
    (t,) = _terms("us", synonyms=False)
    assert t.matches("tells us so") and not t.matches("trust issues") and not t.matches("use it")
    (t,) = _terms("act", synonyms=False)
    assert t.matches("the EU AI Act") and not t.matches("bad actors")


def test_synonym_expansion_finds_the_other_wording():
    (t,) = _terms("llm")
    assert t.matches("a large language model release")
    assert t.matches("Large-Language-Model")  # hyphens between the words
    (t,) = _terms('"llm"')
    assert not t.matches("a large language model release")


def test_phrase_needs_the_words_in_order():
    (t,) = _terms('"safety framework"')
    assert t.matches("the Frontier Safety Framework")
    assert not t.matches("framework for safety")


def test_word_with_inner_punctuation_needs_its_tokens_adjacent():
    hit = _doc(subject="Digest: x", stories=[("OpenAI's new model", "A release.")])
    miss = _doc(subject="Digest: y", stories=[("The s word", "openai was not here, s was.")])
    r = s.search([hit, miss], "openai's", synonyms=False)
    assert [h.doc.subject for h in r.editions] == ["Digest: x"]
    r = s.search([_doc(subject="Digest: z", stories=[("The U.S. plan", "…")])], "u.s.", synonyms=False)
    assert r.total == 1


def test_like_and_regex_specials_are_literal():
    (t,) = _terms("c++", synonyms=False)
    assert t.raw == "c" or t.matches("c")  # punctuation stripped, never a regex error
    (t,) = _terms('"100% sure"')
    assert t.matches("I am 100% sure")


# --- corpus ------------------------------------------------------------------


def test_corpus_covers_every_reader_facing_section():
    doc = _doc(
        subject="Digest: subject words",
        intro="A legacy lede sentence.",
        stories=[("Story headline", "Story blurb text.")],
        vibes="Vibes column prose.",
        lighter_side={"title": "A lighter note title", "url": "https://fun.example/1",
                      "blurb": "lighter blurb"},
        quick_takes=[{"quote": "A quoted take", "url": "https://x.com/a/status/1",
                      "blurb": "card note", "author": "Jane", "affiliation": "UK AISI",
                      "source_name": "X"}],
        icymi=[{"title": "Older paper", "url": "https://arxiv.org/abs/1", "blurb": "why now"}],
        checkins=[{"label": "30 Days On", "target_issue_id": "t",
                   "items": [{"title": "Then story", "url": "https://e/then",
                              "update": "What happened since then."}]}],
    )
    kinds = [p.kind for p in doc.passages]
    assert kinds == ["subject", "intro", "story", "take", "icymi", "checkin", "vibes", "lighter"]
    texts = doc.text
    for needle in ("subject words", "legacy lede", "Story headline", "Story blurb", "quoted take",
                   "card note", "Older paper", "why now", "Then story", "happened since",
                   "Vibes column", "lighter note title", "lighter blurb"):
        assert needle in texts, needle
    assert doc.passages[2].url == "https://e/0"
    assert doc.passages[3].url == "https://x.com/a/status/1"
    # the card's attribution is the one the card renders: author + affiliation + site
    assert doc.passages[3].meta == "Jane, UK AISI via X"
    assert s.search([doc], "aisi").total == 1


def test_corpus_excludes_internal_fields_and_junk_json():
    doc = _doc(
        stories=[("T", "B")],
        quick_takes=["junk", {"no": "url"}],   # no crash, no passage
        checkins=[{"label": "L", "text": "  "}],
        vibes="  ",
    )
    assert [p.kind for p in doc.passages] == ["subject", "story"]


def test_passage_snippets_the_part_that_hit():
    p = s.Passage("story", "Story", "Head line", "the body", "Author via Site")
    assert p.text == "Head line | the body | Author via Site"
    assert p.snippet_source(_terms("body")) == "the body"
    # A heading-only hit snippets the body: the row already prints the heading.
    assert p.snippet_source(_terms("head")) == "the body"
    assert p.snippet_source(_terms("author")) == "Author via Site"
    assert p.snippet_source(_terms("nothing")) == "the body"
    # No body: the heading is all there is.
    bare = s.Passage("release", "Notable AI releases", "Mistral Large 4")
    assert bare.snippet_source(_terms("mistral")) == "Mistral Large 4"
    # A term in both heading and attribution: the heading row covers it.
    both = s.Passage("take", "Quick Take", "Mistral ships", "", "Mistral via X")
    assert both.snippet_source(_terms("mistral")) == "Mistral ships"


# --- search ------------------------------------------------------------------


def _corpus():
    return [
        _doc(subject="Digest: export controls tighten", run_date=date(2026, 9, 3),
             stories=[("Chips to China", "New export controls on GPUs.")]),
        _doc(subject="Digest: agents at work", run_date=date(2026, 9, 2),
             stories=[("Agentic coding", "An autonomous agent shipped code."),
                      ("Regulatory note", "A bill on chip controls in Congress.")]),
        _doc(subject="Digest: a lull", run_date=date(2026, 9, 1),
             stories=[("Nothing much", "A slow news day.")],
             vibes="Even the agents were quiet."),
    ]


def test_every_term_must_hit_somewhere():
    r = s.search(_corpus(), "agent controls")
    assert [h.doc.run_date for h in r.editions] == [date(2026, 9, 2)]
    assert r.total == 1


def _later_mention():
    """A NEWER edition that only mentions export controls in its Vibes — so
    best-match and newest-first disagree about what comes first."""
    return _doc(subject="Digest: later", run_date=date(2026, 9, 4),
                stories=[("Other news", "Nothing on chips.")], vibes="Export controls again.")


def test_newest_first_is_the_default_order():
    r = s.search(_corpus() + [_later_mention()], "export controls")
    assert r.sort == "newest"
    assert [h.doc.run_date for h in r.editions] == [
        date(2026, 9, 4), date(2026, 9, 3), date(2026, 9, 2)]


def test_oldest_first_reverses_the_dates():
    r = s.search(_corpus() + [_later_mention()], "export controls", sort="oldest")
    assert [h.doc.run_date for h in r.editions] == [
        date(2026, 9, 2), date(2026, 9, 3), date(2026, 9, 4)]


def test_unknown_sort_falls_back_to_newest():
    r = s.search(_corpus() + [_later_mention()], "export controls", sort="bogus")
    assert r.sort == "newest" and r.editions[0].doc.run_date == date(2026, 9, 4)


def test_relevance_subject_hit_outranks_body_hit_then_newest_first():
    r = s.search(_corpus() + [_later_mention()], "export controls", sort="relevance")
    dates = [h.doc.run_date for h in r.editions]
    assert dates[0] == date(2026, 9, 3)          # subject + story
    assert dates[1] == date(2026, 9, 2)          # story-weight blurb ("chip controls")
    assert dates[2] == date(2026, 9, 4)          # only a Vibes mention, though newest
    r = s.search(_corpus(), "agent", sort="relevance")
    assert [h.doc.run_date for h in r.editions] == [date(2026, 9, 2), date(2026, 9, 1)]


def test_expansions_skip_synonyms_that_stem_to_the_typed_word():
    corpus = [_doc(subject="Digest: regulation", stories=[("A rule", "New regulation lands.")])]
    r = s.search(corpus, "regulation")
    assert r.total == 1 and r.expansions == ()
    corpus = [_doc(subject="Digest: rules", stories=[("A rule", "A regulatory body acts.")])]
    assert s.search(corpus, "regulation").expansions == ()  # same stem, same test
    corpus = [_doc(subject="Digest: rules", stories=[("A rule", "New legislation lands.")])]
    assert s.search(corpus, "regulation").expansions == ("legislation",)


def test_expansions_report_only_synonyms_that_hit():
    r = s.search(_corpus(), "export controls")
    assert r.expansions == ("chip controls",)
    r = s.search(_corpus(), '"export controls"')
    assert r.expansions == () and r.total == 1


def test_matched_passages_prefer_the_body_and_hide_the_subject_line():
    r = s.search(_corpus(), "agent")
    hit = r.editions[0]
    assert all(ph.passage.kind != "subject" for ph in hit.hits)
    assert hit.hits[0].passage.heading == "Agentic coding"
    # the snippet is the body under the printed headline, hits marked
    assert hit.hits[0].plain == "An autonomous agent shipped code."
    assert [seg for seg, m in hit.hits[0].snippet if m] == ["autonomous", "agent"]


def test_subject_only_match_shows_the_subject_passage():
    r = s.search(_corpus(), "lull")
    (hit,) = r.editions
    assert [ph.passage.kind for ph in hit.hits] == ["subject"]
    assert hit.more == 0  # the fallback row is not "-1 more" (pre-PR review)


def test_phrase_across_a_boundary_is_not_a_hit():
    """A phrase spanning heading→body or passage→passage never matches, and an
    edition is returned only when EVERY term hits some single passage."""
    doc = _doc(subject="Digest: x", stories=[("Ends with data", "Centre for AI Safety opens.")])
    assert s.search([doc], '"data centre"').total == 0
    assert s.search([doc], '"data centre" safety').total == 0
    assert s.search([doc], '"ai safety"').total == 1
    doc = _doc(subject="Digest: the data", stories=[("Centre stage", "x")])
    assert s.search([doc], '"data centre"').total == 0


def test_corpus_object_carries_its_vocabulary():
    c = s.Corpus((_doc(stories=[("Alpha beta", "gamma")]),))
    assert {"alpha", "beta", "gamma"} <= c.vocab and c.sorted_vocab == tuple(sorted(c.vocab))
    assert len(c) == 1 and s.search(c, "gamma").total == 1


def test_empty_query_is_empty_result():
    r = s.search(_corpus(), "   ")
    assert r.empty and r.editions == () and r.total == 0


def test_result_limit_reports_total():
    corpus = [_doc(subject=f"Digest: agents {i}", run_date=date(2026, 1, 1 + i)) for i in range(5)]
    r = s.search(corpus, "agents", limit=2)
    assert len(r.editions) == 2 and r.total == 5 and r.remaining == 3


def test_pages_walk_the_whole_result_in_order():
    corpus = [_doc(subject=f"Digest: agents {i}", run_date=date(2026, 1, 1 + i)) for i in range(5)]
    pages = [s.search(corpus, "agents", offset=o, limit=2) for o in (0, 2, 4, 6)]
    assert [[h.doc.run_date.day for h in p.editions] for p in pages] == [[5, 4], [3, 2], [1], []]
    assert [p.remaining for p in pages] == [3, 1, 0, 0]
    assert all(p.total == 5 for p in pages)


def test_more_counts_the_matching_passages_not_shown():
    stories = [(f"Agent story {i}", "x") for i in range(s.PASSAGES_PER_EDITION + 2)]
    r = s.search([_doc(subject="Digest: agents", stories=stories)], "agent")
    (hit,) = r.editions
    assert len(hit.hits) == s.PASSAGES_PER_EDITION and hit.more == 2
    r = s.search(_corpus(), "agent controls")
    assert r.editions[0].more == 0


# --- dates -------------------------------------------------------------------


def _dates(q):
    return s.parse_date_filters(q)


def test_date_operators_follow_gmail_after_inclusive_before_exclusive():
    rest, f = _dates("openai after:2026-08 before:2026-09")
    assert rest == "openai"
    assert (f.start, f.end) == (date(2026, 8, 1), date(2026, 8, 31))
    assert _dates("in:2026-08")[1] == f  # the same month, one operator
    assert _dates("after:2026-08-15")[1].start == date(2026, 8, 15)
    assert _dates("before:2026-08-15")[1].end == date(2026, 8, 14)
    assert _dates("in:2026-09-15")[1].start == _dates("in:2026-09-15")[1].end == date(2026, 9, 15)


def test_date_periods_cover_years_months_and_month_ends():
    assert (lambda f: (f.start, f.end))(_dates("in:2026")[1]) == (date(2026, 1, 1), date(2026, 12, 31))
    assert _dates("in:2026-12")[1].end == date(2026, 12, 31)
    assert _dates("in:2028-02")[1].end == date(2028, 2, 29)
    assert _dates("in:2026/7/4")[1].start == date(2026, 7, 4)
    assert _dates("IN:2026-07,")[1].start == date(2026, 7, 1)  # case, trailing comma


def test_several_date_operators_narrow_together():
    f = _dates("after:2026-07 after:2026-08-10 before:2026-10 in:2026-08")[1]
    assert (f.start, f.end) == (date(2026, 8, 10), date(2026, 8, 31))


def test_unreadable_dates_are_ignored_and_reported():
    rest, f = _dates("agents after:last-week in:2026-13 before:0001")
    assert rest == "agents" and not f.bounded
    assert f.ignored == ("after:last-week", "in:2026-13", "before:0001")


def test_date_operator_inside_quotes_is_part_of_the_phrase():
    rest, f = _dates('"after:2026" agents')
    assert rest == '"after:2026" agents' and not f.bounded


def test_search_filters_by_typed_dates_and_preset_since_together():
    corpus = _corpus() + [_later_mention()]
    r = s.search(corpus, "export controls before:2026-09-04")
    assert [h.doc.run_date for h in r.editions] == [date(2026, 9, 3), date(2026, 9, 2)]
    r = s.search(corpus, "export controls", since=date(2026, 9, 3))
    assert [h.doc.run_date for h in r.editions] == [date(2026, 9, 4), date(2026, 9, 3)]
    r = s.search(corpus, "export controls before:2026-09-04", since=date(2026, 9, 3))
    assert [h.doc.run_date for h in r.editions] == [date(2026, 9, 3)]
    assert (r.date_from, r.date_to) == (date(2026, 9, 3), date(2026, 9, 3))
    assert r.words == "export controls"


def test_dates_alone_list_every_edition_in_range():
    r = s.search(_corpus(), "in:2026-09 before:2026-09-03")
    assert not r.empty and r.terms == ()
    assert [h.doc.run_date for h in r.editions] == [date(2026, 9, 2), date(2026, 9, 1)]
    assert all(h.hits == () for h in r.editions)
    assert s.search(_corpus(), "after:garbage").empty


# --- sections ------------------------------------------------------------------


def _kinds(r):
    return [[ph.passage.kind for ph in h.hits] for h in r.editions]


def test_section_limits_the_match_to_that_part_of_an_edition():
    corpus = _corpus()  # "agent": a 9/2 story, a 9/1 Vibes line
    assert [h.doc.run_date.day for h in s.search(corpus, "agent").editions] == [2, 1]
    r = s.search(corpus, "agent", section="vibes")
    assert [h.doc.run_date.day for h in r.editions] == [1] and _kinds(r) == [["vibes"]]
    r = s.search(corpus, "agent", section="stories")
    assert [h.doc.run_date.day for h in r.editions] == [2] and _kinds(r) == [["story"]]
    assert s.search(corpus, "agent", section="takes").total == 0
    assert r.section == "stories"


def test_section_needs_every_term_inside_it():
    doc = _doc(subject="Digest: a day", stories=[("Agents ship", "Agents everywhere.")],
               vibes="Export controls loom.")
    assert s.search([doc], "agents export").total == 1
    assert s.search([doc], "agents export", section="stories").total == 0


def test_subject_line_counts_only_under_all_sections():
    assert s.search(_corpus(), "lull").total == 1
    assert s.search(_corpus(), "lull", section="stories").total == 0


def test_icymi_entries_are_stories():
    doc = _doc(subject="Digest: a day", stories=[],
               icymi=[{"title": "An older agents paper", "url": "https://arxiv.org/abs/1", "blurb": "why"}])
    assert _kinds(s.search([doc], "agents", section="stories")) == [["icymi"]]


def test_unknown_section_means_all():
    r = s.search(_corpus(), "agent", section="bogus")
    assert r.section == "" and r.total == 2


def test_dates_alone_with_a_section_list_editions_that_have_it():
    r = s.search(_corpus(), "in:2026-09", section="vibes")
    assert [h.doc.run_date.day for h in r.editions] == [1]


def test_expansions_count_only_the_section():
    doc = _doc(subject="Digest: a day", stories=[("A deal", "A GPU deal.")], vibes="Compute is king.")
    assert s.search([doc], "compute").expansions == ("gpu",)
    assert s.search([doc], "compute", section="vibes").expansions == ()


# --- did you mean ------------------------------------------------------------


def _agents_corpus():
    """'agent' in three editions, 'magnet' in one: difflib alone prefers
    magnet for "agnet" (0.91 vs 0.8); the edition count must win."""
    docs = [_doc(subject=f"Digest: {i}", run_date=date(2026, 9, i),
                 stories=[("An agent story", "The agent acted.")]) for i in (1, 2, 3)]
    docs.append(_doc(subject="Digest: 4", run_date=date(2026, 9, 4),
                     stories=[("Magnet", "A magnet for anthropic hiring.")]))
    return docs


def test_did_you_mean_corrects_a_word_the_archive_never_uses():
    r = s.search(_agents_corpus(), "agnet")
    assert r.total == 0 and r.suggestion == "agent"


def test_did_you_mean_keeps_case_dates_and_the_other_words():
    r = s.search(_agents_corpus(), "Anthropc magnet in:2026-09")
    assert r.suggestion == "Anthropic magnet in:2026-09"


def test_no_suggestion_when_the_words_are_real_but_never_together():
    r = s.search(_agents_corpus(), "agent magnet")
    assert r.total == 0 and r.suggestion is None


def test_no_suggestion_for_phrases_short_words_or_the_unfixable():
    corpus = _agents_corpus()
    assert s.search(corpus, '"agnet acted"').suggestion is None
    assert s.search(corpus, "agt").suggestion is None
    assert s.search(corpus, "zzyzx").suggestion is None
    assert s.search(corpus, "agnet zzyzx").suggestion is None  # half a fix still misses


def test_did_you_mean_fixes_several_typos_at_once():
    assert s.search(_agents_corpus(), "agnet anthropc").suggestion is None  # never together
    r = s.search(_agents_corpus(), "magnte anthropc hiring")
    assert r.suggestion == "magnet anthropic hiring"


def test_did_you_mean_leaves_quoted_phrases_as_typed():
    fix = s._replace_unquoted
    assert fix('"agnet acted" agnet', "agnet", "agent") == '"agnet acted" agent'
    assert fix('Agnet "x"', "agnet", "agent") == 'agent "x"'
    assert fix('“agnet”', "agnet", "agent") == '“agnet”'  # curly quotes too; nothing outside
    assert fix("agnets agnet", "agnet", "agent") == "agnets agent"  # whole words only


def test_did_you_mean_gives_up_past_the_fix_cap():
    words = ["agnet", "anthropc", "magnte", "hirign"][: s.SUGGEST_MAX_FIXES + 1]
    assert s.search(_agents_corpus(), " ".join(words)).suggestion is None


def test_suggestion_must_find_something_under_the_same_filters():
    corpus = _agents_corpus()  # "anthropic" is only in the 4 Sep story
    assert s.search(corpus, "anthropc", section="stories").suggestion == "anthropic"
    assert s.search(corpus, "anthropc", section="vibes").suggestion is None
    assert s.search(corpus, "anthropc before:2026-09-04").suggestion is None


def test_range_start_counts_today_in_the_days():
    today = date(2026, 10, 1)
    assert s.range_start("week", today) == date(2026, 9, 25)
    assert s.range_start("", today) is None and s.range_start("bogus", today) is None


def test_snippet_windows_around_the_first_hit_with_ellipses():
    text = "lead " * 60 + "REGULATORY capture " + "tail " * 60
    segs = s.snippet(text.strip(), _terms("regulation"), width=80)
    assert segs[0] == ("… ", False) and segs[-1] == (" …", False)
    marked = [seg for seg, m in segs if m]
    assert marked == ["REGULATORY"]
    plain = "".join(seg for seg, _ in segs)
    assert len(plain) <= 80 + 4
    assert plain[2:].split(" ")[0] == "lead"  # snapped to a word boundary
    assert plain.endswith("tail …")


def test_snippet_short_text_is_whole_and_marks_every_hit():
    segs = s.snippet("agents and more agents", _terms("agent"))
    assert "".join(seg for seg, _ in segs) == "agents and more agents"
    assert sum(1 for _, m in segs if m) == 2


# --- routes ------------------------------------------------------------------


async def test_search_page_renders_matches_with_highlights(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="June: compute deals",
                      stories=[("GPU cluster", "A big GPU cluster deal.")])
    await _sent_issue(session, run_date=date(2026, 6, 2), subject="June: policy",
                      stories=[("A bill", "Congress debates a bill.")])

    resp = await archive_routes.archive_search_page(_req(), "chips", session)
    html = _body(resp)
    assert resp.status_code == 200
    assert resp.headers.get("x-robots-tag") == "noindex"
    assert "1 edition matches <b>chips</b>" in html
    assert "Also matched: compute, gpu" in html  # the subject says compute
    assert "<mark>GPU</mark>" in html
    assert "June: compute deals" in html and "June: policy" not in html
    assert 'value="chips"' in html


async def test_search_page_escapes_the_query_and_hits_nothing(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="An edition",
                      stories=[("Story", "Blurb.")])
    resp = await archive_routes.archive_search_page(_req(), "<script>alert(1)</script>", session)
    html = _body(resp)
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert "No edition matches every word" in html


async def test_search_page_says_editions_match_in_the_plural(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="One", stories=[("Agents", "x")])
    await _sent_issue(session, run_date=date(2026, 6, 2), subject="Two", stories=[("Agents", "y")])
    html = _body(await archive_routes.archive_search_page(_req(), "agents", session))
    assert "2 editions match <b>agents</b>" in html


async def test_search_is_rate_limited_per_ip(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="One", stories=[("Agents", "x")])
    for _ in range(archive_routes._search_limiter.max_hits):
        assert (await archive_routes.archive_search_page(_req(), "agents", session)).status_code == 200
    resp = await archive_routes.archive_search_page(_req(), "agents", session)
    assert resp.status_code == 429 and resp.headers["retry-after"] == "60"
    assert "Too many searches" in _body(resp) and 'value="agents"' in _body(resp)
    # another address is unaffected; the JSON route shares the limiter
    assert (await archive_routes.archive_search_page(_req("198.51.100.1"), "agents", session)).status_code == 200
    api = await archive_routes.api_archive_search(_req(), Response(), "agents", session)
    assert api.status_code == 429


async def test_over_long_query_is_clamped_not_rejected(session):
    resp = await archive_routes.archive_search_page(_req(), "x" * 5000, session)
    assert resp.status_code == 200 and 'value="' + "x" * s.QUERY_MAX_CHARS + '"' in _body(resp)


async def test_search_page_without_a_query_is_just_the_box(session):
    resp = await archive_routes.archive_search_page(_req(), None, session)
    html = _body(resp)
    assert 'class="archive-search"' in html and "autofocus" in html
    assert "Try a topic" in html


async def test_search_respects_the_archive_floor_and_status(session, monkeypatch):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="Early", stories=[("Agents", "x")])
    await _sent_issue(session, run_date=date(2026, 6, 20), subject="Later", stories=[("Agents", "y")])
    draft = Issue(run_date=date(2026, 6, 21), status=IssueStatus.DRAFT, subject="Draft agents")
    session.add(draft)
    await session.flush()
    monkeypatch.setattr(config, "ARCHIVE_MIN_RUN_DATE", date(2026, 6, 10), raising=False)

    html = _body(await archive_routes.archive_search_page(_req(), "agents", session))
    assert "Later" in html and "Early" not in html and "Draft agents" not in html


async def test_corpus_cache_rebuilds_when_the_visible_set_changes(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="One", stories=[("Agents", "x")])
    first = await archive_routes._search_corpus(session)
    assert [d.subject for d in first.docs] == ["One"]
    assert await archive_routes._search_corpus(session) is first  # cached
    await _sent_issue(session, run_date=date(2026, 6, 2), subject="Two", stories=[("Agents", "y")])
    second = await archive_routes._search_corpus(session)
    assert [d.subject for d in second.docs] == ["Two", "One"]


async def test_api_search_shape(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="Digest: welfare",
                      stories=[("Model welfare", "On sentience and moral status.")])
    r = Response()
    payload = await archive_routes.api_archive_search(_req(), r, "consciousness", session)
    data = json.loads(payload.model_dump_json())
    assert r.headers["cache-control"] == archive_routes._PUBLIC_CACHE
    assert data["total"] == 1 and data["query"] == "consciousness"
    assert data["terms"][0]["term"] == "consciousness" and "sentience" in data["terms"][0]["variants"]
    (res,) = data["results"]
    assert res["subject"] == "Digest: welfare" and res["run_date"] == "2026-06-01"
    (m,) = res["matches"]
    assert m["kind"] == "story" and m["heading"] == "Model welfare"
    assert m["snippet"] == "On sentience and moral status."  # attribution not in the snippet
    assert "<mark>" not in m["snippet"]

    empty = await archive_routes.api_archive_search(_req(), Response(), "", session)
    assert empty.total == 0 and empty.results == []


async def _agents_editions(session, n):
    """``n`` sent editions on 1..n June, each with one "Agents" story."""
    for day in range(1, n + 1):
        await _sent_issue(session, run_date=date(2026, 6, day), subject=f"June {day}",
                          stories=[("Agents", f"Day {day}.")])


async def test_search_page_is_newest_first_and_pages_with_show_more(session, monkeypatch):
    monkeypatch.setattr(s, "PAGE_SIZE", 2)
    await _agents_editions(session, 5)

    html = _body(await archive_routes.archive_search_page(_req(), "agents", session))
    assert html.index("June 5") < html.index("June 4") and "June 3" not in html
    assert "5 editions match <b>agents</b>." in html
    assert 'class="search-more" href="/archive/search?q=agents&amp;page=2"' in html
    assert "(3 left)" in html and "DOMParser" in html
    # The markup the Show-more script reads (ul.results > li, a.issue-link,
    # a.search-more); renaming one breaks it with only the fallback link to show.
    assert '<ul class="results"><li class="result"><a class="issue-link" href="/archive/' in html
    for hook in ('"ul.results"', '"ul.results > li"', '"a.issue-link"', '"a.search-more"'):
        assert hook in templates._SHOW_MORE_JS

    html = _body(await archive_routes.archive_search_page(_req(), "agents", session, page="3"))
    assert "June 1" in html and "June 2" not in html
    assert "Showing 5–5." in html and "search-more" not in html


async def test_subject_only_match_renders_no_more_line(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="Digest: a quiet lull",
                      stories=[("Nothing much", "Slow day.")])
    html = _body(await archive_routes.archive_search_page(_req(), "lull", session))
    assert "1 edition matches <b>lull</b>." in html and "more match" not in html


async def test_search_page_past_the_last_page_links_back(session):
    await _agents_editions(session, 1)
    html = _body(await archive_routes.archive_search_page(_req(), "agents", session, page="9"))
    assert "No more results" in html and 'href="/archive/search?q=agents"' in html


async def test_search_options_keep_each_other_and_ride_the_form(session, monkeypatch):
    monkeypatch.setattr(config, "editorial_today", lambda now=None: date(2026, 6, 30))
    await _agents_editions(session, 2)
    await _sent_issue(session, run_date=date(2026, 6, 25), subject="June 25",
                      stories=[("Agents", "Late June.")])

    html = _body(await archive_routes.archive_search_page(
        _req(), "agents", session, sort="oldest", range_="week"))
    assert "June 25" in html and "June 1" not in html  # past week from 30 June
    assert "1 edition from the past week matches <b>agents</b>." in html
    assert '<b aria-current="true">Past week</b>' in html
    assert '<b aria-current="true">Oldest first</b>' not in html  # one result: no Sort row
    assert 'href="/archive/search?q=agents&amp;sort=oldest&amp;range=month"' in html
    assert 'href="/archive/search?q=agents&amp;sort=oldest"' in html  # "Any time"
    assert '<input type="hidden" name="sort" value="oldest">' in html
    assert '<input type="hidden" name="range" value="week">' in html

    html = _body(await archive_routes.archive_search_page(_req(), "agents", session, sort="oldest"))
    assert '<b aria-current="true">Oldest first</b>' in html
    assert '<b aria-current="true">Any time</b>' in html
    assert html.index("June 1") < html.index("June 25")
    assert 'name="range"' not in html


async def test_search_page_typed_dates_show_in_the_summary(session):
    await _agents_editions(session, 3)
    html = _body(await archive_routes.archive_search_page(
        _req(), "agents after:2026-06-02 before:soon", session))
    assert "2 editions since 2 Jun 2026 match <b>agents</b>." in html
    assert "Couldn’t read the date in <b>before:soon</b>" in html
    assert "June 3" in html and "June 1" not in html
    assert 'value="agents after:2026-06-02 before:soon"' in html  # the box keeps the text
    # The typed operators bound the range, so "Any time" is not current: it
    # links to the words alone (PR #731 review).
    assert '<b aria-current="true">Any time</b>' not in html
    assert '<a href="/archive/search?q=agents" rel="nofollow">Any time</a>' in html
    # ...and that link keeps the reader's other options, the section included.
    html = _body(await archive_routes.archive_search_page(
        _req(), "agents after:2026-06-02", session, sort="oldest", section="stories"))
    assert ('<a href="/archive/search?q=agents&amp;sort=oldest&amp;section=stories" '
            'rel="nofollow">Any time</a>') in html
    html = _body(await archive_routes.archive_search_page(_req(), "in:2026-06-02", session))
    assert "1 edition on 2 Jun 2026." in html and "June 2" in html
    assert "Any time" not in html  # operators alone: nothing left to search without them


async def test_inverted_date_range_says_the_dates_do_not_overlap(session):
    await _agents_editions(session, 3)
    html = _body(await archive_routes.archive_search_page(
        _req(), "agents after:2026-06-03 before:2026-06-02", session))
    assert "Those dates don’t overlap: the range starts on 3 Jun 2026 but ends on 1 Jun 2026." in html
    assert "wider date range" not in html


async def test_date_only_listing_offers_no_best_match(session):
    await _agents_editions(session, 3)
    html = _body(await archive_routes.archive_search_page(_req(), "in:2026-06", session))
    assert "3 editions from 1 Jun 2026 to 30 Jun 2026." in html
    assert "Oldest first" in html and "Best match" not in html


async def test_jump_link_words_are_printed_on_the_edition_page(session):
    """Every passage kind's ``#:~:text=`` words appear on its edition page, so a
    renderer change that rewords a heading can't silently turn a jump into
    "open at the top" (PR #729 review)."""
    issue = await _sent_issue(
        session, run_date=date(2026, 6, 1), subject="Digest: every section",
        stories=[("GPT-6 Luna ships, with agents & tools", "Story blurb.")],
        quick_takes=[{"quote": "First line of the take.\nSecond line", "url": "https://x.com/a/status/1",
                      "blurb": "card note", "author": "Jane", "affiliation": None, "source_name": "X"}],
        icymi=[{"title": "An older paper worth a look", "url": "https://arxiv.org/abs/1",
                "blurb": "why now"}],
        releases=[{"name": "Model 3.1 Pro", "url": "https://lab.example/m", "thread_url": None,
                   "aa_score": "", "cost": "", "kind": "frontier", "note": "Fast and cheap.",
                   "source_name": "Example Lab"}],
        checkins=[{"label": "30 Days On", "target_issue_id": "t",
                   "items": [{"title": "Then story headline", "url": "https://e/then",
                              "update": "What happened since then."}]}],
        vibes="Vibes column prose.",
        lighter_side={"title": "A lighter note title", "url": "https://fun.example/1",
                      "blurb": "lighter blurb"},
    )
    page = _body(await archive_routes.archive_issue(str(issue.id), session))
    printed = re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", page))).lower()
    (doc,) = (await archive_routes._search_corpus(session)).docs
    kinds = set()
    for p in doc.passages:
        frag = templates._text_fragment(p)
        if frag:
            words = unquote(frag.removeprefix("#:~:text="))
            assert words.lower() in printed, (p.kind, words)
            kinds.add(p.kind)
    assert kinds == {"story", "take", "icymi", "release", "checkin", "vibes", "lighter"}


async def test_section_row_keeps_the_other_options_and_rides_the_form(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="June 1",
                      stories=[("Agents", "x")], vibes="Agents again.")
    await _sent_issue(session, run_date=date(2026, 6, 2), subject="June 2",
                      stories=[("Agents", "y")])
    html = _body(await archive_routes.archive_search_page(
        _req(), "agents", session, sort="oldest", section="vibes"))
    assert "1 edition matches <b>agents</b> in the Vibes column." in html
    assert "June 1" in html and "June 2" not in html
    assert '<b aria-current="true">Vibes</b>' in html
    assert 'href="/archive/search?q=agents&amp;sort=oldest&amp;section=takes"' in html
    assert 'href="/archive/search?q=agents&amp;sort=oldest&amp;range=week&amp;section=vibes"' in html
    assert '<input type="hidden" name="section" value="vibes">' in html

    html = _body(await archive_routes.archive_search_page(
        _req(), "agents", session, section="takes"))
    assert "No edition matches every word in Quick Takes. Try fewer words, a different " \
           "spelling, or all sections." in html
    assert '<b aria-current="true">All</b>' not in html


async def test_date_only_listing_names_the_section(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="June 1",
                      stories=[("Agents", "x")], vibes="A column.")
    await _sent_issue(session, run_date=date(2026, 6, 2), subject="June 2", stories=[("Agents", "y")])
    html = _body(await archive_routes.archive_search_page(_req(), "in:2026-06", session, section="vibes"))
    assert "1 edition from 1 Jun 2026 to 30 Jun 2026 with the Vibes column." in html
    html = _body(await archive_routes.archive_search_page(_req(), "in:2026-06", session, section="takes"))
    assert "No edition in that date range has Quick Takes." in html


async def test_rate_limited_page_keeps_the_section(session):
    archive_routes._search_limiter._hits.clear()
    for _ in range(archive_routes._search_limiter.max_hits):
        await archive_routes.archive_search_page(_req(), "agents", session, section="takes")
    resp = await archive_routes.archive_search_page(_req(), "agents", session, section="takes")
    assert resp.status_code == 429
    assert '<input type="hidden" name="section" value="takes">' in _body(resp)


async def test_did_you_mean_links_the_corrected_query_with_the_options(session):
    await _sent_issue(session, run_date=date(2026, 6, 1), subject="June 1",
                      stories=[("Anthropic ships", "A new model.")])
    html = _body(await archive_routes.archive_search_page(
        _req(), "anthropc model", session, sort="oldest"))
    assert ('Did you mean <a href="/archive/search?q=anthropic+model&amp;sort=oldest">'
            "<b>anthropic</b> model</a>?") in html
    assert "0 editions match <b>anthropc model</b>." in html


async def test_bad_search_options_fall_back_to_the_defaults(session):
    await _agents_editions(session, 2)
    resp = await archive_routes.archive_search_page(
        _req(), "agents", session, sort="sideways", range_="decade", page="lots")
    html = _body(resp)
    assert resp.status_code == 200
    assert '<b aria-current="true">Newest first</b>' in html
    assert '<b aria-current="true">Any time</b>' in html
    assert html.index("June 2") < html.index("June 1")


async def test_result_headings_jump_to_their_passage(session):
    await _sent_issue(
        session, run_date=date(2026, 6, 1), subject="Digest: launches",
        stories=[("GPT-6 Luna ships, with agents", "A cheap agents model.")],
        quick_takes=[{"quote": "Agents are here.\nMore soon", "url": "https://x.com/a/status/1",
                      "blurb": None, "author": "Jane", "affiliation": None, "source_name": "X"}],
        vibes="Agents everywhere.",
    )
    html = _body(await archive_routes.archive_search_page(_req(), "agents", session))
    assert "#:~:text=GPT%2D6%20Luna%20ships%2C%20with%20agents\">" in html
    assert "#:~:text=Agents%20are%20here.\">" in html  # a take's first line only
    assert "#:~:text=Claude%E2%80%99s%20Vibes\">" in html


async def test_api_search_pages_and_dates(session, monkeypatch):
    monkeypatch.setattr(s, "PAGE_SIZE", 2)
    await _agents_editions(session, 3)
    data = json.loads((await archive_routes.api_archive_search(
        _req(), Response(), "agents in:2026-06", session, sort="oldest")).model_dump_json())
    assert data["sort"] == "oldest" and data["page"] == 1 and data["has_more"] is True
    assert [r["run_date"] for r in data["results"]] == ["2026-06-01", "2026-06-02"]
    assert (data["date_from"], data["date_to"]) == ("2026-06-01", "2026-06-30")
    data = json.loads((await archive_routes.api_archive_search(
        _req(), Response(), "agents", session, page="2")).model_dump_json())
    assert data["has_more"] is False and [r["run_date"] for r in data["results"]] == ["2026-06-01"]
    assert data["section"] == "" and data["suggestion"] is None
    data = json.loads((await archive_routes.api_archive_search(
        _req(), Response(), "agnets", session, section="stories")).model_dump_json())
    assert data["total"] == 0 and data["section"] == "stories" and data["suggestion"] == "agents"


async def test_archive_index_carries_the_search_form(session):
    html = _body(await archive_routes.archive(session))
    assert 'action="/archive/search"' in html and 'name="q"' in html


def test_search_route_is_declared_before_the_issue_route():
    """``/archive/search`` must not be swallowed by ``/archive/{issue_id}``."""
    paths = [r.path for r in archive_routes.router.routes]
    assert paths.index("/archive/search") < paths.index("/archive/{issue_id}")


def test_multiline_quote_keeps_a_visible_boundary_in_the_search_row():
    """A card keeps its author's line breaks (2026-09-21), but a search row is
    one line — so the take passage joins the lines with " | " (the 2026-09-07
    ask for any surface that can't show a break) instead of running them
    together as "New paper! Details:"."""
    doc = _doc(
        subject="Digest: s", stories=[],
        quick_takes=[{"quote": "New paper!\nDetails:\n\n  three   things", "url": "https://x.com/a/status/1",
                      "blurb": None, "author": "Jane", "affiliation": None, "source_name": "X"}],
    )
    (take,) = [p for p in doc.passages if p.kind == "take"]
    assert take.heading == "New paper! | Details: | three things"
    r = s.search([doc], '"three things"', synonyms=False)
    assert r.total == 1


def test_a_snippet_that_only_repeats_the_heading_is_flagged_and_hidden():
    """A release listed without a note hits only in its name: every surface
    used to print "Mistral Large 4" twice. The snippet is flagged; the web
    row drops it while the heading shows whole, and keeps it under a cut
    heading, where it can show the hit the cut hid."""
    from datetime import date

    from server import templates

    bare = s.Passage("release", "Notable AI releases", "Mistral Large 4", url="https://m.ai/l4")
    long_quote = "Opening words of a long quoted post. " * 8 + "The key claim about Mistral comes late."
    take = s.Passage("take", "Quick Take", long_quote, url="https://x.com/a/status/1")
    doc = s.EditionDoc("id-1", date(2026, 10, 7), "Digest: x", (bare, take))
    result = s.search([doc], "mistral")
    by_kind = {ph.passage.kind: ph for ph in result.editions[0].hits}
    assert by_kind["release"].repeats_heading
    assert by_kind["take"].repeats_heading          # a slice of the heading, nothing new
    html = templates._search_result(result.editions[0])
    release_row = html.split('hit-release')[1].split('</li>')[0]
    take_row = html.split('hit-take')[1].split('</li>')[0]
    assert "hit-snippet" not in release_row          # heading shown whole: no echo
    assert "hit-snippet" in take_row                 # heading cut at 110: the hit stays visible


def test_hugging_face_is_found_spelled_either_way():
    two = s.EditionDoc("a", date(2026, 7, 19), "x", (s.Passage("story", "Story", "Hugging Face breach disclosed"),))
    one = s.EditionDoc("b", date(2026, 7, 23), "y", (s.Passage("story", "Story", "HuggingFace follow-up"),))
    for q in ("HuggingFace", "Hugging Face", "hugging face"):
        assert {h.doc.issue_id for h in s.search([two, one], q).editions} == {"a", "b"}, q
