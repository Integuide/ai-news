"""What an assistant can actually answer from the MCP tools' results
(server/mcp_tools.py): each result read through ``structuredContent`` alone,
the release register and quick takes over a period, and a search miss that
says why it missed. The protocol, the events and the endpoint's guards are in
test_mcp_routes.py."""

import asyncio
import hashlib
import json
from datetime import date, datetime, timedelta, timezone

import jsonschema
import pytest

from ai_news import archive_search, config, db
from ai_news.models import Item, ItemStatus
from server import archive_routes, mcp_tools
from tests.test_mcp_routes import _call, _modern, _seed

RELEASES = [
    {"name": "Gemini 4 Argon", "url": "https://blog.google/argon", "kind": "frontier",
     "aa_score": "AA 71", "cost": "$0.20 / $2 / $10 per MTok", "note": "restricted preview",
     "thread_url": "https://x.com/google/status/1"},
    {"name": "Muse Ember", "url": "https://muse.example/ember", "kind": "image", "note": ""},
]
TAKES = [
    {"quote": "Argon is the first model I trust with a refactor.\nSecond line of the post.",
     "url": "https://x.com/dev/status/2", "author": "Dev Person", "source_name": "X",
     "blurb": "A practitioner's read."},
]


@pytest.fixture
def archive(client):
    _seed([
        (date(2026, 9, 28), [("Lab ships a new frontier model", "It tops the coding evals."),
                             ("Senate hearing on export controls", "Chips to China.")], {}),
        (date(2026, 9, 29), [("Humanoid robot startup raises", "Robotics money keeps flowing.")],
         {"releases": RELEASES, "quick_takes": TAKES}),
        (date(2026, 10, 1), [("EU AI Act guidance lands", "The Commission publishes guidance.")],
         {"releases": [{"name": "Claude Fable 5.2", "url": "https://anthropic.example/fable",
                        "kind": "frontier", "note": "general availability"}]}),
    ])
    return client


# --- the catalogue is frozen ---------------------------------------------------------

# sha256 of the tools/list payload since 2026-12-22 (every title and description
# reworded to open with the question it answers, before the ChatGPT plugin was
# submitted). Once the plugin
# is submitted, OpenAI rescans the live server daily and holds a plugin whose
# tool names, titles, descriptions, annotations or schemas changed until it is
# reviewed again, so a change to any of them is a decision, never a side
# effect: from then on change this hash only together with a resubmission
# (docs/mcp.md, integrations/README.md).
CATALOGUE_SHA256 = "90be3eb42fd6d0391066eda9faa9670e31ca430baf3f11e6b62e457283787ca3"


def _catalogue_hash(tools) -> str:
    # The raw feed's description quotes two env-overridable thresholds; hash
    # it as the defaults read, so a dev .env that tunes them doesn't fail this.
    live = (f"({config.RELEVANCE_THRESHOLD}+ is a digest candidate; "
            f"{config.RAW_FEED_MIN_SCORE} is this feed's floor)")
    text = json.dumps(tools, sort_keys=True, ensure_ascii=False)
    assert json.dumps(live, ensure_ascii=False)[1:-1] in text
    text = text.replace(json.dumps(live, ensure_ascii=False)[1:-1],
                        "(40+ is a digest candidate; 15 is this feed's floor)")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_tool_catalogue_is_unchanged(client):
    tools = _modern(client, "tools/list").json()["result"]["tools"]
    assert _catalogue_hash(tools) == CATALOGUE_SHA256


# --- structuredContent is enough on its own -------------------------------------------


def _answer(client, tool, args=None):
    """One call, read the way Claude Code reads it: ``structuredContent``
    alone (it builds the tool result from that and drops the text block),
    checked against the tool's declared outputSchema on the way."""
    result = _call(client, tool, args)
    assert result["isError"] is False, result
    sc = result["structuredContent"]
    jsonschema.validate(sc, mcp_tools.TOOLS[tool]["definition"]["outputSchema"])
    # One text, two channels: a client that reads either gets the same answer.
    assert sc["text"] == result["content"][0]["text"]
    return sc


def test_an_edition_read_from_structured_content_has_its_summaries(archive):
    sc = _answer(archive, "get_edition", {"date": "2026-09-29"})
    assert "Robotics money keeps flowing." in sc["text"]          # the why-it-matters blurb
    assert "restricted preview" in sc["text"]                     # a release line
    assert "Argon is the first model I trust" in sc["text"]       # a quick take
    assert sc["stories"] == [{"title": "Humanoid robot startup raises",
                              "source_url": "https://src.example/2026-09-29/0"}]
    latest = _answer(archive, "get_latest_edition")
    assert "The Commission publishes guidance." in latest["text"]


def test_a_timeline_read_from_structured_content_has_its_summaries(archive):
    sc = _answer(archive, "list_editions", {"detail": "summaries"})
    assert "Chips to China." in sc["text"]
    assert "source: https://src.example/2026-09-28/1" in sc["text"]
    assert [e["date"] for e in sc["editions"]] == ["2026-10-01", "2026-09-29", "2026-09-28"]


def test_a_search_read_from_structured_content_has_its_passages(archive):
    sc = _answer(archive, "search_archive", {"query": "chips"})
    assert "Senate hearing on export controls" in sc["text"]
    assert "Chips to China." in sc["text"]                        # the matching snippet
    assert "source: https://src.example/2026-09-28/1" in sc["text"]
    assert sc["total"] == 1


def test_the_raw_feed_read_from_structured_content_keeps_its_warning(archive):
    async def add():
        async with db.session_scope() as s:
            s.add(Item(url="https://raw.example/1", title="A fresh arXiv paper", relevance_score=40,
                       summary="We study things carefully.", categories={}, status=ItemStatus.SCORED,
                       fetched_at=datetime.now(timezone.utc) - timedelta(hours=2)))
    asyncio.run(add())
    sc = _answer(archive, "get_raw_feed", {"hours": 6})
    assert "Uncurated" in sc["text"] and "relevance 40" in sc["text"]
    assert "We study things carefully." in sc["text"]
    assert {"title": "A fresh arXiv paper", "url": "https://raw.example/1"} in sc["items"]


def test_the_raw_feed_prints_an_x_post_once(archive):
    """An X post's title is its own opening text, so the snippet under it was
    the same words again (the email dropped the repeat; the tool had not)."""
    post = "Benchmarks are saturating faster than anyone can write new ones, and"
    async def add():
        async with db.session_scope() as s:
            s.add(Item(url="https://x.com/someone/status/123", title=post, relevance_score=55,
                       summary=post + " the labs know it.", categories={}, status=ItemStatus.SCORED,
                       fetched_at=datetime.now(timezone.utc) - timedelta(hours=2)))
            s.add(Item(url="https://raw.example/2", title="A paper with an abstract", relevance_score=40,
                       summary="We study things carefully.", categories={}, status=ItemStatus.SCORED,
                       fetched_at=datetime.now(timezone.utc) - timedelta(hours=2)))
    asyncio.run(add())
    text = _answer(archive, "get_raw_feed", {"hours": 6})["text"]
    assert text.count("Benchmarks are saturating") == 1
    assert "We study things carefully." in text


def test_a_miss_and_an_empty_archive_explain_themselves_in_structured_content(archive):
    miss = _answer(archive, "get_edition", {"date": "2026-09-30"})
    assert miss["date"] is None and miss["nearest"] == ["2026-09-29", "2026-10-01"]
    assert "Nearest editions: 2026-09-29, 2026-10-01" in miss["text"]
    none = _answer(archive, "search_archive", {"query": "zeppelin"})
    assert none["results"] == [] and "No editions match 'zeppelin'" in none["text"]


def test_an_error_result_carries_no_structured_content(archive):
    result = _call(archive, "get_edition", {"date": "last tuesday"})
    assert result["isError"] is True and "structuredContent" not in result


# --- "what was released this week?" ---------------------------------------------------


def _text(client, tool, args=None):
    return _answer(client, tool, args)["text"]


def test_a_headline_timeline_names_each_editions_releases(archive):
    text = _text(archive, "list_editions")
    assert "  Released: Gemini 4 Argon (frontier); Muse Ember (image)\n" in text
    assert "  Released: Claude Fable 5.2 (frontier)\n" in text
    # An edition with no register prints no line, and headlines mode stays
    # one line a release: no figures, notes or quick takes.
    day = text[text.index("2026-09-28 —"):]
    assert "Released" not in day
    assert "restricted preview" not in text and "Argon is the first model" not in text


def test_a_summaries_timeline_carries_the_release_register_and_quick_takes(archive):
    text = _text(archive, "list_editions", {"from_date": "2026-09-29", "to_date": "2026-09-29",
                                            "detail": "summaries"})
    # The register line as the edition prints it: name, figures, note, links.
    assert ("  Notable AI releases:\n"
            "  - Gemini 4 Argon · frontier · AA 71 · $0.20 cached / $2 in / $10 out per MTok"
            " — restricted preview\n"
            "    https://blog.google/argon\n"
            "    Thread: https://x.com/google/status/1\n"
            "  - Muse Ember · image\n"
            "    https://muse.example/ember\n") in text
    # A quick take: who, the post's first line (cut marked), its link.
    assert ("  Quick takes:\n"
            "  - \"Argon is the first model I trust with a refactor. …\" — Dev Person via X\n"
            "    https://x.com/dev/status/2\n") in text
    assert "Second line of the post." not in text


def test_search_lists_a_sections_passages_when_no_words_are_given(archive):
    sc = _answer(archive, "search_archive", {"query": "", "section": "releases",
                                             "from_date": "2026-09-29"})
    text = sc["text"]
    assert text.startswith("2 edition(s) with release lines since 2026-09-29; showing 1–2 (newest first).")
    assert [r["date"] for r in sc["results"]] == ["2026-10-01", "2026-09-29"]
    assert ("  [Notable AI releases] Gemini 4 Argon\n"
            "    frontier · AA 71 · $0.20 cached / $2 in / $10 out per MTok\n"
            "    restricted preview\n"
            "    source: https://blog.google/argon\n") in text
    assert "  [Notable AI releases] Muse Ember\n    image\n    source: https://muse.example/ember\n" in text
    assert "  [Notable AI releases] Claude Fable 5.2\n    frontier\n    general availability\n" in text
    # The 28th has no register, so it is not an edition "with release lines".
    assert "2026-09-28" not in text


def test_search_needs_no_query_key_at_all_with_a_section(archive):
    # Nothing validates arguments against the inputSchema before the handler,
    # so a model that leaves query out with a section set is answered too.
    sc = _answer(archive, "search_archive", {"section": "takes"})
    assert sc["total"] == 1
    assert sc["text"].startswith("1 edition(s) with Quick Takes; showing 1–1")
    assert "[Quick Take] Argon is the first model I trust with a refactor. | Second line" in sc["text"]
    assert "    — Dev Person via X\n" in sc["text"]
    assert "    A practitioner's read.\n" in sc["text"]


def test_search_with_dates_alone_lists_the_editions_and_points_at_the_timeline(archive):
    sc = _answer(archive, "search_archive", {"query": " ", "to_date": "2026-09-29"})
    assert [r["date"] for r in sc["results"]] == ["2026-09-29", "2026-09-28"]
    assert sc["text"].startswith("2 edition(s) up to 2026-09-29; showing 1–2 (newest first).")
    assert "list_editions" in sc["text"]


def test_search_with_nothing_to_search_for_is_still_an_error(archive):
    for args in ({}, {"query": ""}, {"query": "  ", "sort": "oldest"}):
        result = _call(archive, "search_archive", args)
        assert result["isError"] is True, args
        assert "query is required" in result["content"][0]["text"]


def test_a_section_listing_with_nothing_in_range_says_what_was_looked_at(archive):
    sc = _answer(archive, "search_archive", {"query": "", "section": "releases",
                                             "to_date": "2026-09-28"})
    assert sc["total"] == 0
    assert "No edition has release lines up to 2026-09-28." in sc["text"]
    assert "Widen the search" in sc["text"]


def test_a_section_listing_shows_the_whole_register_of_a_busy_day(client):
    """The register is at most six lines and the listing IS the answer to
    "what shipped?", so it is not cut at the four passages a word search
    shows as evidence of a match."""
    six = [{"name": f"Model {n}", "url": f"https://lab.example/{n}", "note": f"note {n}"}
           for n in range(1, 7)]
    _seed([(date(2026, 10, 3), [("A story", "Why.")], {"releases": six})])
    text = _text(client, "search_archive", {"query": "", "section": "releases"})
    assert all(f"[Notable AI releases] Model {n}\n" in text for n in range(1, 7))
    assert "more" not in text


def test_a_release_search_hit_prints_its_figures(archive):
    text = _text(archive, "search_archive", {"query": "Gemini", "section": "releases"})
    assert ("  [Notable AI releases] Gemini 4 Argon\n"
            "    frontier · AA 71 · $0.20 cached / $2 in / $10 out per MTok\n"
            "    restricted preview\n"
            "    source: https://blog.google/argon\n") in text
    # A hit on the figures alone still prints them once, with the note.
    by_kind = _text(archive, "search_archive", {"query": "image", "section": "releases"})
    assert "  [Notable AI releases] Muse Ember\n    image\n    source:" in by_kind


def test_a_quick_take_search_hit_names_its_author_once(archive):
    by_words = _text(archive, "search_archive", {"query": "refactor"})
    assert "    — Dev Person via X\n" in by_words
    by_author = _text(archive, "search_archive", {"query": "\"Dev Person\""})
    assert by_author.count("Dev Person via X") == 1


def test_a_query_of_punctuation_alone_is_a_miss_not_an_empty_archive(archive):
    sc = _answer(archive, "search_archive", {"query": "!!!"})
    assert sc["total"] == 0 and sc["text"] == "No editions match '!!!'.\n"
    # The same with a section is that section's listing.
    assert _answer(archive, "search_archive", {"query": "*", "section": "releases"})["total"] == 2


def test_the_web_search_still_lists_bare_editions_for_operators_alone(archive):
    """The section listing is the MCP tool's (``search(browse=True)``); the
    reader search's "operators alone list the range" is unchanged, and a
    section with nothing typed is still nothing to search for."""
    r = archive.get("/api/archive/search", params={"q": "after:2026-09-29", "section": "releases"})
    results = r.json()["results"]
    assert [x["run_date"] for x in results] == ["2026-10-01", "2026-09-29"]
    assert all(x["matches"] == [] for x in results)

    async def corpus():
        async with db.session_scope() as s:
            return await archive_routes._search_corpus(s)
    docs = asyncio.run(corpus())
    assert archive_search.search(docs, "", section="releases").total == 0
    listed = archive_search.search(docs, "", section="releases", browse=True)
    assert listed.total == 2 and [len(h.hits) for h in listed.editions] == [1, 2]
    # Without a section there is nothing to list per edition.
    assert archive_search.search(docs, "", browse=True).total == 0


# --- a miss says why it missed ---------------------------------------------------------


def test_a_search_page_past_the_end_says_so(client):
    """page=9 of a 43-edition result read "No editions match 'export
    controls'" (2026-11-11): a model reports that as "never covered"."""
    _seed([(date(2026, 8, 1) + timedelta(days=n), [(f"Export controls update {n}", "Why.")], {})
           for n in range(45)])
    past = _answer(client, "search_archive", {"query": "export controls", "page": 9})
    assert past["text"] == ("Page 9 is past the end: 45 editions match, 20 per page, "
                            "so the last page is 3.\n")
    assert (past["total"], past["page"], past["has_more"], past["results"]) == (45, 9, False, [])
    assert "No editions match" not in past["text"]
    last = _answer(client, "search_archive", {"query": "export controls", "page": 3})
    assert len(last["results"]) == 5 and "showing 41–45" in last["text"]


def test_a_listing_page_past_the_end_says_so(archive):
    past = _text(archive, "search_archive", {"query": "", "section": "releases", "page": 2})
    assert past == ("Page 2 is past the end: 2 editions with release lines, 20 per page, "
                    "so the last page is 1.\n")
    one = _text(archive, "search_archive", {"query": "robot", "page": 4})
    assert one.startswith("Page 4 is past the end: 1 edition matches, 20 per page")


def test_a_multi_word_miss_counts_each_word_on_its_own(archive):
    """Every word is ANDed, and a model writes "EU AI Act enforcement news":
    the filler words missed, the topic was covered. The miss names which
    words exist so the retry is not a guess; no word is dropped silently."""
    sc = _answer(archive, "search_archive", {"query": "EU AI Act enforcement news"})
    assert sc["total"] == 0
    assert sc["text"] == (
        "No editions match 'EU AI Act enforcement news'.\n"
        "Every word must appear in the same edition, and no edition has them all. Editions "
        "with each word on its own: 'EU' 1, 'AI' 1, 'Act' 1, 'enforcement' 0, 'news' 0. "
        "Search again with the one to three most specific words.\n")
    # The retry it points at finds the story.
    assert _answer(archive, "search_archive", {"query": "EU AI Act"})["total"] == 1


def test_the_per_word_counts_stay_inside_the_section_and_dates_searched(archive):
    text = _text(archive, "search_archive", {"query": "Gemini \"general availability\"",
                                             "section": "releases", "from_date": "2026-09-29"})
    # (Quoted phrases parse first, so they lead the list.)
    assert ("Editions with each word on its own (in release lines since 2026-09-29): "
            "\"general availability\" 1, 'Gemini' 1.") in text
    assert "Widen the search" in text
    # "robot" is a story on the 29th, not a release line: 0 in this section.
    text = _text(archive, "search_archive", {"query": "robot Gemini", "section": "releases"})
    assert "'robot' 0, 'Gemini' 1." in text


def test_a_miss_on_words_the_archive_never_uses_does_not_advise_a_retry(archive):
    text = _text(archive, "search_archive", {"query": "zeppelin dirigible"})
    assert text == ("No editions match 'zeppelin dirigible'.\n"
                    "None of these words appears in any edition: 'zeppelin' 0, 'dirigible' 0.\n")
    # One word: nothing to break down, and the typo fix still shows.
    one = _text(archive, "search_archive", {"query": "humanod"})
    assert one == "No editions match 'humanod'.\nDid you mean: humanoid\n"


def test_per_word_counts_are_only_worked_out_on_a_reader_facing_miss(archive):
    async def corpus():
        async with db.session_scope() as s:
            return await archive_routes._search_corpus(s)
    docs = asyncio.run(corpus())
    miss = archive_search.search(docs, "EU enforcement")
    assert [(t.raw, n) for t, n in miss.term_counts] == [("EU", 1), ("enforcement", 0)]
    # Not on a hit, a one-word miss, or the internal calls that pass
    # suggest=False (the did-you-mean probe, the MCP Events topic filter).
    assert archive_search.search(docs, "EU guidance").term_counts == ()
    assert archive_search.search(docs, "enforcement").term_counts == ()
    assert archive_search.search(docs, "EU enforcement", suggest=False).term_counts == ()
