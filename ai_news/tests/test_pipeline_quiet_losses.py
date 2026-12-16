"""Quiet losses in the daily pipeline (the 2026-11-11 /improve pass).

Each test here pins a place where nothing crashed but the morning's draft got
weaker with no trace: a capped X read, a citation call that could only return
zeros, a fallback subject cut mid-clause, an editor-listed story dropped over
a mis-typed id, a share token that split one post into two, and a post-shaped
story row shipping its opening sentence as the headline.
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest

from ai_news import config
from ai_news.anomalies import drain_anomalies


# --- 1. the X per-account cap says when it dropped posts ---------------------


class _FakeXSource:
    """Minimal stand-in for the Source ORM row the X adapter reads."""

    def __init__(self, **config_kw):
        self.key = "x_foo"
        self.config = config_kw


def _x_timeline(monkeypatch, total: int) -> list[dict]:
    """Serve an account with ``total`` posts since the cursor, newest first,
    honouring ``max_results`` and paging like the real API. Returns the list
    of request params seen."""
    from ai_news.sources import x as x_mod

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    posts = [
        {"id": str(1_900_000_000_000_000_000 + (total - n)), "text": f"post {n}",
         "created_at": f"2026-11-10T{23 - n // 60:02d}:{59 - n % 60:02d}:00Z"}
        for n in range(total)
    ]
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append(params)
        start = int(params.get("pagination_token") or 0)
        end = start + int(params["max_results"])
        meta = {"next_token": str(end)} if end < total else {}
        return httpx.Response(200, json={"data": posts[start:end], "meta": meta})

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real(*args, **kwargs)

    monkeypatch.setattr(x_mod.httpx, "AsyncClient", factory)
    return seen


_SINCE = datetime(2026, 11, 10, tzinfo=timezone.utc)


async def test_x_cap_hit_with_more_pages_files_an_anomaly(monkeypatch, caplog):
    """More posts since the cursor than the cap: the oldest are not read and
    the cursor will pass them, so the reviewer is told which account."""
    from ai_news.sources.x import XAdapter

    monkeypatch.setattr(config, "X_MAX_TWEETS_PER_ACCOUNT", 50, raising=False)
    _x_timeline(monkeypatch, total=80)
    drain_anomalies()

    with caplog.at_level("WARNING", logger="ai_news.sources.x"):
        items = await XAdapter().fetch_new(
            _FakeXSource(handle="BusyAccount", user_id="1"), _SINCE
        )

    assert len(items) == 50
    notes = drain_anomalies()
    assert [(n["stage"], n["count"]) for n in notes] == [("x", 1)]
    assert "@BusyAccount" in notes[0]["message"]
    assert "50" in notes[0]["message"]
    assert any("BusyAccount" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("total", [50, 12, 0])
async def test_x_at_or_under_the_cap_files_nothing(monkeypatch, total):
    from ai_news.sources.x import XAdapter

    monkeypatch.setattr(config, "X_MAX_TWEETS_PER_ACCOUNT", 50, raising=False)
    _x_timeline(monkeypatch, total=total)
    drain_anomalies()

    items = await XAdapter().fetch_new(
        _FakeXSource(handle="QuietAccount", user_id="1"), _SINCE
    )

    assert len(items) == total
    assert drain_anomalies() == []


async def test_x_first_read_at_the_cap_files_nothing(monkeypatch):
    """With no cursor there is no window to lose posts from: the cap is the
    intended bound on a first read, and ~60 new accounts must not each file
    a note."""
    from ai_news.sources.x import XAdapter

    monkeypatch.setattr(config, "X_MAX_TWEETS_PER_ACCOUNT", 50, raising=False)
    _x_timeline(monkeypatch, total=80)
    drain_anomalies()

    items = await XAdapter().fetch_new(_FakeXSource(handle="New", user_id="1"), None)

    assert len(items) == 50
    assert drain_anomalies() == []


async def test_x_default_cap_is_one_full_page(monkeypatch):
    """The default reads one whole API page (100) in a single request."""
    from ai_news.sources.x import XAdapter

    assert config.X_MAX_TWEETS_PER_ACCOUNT == 100
    seen = _x_timeline(monkeypatch, total=80)
    drain_anomalies()

    items = await XAdapter().fetch_new(
        _FakeXSource(handle="BusyAccount", user_id="1"), _SINCE
    )

    assert len(items) == 80
    assert [p["max_results"] for p in seen] == ["100"]
    assert drain_anomalies() == []


# --- 2. no citation call for a paper too new to have any, and no stored 0 ----


def _paper(url: str):
    from ai_news.models import Item

    it = Item(url=url, title="t", categories={})
    it.engagement = None
    return it


def _enrich_on(monkeypatch, today, counts: dict[str, int]) -> list[list[str]]:
    """Turn enrichment on with a fixed clock and a fake S2 batch answering
    ``counts``; returns the list of batch calls (each a list of ids)."""
    from datetime import date

    from ai_news import enrich

    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", True)
    monkeypatch.setattr(enrich, "_utc_today", lambda: date(*today))
    calls: list[list[str]] = []

    async def fake_citations(client, arxiv_ids):
        calls.append(list(arxiv_ids))
        return {aid: counts[aid] for aid in arxiv_ids if aid in counts}

    monkeypatch.setattr(enrich, "_fetch_citations_batch", fake_citations)
    return calls


@pytest.mark.parametrize(
    "today, arxiv_id, too_new",
    [
        ((2026, 11, 11), "2611.01234", True),    # this month
        ((2026, 11, 11), "2610.01234", True),    # last month
        ((2026, 11, 11), "2609.01234", False),   # two months back: ask
        ((2027, 1, 3), "2612.00001", True),      # the previous month, over New Year
        ((2027, 1, 3), "2701.00001", True),
        ((2027, 1, 3), "2611.00001", False),
        ((2026, 11, 11), "1706.03762", False),   # a classic
        ((2026, 11, 11), "cs/0112017", False),   # legacy id: 2007 or older
    ],
)
def test_too_new_for_citations(today, arxiv_id, too_new):
    from datetime import date

    from ai_news import enrich

    assert enrich._too_new_for_citations(arxiv_id, date(*today)) is too_new


async def test_fresh_papers_make_no_citation_call_and_no_anomaly(monkeypatch):
    """The usual morning: every arXiv row is this month's. No request (it
    failed on 9 of 14 production mornings), no OPERATIONAL NOTES line, and no
    "citations 0" for the prompts."""
    from ai_news import enrich

    calls = _enrich_on(monkeypatch, (2026, 11, 11), {})
    drain_anomalies()

    async def boom(client, arxiv_ids):  # would file the "S2 batch failed" note
        calls.append(list(arxiv_ids))
        raise RuntimeError("429")

    monkeypatch.setattr(enrich, "_fetch_citations_batch", boom)
    fresh = [_paper("https://arxiv.org/abs/2611.01234"),
             _paper("https://arxiv.org/pdf/2610.09999v2")]

    assert await enrich.enrich_items(fresh) == 0
    assert calls == []
    assert drain_anomalies() == []
    assert all(p.engagement is None for p in fresh)


async def test_an_older_paper_is_still_asked_about_in_one_batch(monkeypatch):
    """An older tipped paper keeps the signal, and the one-batch-POST-per-run
    rule holds: the fresh paper beside it is simply not in the batch."""
    from ai_news import enrich

    calls = _enrich_on(
        monkeypatch, (2026, 11, 11), {"2501.00001": 412, "1706.03762": 150000}
    )
    old = _paper("https://arxiv.org/abs/2501.00001")
    classic = _paper("https://arxiv.org/pdf/1706.03762v7.pdf")
    fresh = _paper("https://arxiv.org/abs/2611.01234")

    assert await enrich.enrich_items([fresh, old, classic]) == 2
    assert calls == [["2501.00001", "1706.03762"]]
    assert old.engagement == {"citations": 412}
    assert classic.engagement == {"citations": 150000}
    assert fresh.engagement is None


async def test_a_zero_citation_count_is_never_stored(monkeypatch):
    from ai_news import enrich
    from ai_news.llm import prompts

    _enrich_on(monkeypatch, (2026, 11, 11), {"2607.02770": 0})
    paper = _paper("https://arxiv.org/abs/2607.02770")
    kept = _paper("https://arxiv.org/abs/2607.02771")
    kept.engagement = {"corroborated_by": ["hn"]}

    assert await enrich.enrich_items([paper, kept]) == 0
    assert paper.engagement is None
    assert kept.engagement == {"corroborated_by": ["hn"]}
    assert prompts._signals_line(paper.engagement) == ""


# --- 3. the fallback subject is built from whole headlines -------------------

_S1 = ("Anthropic's updated S-1 says its 'Autonomy 2' AI R&D capability "
       "threshold has been met")
_GEMINI = "Gemini 4 Carbon is now generally available"


def test_fallback_subject_keeps_the_lead_whole():
    """2026-11-10: this pair went to the reviewer as "Digest: Anthropic's
    updated S-1 says its, Gemini 4 Carbon is now"."""
    from ai_news.llm.provider import grounded_subject

    # The pair is over the budget, so the lead rides alone, in full.
    assert grounded_subject([_S1, _GEMINI, "Third"]) == f"Digest: {_S1}"


def test_fallback_subject_adds_the_second_only_when_the_pair_fits():
    from ai_news.llm.provider import _SUBJECT_BODY_MAX, grounded_subject

    assert grounded_subject([_GEMINI, "Meta open-sources Llama 5", "Third"]) == (
        f"Digest: {_GEMINI}, Meta open-sources Llama 5"
    )
    # One character over the budget: no second, and never half of one.
    second = "x" * (_SUBJECT_BODY_MAX - len(_GEMINI) - 2 + 1)
    assert grounded_subject([_GEMINI, second]) == f"Digest: {_GEMINI}"
    assert grounded_subject([_GEMINI, second[:-1]]) == f"Digest: {_GEMINI}, {second[:-1]}"


def test_fallback_subject_cuts_an_overlong_lead_at_a_clause():
    from ai_news.llm.provider import _SUBJECT_BODY_MAX, grounded_subject

    tweet = ("We're sharing new research demonstrating how AI agents can "
             "accelerate the science of stress-testing encryption. Guided by "
             "humans, our models uncovered a new class of attack")
    subject = grounded_subject([tweet, _GEMINI])
    # Every cut carries "…" (a cut that reads as the whole headline can state
    # what the headline did not), and the mark counts against the budget: the
    # first sentence is exactly 110 characters, so its last word gives way.
    assert subject == (
        "Digest: We're sharing new research demonstrating how AI agents can "
        "accelerate the science of stress-testing…"
    )
    assert len(subject) - len("Digest: ") <= _SUBJECT_BODY_MAX

    dashed = ("OpenAI ships a cheaper reasoning tier for government buyers — "
              "and with it a new set of procurement terms that agencies have "
              "asked for since the spring")
    assert grounded_subject([dashed]) == (
        "Digest: OpenAI ships a cheaper reasoning tier for government buyers…"
    )


def test_fallback_subject_word_cut_never_ends_on_a_function_word():
    from ai_news.llm.provider import (
        _FUNCTION_WORDS, _SUBJECT_BODY_MAX, grounded_subject,
    )

    # No clause boundary anywhere, and the word at the limit is "that the".
    long = ("Independent Assessment of AI R&D Acceleration at Anthropic in "
            "October 2026 shows that the measured uplift that the "
            "laboratory reports for its internal research agents has doubled")
    subject = grounded_subject([long])
    body = subject[len("Digest: "):]
    assert body.endswith("…") and len(body) <= _SUBJECT_BODY_MAX
    assert long.startswith(body[:-1])
    assert body[:-1].split()[-1].lower() not in _FUNCTION_WORDS
    assert body == ("Independent Assessment of AI R&D Acceleration at Anthropic "
                    "in October 2026 shows that the measured uplift…")


def test_fallback_subject_always_has_the_prefix_and_survives_odd_input():
    from ai_news.llm.provider import grounded_subject

    assert grounded_subject([]) == "Digest: today's AI developments"
    assert grounded_subject(["", "  "]) == "Digest: today's AI developments"
    assert grounded_subject(["", "Lead.", "Second", "Third"]) == "Digest: Lead, Second"
    unbroken = grounded_subject(["https://example.com/" + "a" * 300])
    assert unbroken.startswith("Digest: https://example.com/") and len(unbroken) <= 150


async def test_stub_assembly_subject_uses_whole_headlines():
    """The stub is also production's safety net for an unusable editor answer,
    so its subject must not be the five-word cut either."""
    from ai_news.llm.provider import AssembleCandidate, StubProvider

    cands = [
        AssembleCandidate(item_id="a", title=_S1, url="https://a.example/1",
                          summary="s", source_name="A", relevance_score=90,
                          relevance_reason="r"),
        AssembleCandidate(item_id="b", title=_GEMINI, url="https://b.example/2",
                          summary="s", source_name="B", relevance_score=80,
                          relevance_reason="r"),
    ]
    result = await StubProvider().assemble(cands, [], 3)
    assert result.subject == f"Digest: {_S1}"


# --- 4. assembly and revise resolve an editor-listed story by ONE rule -------

_POOL_ID = "11111111-1111-4111-8111-111111111111"
_OTHER_ID = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
_POOL_URL = "https://example.com/pool-story"
_OTHER_URL = "https://example.com/other-story"
_GARBLED = "11111111-1111-4111-8111-11111111111"      # one hex digit dropped
_MINTED = "f47ac10b-58cc-4372-a567-0e02b2c3d479"       # no pool id is near it


def _parse_assembly(entries, *, web=True, monkeypatch):
    """Run the real assembly parser; returns ([(item_id, url)], stats)."""
    from ai_news.llm.provider import AssembleCandidate, ClaudeProvider

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", web)
    cands = [AssembleCandidate(item_id=_POOL_ID, title="Pool story", url=_POOL_URL),
             AssembleCandidate(item_id=_OTHER_ID, title="Other story", url=_OTHER_URL)]
    stats: dict = {}
    items = ClaudeProvider.__new__(ClaudeProvider)._parse_assembled_items(
        {"items": [dict(e) for e in entries]}, cands, stats=stats)
    return [(i.item_id, i.url) for i in items], stats


def _parse_revise(entries, *, web=True, monkeypatch):
    """Run the real revise parser on the same rows; same return shape."""
    from ai_news.llm.provider import ReviseInput, _parse_revise_result

    data = ReviseInput(
        subject="Digest: x",
        current_items=[{"item_id": _POOL_ID, "title": "Pool story",
                        "url": _POOL_URL, "blurb": "b"}],
        candidates=[{"item_id": _OTHER_ID, "title": "Other story",
                     "url": _OTHER_URL, "summary": ""}],
        recent=[], feedback="f",
    )
    try:
        result = _parse_revise_result(
            {"subject": "Digest: x", "items": [dict(e) for e in entries]}, data)
    except ValueError:
        return [], {"lead_dropped": True}
    return ([(i.item_id, i.url) for i in result.items],
            {"lead_dropped": result.lead_dropped})


_BOTH = pytest.mark.parametrize("parse", [_parse_assembly, _parse_revise],
                                ids=["assembly", "revise"])


@_BOTH
def test_a_known_id_wins_even_beside_another_rows_url(parse, monkeypatch):
    drain_anomalies()
    kept, stats = parse([{"item_id": _POOL_ID, "url": _OTHER_URL, "blurb": "b"}],
                        monkeypatch=monkeypatch)
    assert kept == [(_POOL_ID, None)] and stats["lead_dropped"] is False
    assert drain_anomalies() == []


@_BOTH
@pytest.mark.parametrize("bad_id", [_GARBLED, _MINTED])
def test_an_unknown_id_beside_a_pool_url_resolves_to_that_row(parse, bad_id, monkeypatch):
    """2026-11-10: the editor's lead carried an id that does not exist; the
    assembly parser dropped it without reading its URL."""
    drain_anomalies()
    kept, stats = parse([{"item_id": bad_id, "url": _POOL_URL, "blurb": "b"}],
                        monkeypatch=monkeypatch)
    assert kept == [(_POOL_ID, None)] and stats["lead_dropped"] is False
    (note,) = drain_anomalies()
    assert "unknown item id" in note["message"] and "URL" in note["message"]
    assert bad_id not in note["message"]      # the model's id never reaches the ledger


@_BOTH
def test_an_idless_entry_with_a_pool_url_resolves_quietly(parse, monkeypatch):
    drain_anomalies()
    kept, _ = parse([{"item_id": None, "url": _POOL_URL + "?utm_source=x", "blurb": "b"}],
                    monkeypatch=monkeypatch)
    assert kept == [(_POOL_ID, None)]
    assert drain_anomalies() == []


@_BOTH
def test_a_garbled_id_without_a_url_is_repaired_to_the_one_id_it_copies(parse, monkeypatch):
    drain_anomalies()
    kept, stats = parse([{"item_id": _GARBLED, "blurb": "b"}], monkeypatch=monkeypatch)
    assert kept == [(_POOL_ID, None)] and stats["lead_dropped"] is False
    (note,) = drain_anomalies()
    assert "mis-typed" in note["message"]


@_BOTH
def test_an_unknown_id_with_a_new_real_url_is_an_addition(parse, monkeypatch):
    kept, stats = parse(
        [{"item_id": _MINTED, "url": "https://example.org/found",
          "title": "Found", "blurb": "b"}], monkeypatch=monkeypatch)
    assert kept == [(None, "https://example.org/found")]
    assert stats["lead_dropped"] is False


@_BOTH
@pytest.mark.parametrize("url", [None, "", "not a url", "javascript:alert(1)",
                                 "ftp://example.org/x"])
def test_an_unknown_id_without_a_real_url_is_still_dropped(parse, url, monkeypatch):
    """The never-an-unsourced-item invariant, in both parsers."""
    drain_anomalies()
    kept, stats = parse(
        [{"item_id": _MINTED, "url": url, "title": "Unsourced", "blurb": "b"},
         {"item_id": _OTHER_ID, "blurb": "b"}], monkeypatch=monkeypatch)
    assert kept == [(_OTHER_ID, None)] and stats["lead_dropped"] is True
    notes = drain_anomalies()
    assert [n["message"] for n in notes] == ["editor-listed story dropped: unknown item id"]


def test_short_ids_are_never_repaired():
    """The distance rule needs an id long enough for the margin to mean
    something: "ghost" beside a one-row pool is not a typo of "c0"."""
    from ai_news.llm.provider import _resolve_item_ref

    ref = _resolve_item_ref({"item_id": "c1"}, {"c0"}, {})
    assert ref.item_id is None and ref.unknown_id == "c1"
    # ...and a garble equally near two ids is ambiguous, so it is no repair.
    near_both = _POOL_ID[:-1] + "2"
    ref = _resolve_item_ref({"item_id": near_both}, {_POOL_ID, _POOL_ID[:-1] + "3"}, {})
    assert ref.item_id is None


# check-logs 2026-11-13. The revise editor listed two stories in a row as
# '9cee5f37-06d6-4cd2-b5ce-8a9d3dfd24ff' and 'caba3f39-06d6-4cd2-a5ce-8a9d3dfd24ff'.
# The second is one digit off its row (caba3f39-…-b5ce-…) and was repaired. The
# first opens with another story's first group and carries on with the second's
# last four: 6 edits from the only id it resembles, so it was dropped from the
# edition. The neighbour's id below is the real one; the first story's own id
# never reached the log, so its last four groups here are made up.
_NEIGHBOUR_ID = "caba3f39-06d6-4cd2-b5ce-8a9d3dfd24ff"
_NEIGHBOUR_ONE_OFF = "caba3f39-06d6-4cd2-a5ce-8a9d3dfd24ff"
_SPLICED = "9cee5f37-06d6-4cd2-b5ce-8a9d3dfd24ff"
_SPLICED_ROW = "9cee5f37-2b1d-4e6a-9c0f-5a7d3e1b8c42"


def test_an_id_that_runs_on_into_its_neighbours_is_the_row_it_starts_as():
    from ai_news.llm.provider import _drifted_from, _resolve_item_ref

    known = {_NEIGHBOUR_ID, _SPLICED_ROW, _OTHER_ID}
    assert _drifted_from(_SPLICED, known) == _SPLICED_ROW
    assert _drifted_from(_SPLICED.upper(), known) == _SPLICED_ROW
    ref = _resolve_item_ref({"item_id": _SPLICED, "blurb": "b"}, known, {})
    assert ref.item_id == _SPLICED_ROW and ref.unknown_id == _SPLICED
    assert "mis-typed" in ref.repaired
    # The neighbour's own near-copy still reads as the neighbour (distance first).
    assert _drifted_from(_NEIGHBOUR_ONE_OFF, known) == _NEIGHBOUR_ID

    # No known id starts that way: a stranger, dropped as before.
    assert _drifted_from(_SPLICED, {_NEIGHBOUR_ID, _OTHER_ID}) is None
    # Two known ids start that way: ambiguous, no repair.
    twin = "9cee5f37-77aa-4b0c-8d1e-0f9a8b7c6d5e"
    assert _drifted_from(_SPLICED, {_NEIGHBOUR_ID, _SPLICED_ROW, twin}) is None
    # Only a UUID's first group counts: a short or free-text id never repairs.
    assert _drifted_from("9cee5f37", {_SPLICED_ROW}) is None
    assert _drifted_from("story-about-chips", {"story-about-chip-controls"}) is None


@_BOTH
def test_both_stories_of_a_spliced_pair_are_kept(parse, monkeypatch):
    """The 2026-11-13 shape on our own two rows: the first entry opens as the
    other story and carries on as the pool story, the second is the pool
    story one digit off. Both ship, the note counts both, neither id is echoed."""
    spliced = _OTHER_ID[:9] + _POOL_ID[9:]
    one_off = _POOL_ID.replace("-8111-", "-9111-")
    drain_anomalies()
    kept, stats = parse([{"item_id": spliced, "blurb": "b"},
                         {"item_id": one_off, "blurb": "b"}], monkeypatch=monkeypatch)
    assert kept == [(_OTHER_ID, None), (_POOL_ID, None)]
    assert stats["lead_dropped"] is False
    (note,) = drain_anomalies()           # the ledger folds a repeated note
    assert "mis-typed" in note["message"] and note["count"] == 2
    assert spliced not in note["message"] and one_off not in note["message"]


@_BOTH
def test_an_id_that_only_starts_like_a_row_never_overrides_the_entrys_own_page(
        parse, monkeypatch):
    """#956 review. The start of an id is weaker evidence than a link: an
    editor that mints an id for a story it found may copy a real id's first
    group, and reading that as the row would print the new story's blurb under
    another story's headline and link. An entry with a real URL that is no
    row's stays what it was before the first-group rule: an addition by URL,
    under the caller's gates."""
    from ai_news.llm.provider import _resolve_item_ref

    minted = _OTHER_ID[:9] + _MINTED[9:]           # opens as a row, then its own
    found = "https://example.org/found"
    kept, stats = parse([{"item_id": minted, "url": found, "title": "Found", "blurb": "b"}],
                        monkeypatch=monkeypatch)
    assert kept == [(None, found)] and stats["lead_dropped"] is False

    known = {_POOL_ID, _OTHER_ID}
    by_url = {_POOL_URL: _POOL_ID, _OTHER_URL: _OTHER_ID}

    def row(item_id, url):
        return _resolve_item_ref({"item_id": item_id, "url": url}, known, by_url).item_id

    assert row(minted, found) is None
    # A URL that is no page at all says nothing, so the start still names the row...
    for junk in (None, "", "not a url", "javascript:alert(1)"):
        assert row(minted, junk) == _OTHER_ID
    # ...a row's own URL still wins outright (rule 2), and a near-copy of an id
    # (the distance rule) is that id whatever link sits beside it, as before.
    assert row(minted, _POOL_URL) == _POOL_ID
    assert row(_GARBLED, found) == _POOL_ID


def test_assembly_addition_gates_still_bind_an_unknown_id(monkeypatch):
    """An unknown id with a real new URL is an addition under assembly's
    EXISTING gates: nothing with the web check off, and the addition cap."""
    found = {"item_id": _MINTED, "url": "https://example.org/found", "blurb": "b"}

    drain_anomalies()
    kept, stats = _parse_assembly([found], web=False, monkeypatch=monkeypatch)
    assert kept == [] and stats == {"dropped": 1, "lead_dropped": True}
    assert [n["message"] for n in drain_anomalies()] == [
        "editor-listed story dropped: unknown item id"]

    monkeypatch.setattr(config, "ASSEMBLY_MAX_NEW_ITEMS", 1)
    second = {"item_id": None, "url": "https://example.org/second", "blurb": "b"}
    kept, stats = _parse_assembly([second, found], monkeypatch=monkeypatch)
    assert kept == [(None, "https://example.org/second")]
    assert stats["dropped"] == 1
    messages = [n["message"] for n in drain_anomalies()]
    assert messages == ["editor-listed story dropped: over the 1-addition cap"]


def test_assembly_notes_an_addition_that_came_in_under_an_unknown_id(monkeypatch):
    drain_anomalies()
    kept, _ = _parse_assembly(
        [{"item_id": _MINTED, "url": "https://example.org/found", "blurb": "b"}],
        monkeypatch=monkeypatch)
    assert kept == [(None, "https://example.org/found")]
    (note,) = drain_anomalies()
    assert note["stage"] == "assembly" and "editor-found" in note["message"]
    assert _MINTED not in note["message"]


def test_scoring_drift_repair_still_uses_the_shared_distance_rule():
    """_repair_drifted_ids now reads the rule through _drifted_from."""
    from ai_news.llm.provider import _repair_drifted_ids

    rows = [{"item_id": _GARBLED, "score": 50}, {"item_id": _OTHER_ID, "score": 10}]
    assert _repair_drifted_ids(rows, {_POOL_ID, _OTHER_ID}) == [(_GARBLED, _POOL_ID)]
    assert rows[0]["item_id"] == _POOL_ID


# --- 5. an X post link sheds its whole query (the app's ?a=<share token>) ----


@pytest.mark.parametrize(
    "url, clean",
    [
        # The 2026-11-10 card link, as shared from the X app.
        ("https://x.com/claudeai/status/2119899459761131615?a=DQEmlb5Vm53lFAJyA8A",
         "https://x.com/claudeai/status/2119899459761131615"),
        ("https://x.com/claudeai/status/2119899459761131615?a=tok&s=20&t=abc",
         "https://x.com/claudeai/status/2119899459761131615"),
        ("https://twitter.com/foo/status/123?ref_src=twsrc%5Etfw",
         "https://twitter.com/foo/status/123"),
        ("https://www.x.com/foo/status/123/?whatever=1#frag",
         "https://www.x.com/foo/status/123/#frag"),
        # Nothing to strip: byte-identical.
        ("https://x.com/foo/status/123", "https://x.com/foo/status/123"),
        # Not a post page: the listed-keys rule still applies, nothing more.
        ("https://x.com/search?q=ai&s=20", "https://x.com/search?q=ai"),
        # A post's photo page is the post's page (x.parse_status_url reads
        # it as the post), so it sheds its query too.
        ("https://x.com/foo/status/123/photo/1?a=tok",
         "https://x.com/foo/status/123/photo/1"),
        # Another host with the same path shape keeps its query.
        ("https://example.com/foo/status/123?a=tok",
         "https://example.com/foo/status/123?a=tok"),
    ],
)
def test_x_status_urls_shed_their_whole_query(url, clean):
    from ai_news.sources.base import strip_tracking_params

    assert strip_tracking_params(url) == clean


def test_a_shared_x_link_and_its_clean_form_are_one_page():
    """One post, one coverage key — also for the nine links stored with
    their ?a= before the fix, since coverage_key strips as it reads."""
    from ai_news.pipeline.assemble import coverage_key

    shared = "https://x.com/claudeai/status/2119899459761131615?a=DQEmlb5Vm53lFAJyA8A"
    clean = "https://x.com/claudeai/status/2119899459761131615"
    assert coverage_key(shared) == coverage_key(clean)


# --- 6. a post-shaped story row gets its headline from the editor ------------

_TWEET_URL = "https://x.com/GoogleDeepMind/status/2119000000000000001"
_TWEET_OPENING = (
    "We're sharing new research demonstrating how AI agents can accelerate "
    "the science of stress-testing encryption. Guided by humans, our models "
    "uncovered a new class of attack"
)
_LW_TAKE_URL = ("https://www.lesswrong.com/posts/abc123/someones-shortform"
                "?commentId=Qr5tKx9aBcDeFgHiJ")


def _row(url, title, **kw):
    from ai_news.models import Item, ItemStatus

    return Item(url=url, title=title, status=ItemStatus.SCORED, categories={}, **kw)


@pytest.mark.parametrize(
    "url, title, summary, expected",
    [
        # A post is titled by the opening of its own text (the adapters'
        # convention), which is what makes it headline-less: the test is the
        # title, not the URL's shape alone (tests/test_pipeline_review_fixes.py
        # has the rows with a real headline on a post URL).
        (_TWEET_URL, _TWEET_OPENING, _TWEET_OPENING, True),   # an X status post
        (_LW_TAKE_URL, "I think the standard story is…",      # an LW take
         "I think the standard story is wrong.", True),
        ("https://paywalled.example/s", "https://paywalled.example/s", None, True),
        ("https://www.anthropic.com/news/x", "A real publication headline", None, False),
        ("https://www.lesswrong.com/posts/abc123/a-real-post", "A post title", None, False),
        ("https://x.com/GoogleDeepMind", "A profile, not a post", None, False),
    ],
)
def test_needs_headline(url, title, summary, expected):
    from ai_news.pipeline.assemble import needs_headline

    assert needs_headline(_row(url, title, summary=summary)) is expected


def test_a_flagged_article_keeps_its_own_headline():
    """The quick_take flag is a routing hint: a flagged article has a real
    headline, so it is not editor-titleable."""
    from ai_news.pipeline.assemble import _is_quick_take_shaped, needs_headline

    art = _row("https://example.com/essay", "An essay's own title", quick_take=True)
    assert _is_quick_take_shaped(art) and not needs_headline(art)


def test_assembly_prompt_shows_a_post_as_headline_unknown():
    """The editor sees the post marker in place of the opening words, and the
    system prompt's 'title reads "unknown"' rule covers both kinds of row."""
    from ai_news.llm import prompts

    cands = [
        {"item_id": "p", "title": _TWEET_OPENING, "url": _TWEET_URL,
         "summary": _TWEET_OPENING + " on lattice schemes.", "url_titled": True},
        {"item_id": "u", "title": "https://paywalled.example/s",
         "url": "https://paywalled.example/s", "url_titled": True},
        {"item_id": "r", "title": "A real publication headline",
         "url": "https://www.anthropic.com/news/x"},
    ]
    out = prompts.format_assembly_user_prompt(cands, [], 3)
    assert f"title: {prompts.POST_TITLED_MARKER}" in out
    assert f"title: {prompts.URL_TITLED_MARKER}" in out
    assert "title: <external_content>A real publication headline</external_content>" in out
    # The post's words still reach the editor, in the summary.
    assert "stress-testing encryption" in out.split("summary:")[1]
    for marker in (prompts.POST_TITLED_MARKER, prompts.URL_TITLED_MARKER):
        assert marker.startswith("(unknown — ")
    addendum = prompts.ASSEMBLY_EDITOR_SEARCH_ADDENDUM
    assert 'whose title reads "unknown"' in addendum
    assert "For a post, which has no headline of its own" in addendum


def test_revise_prompt_marker_is_unchanged_for_url_titled_rows():
    from ai_news.llm import prompts

    entry = {"title": "https://p.example/x", "url": "https://p.example/x",
             "url_titled": True}
    assert prompts._title_field(entry) == prompts.URL_TITLED_MARKER
    assert prompts._title_field({**entry, "title": ""}) == prompts.URL_TITLED_MARKER


async def test_assembly_takes_the_editors_headline_for_a_post_never_for_an_article(session):
    """2026-11-08: the lead shipped under 195 characters of first-person
    tweet text. A post row now takes the editor's headline; a publication's
    own headline still cannot be replaced at assembly."""
    from sqlalchemy import select

    from ai_news.llm.provider import AssembledItem, AssembleResult, StubProvider
    from ai_news.models import Item
    from ai_news.pipeline.assemble import assemble_issue

    session.add(_row(_TWEET_URL, _TWEET_OPENING, relevance_score=95,
                     summary=_TWEET_OPENING))
    session.add(_row(_LW_TAKE_URL, "I think the standard story is…",
                     relevance_score=85, summary="I think the standard story is wrong."))
    session.add(_row("http://x/a", "Real headline", relevance_score=80))
    await session.flush()
    headline = "Google DeepMind: AI agents found a new class of attack on lattice encryption"

    class _TitlingProvider(StubProvider):
        async def assemble(self, candidates, recent, target, trend_context=None, **kwargs):
            by_url = {c.url: c for c in candidates}
            assert by_url[_TWEET_URL].url_titled and by_url[_LW_TAKE_URL].url_titled
            assert not by_url["http://x/a"].url_titled
            return AssembleResult(subject="Digest: a, b", items=[
                AssembledItem(item_id=by_url[_TWEET_URL].item_id, blurb="a", title=headline),
                # No title supplied: the stored opening stays (nothing invented).
                AssembledItem(item_id=by_url[_LW_TAKE_URL].item_id, blurb="b"),
                AssembledItem(item_id=by_url["http://x/a"].item_id, blurb="c",
                              title="Model tries to retitle"),
            ])

    issue = await assemble_issue(session, provider=_TitlingProvider())
    assert issue.item_count == 3
    titles = {it.url: it.title for it in
              (await session.execute(select(Item).where(Item.issue_id == issue.id))).scalars()}
    assert titles == {_TWEET_URL: headline,
                      _LW_TAKE_URL: "I think the standard story is…",
                      "http://x/a": "Real headline"}
