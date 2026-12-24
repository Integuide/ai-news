"""Tests for the LLM layer — stub scoring/assembly, JSON helpers, factory."""

import pytest

from ai_news.llm.provider import (
    AssembleCandidate,
    ClaudeProvider,
    ReviseInput,
    ScoreInput,
    StubProvider,
    _coerce_categories,
    _extract_json,
    _parse_iso_dt,
    _parse_revise_result,
    _response_diagnostics,
    _strip_search_markup,
    get_provider,
    reset_provider,
)


def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == {"a": 1}
    assert _extract_json("[1, 2, 3]") == [1, 2, 3]


def test_extract_json_keeps_only_text_the_database_takes():
    said = r'Done: {"a\u0000": ["x\u0000y", {"b": "half \ud800 pair", "n": 1}], "c": "\ud83d\ude42 \\u0000"} ok'
    assert _extract_json(said) == {"a": ["xy", {"b": "half  pair", "n": 1}], "c": "🙂 \\u0000"}


def test_extract_json_with_fences_and_prose():
    assert _extract_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert _extract_json('Here you go: [{"x":1}] cheers') == [{"x": 1}]


def test_extract_json_object_with_inner_array_after_prose():
    """An object containing an "items": [...] array, preceded by prose (as
    web_search/tool-using responses emit), must extract the OBJECT — not the
    inner array. Regression for the assemble/revise "outermost span" fix."""
    text = (
        'Based on my search, here is the revised digest:\n'
        '{"subject": "S", "intro": "i", '
        '"items": [{"item_id": "1", "blurb": "b"}], "note": ""}'
    )
    parsed = _extract_json(text)
    assert isinstance(parsed, dict)
    assert parsed["subject"] == "S"
    assert [it["item_id"] for it in parsed["items"]] == ["1"]


def test_extract_json_failure():
    with pytest.raises(ValueError, match="no bracketed span at all"):
        _extract_json("no json at all")
    for deep in (2_000, 20_000):
        with pytest.raises(ValueError):
            _extract_json("[" * deep + "]" * deep)


def test_extract_json_failure_names_the_span_and_the_decode_error():
    """A response that LOOKS like it carries an object but doesn't parse must
    say why (2026-09-17: an assembly answer ending in a fenced object was sent
    back for a re-emit and the journal couldn't say what was wrong with it)."""
    with pytest.raises(ValueError) as info:
        _extract_json('Notes first {"a": 1, "b": } and then more prose')
    msg = str(info.value)
    assert "{…} span opening at char 12" in msg
    assert "Expecting value" in msg


def test_extract_json_takes_the_final_value_after_a_draft_or_a_prose_brace():
    """First ``{`` to last ``}`` spans a draft AND the final answer, so the
    reply failed although the answer was there (the reader the Sonnet 5.5
    prompting guide warns against). The last complete top-level value wins."""
    draft_then_final = (
        'A first pass:\n{"subject": "draft", "items": []}\n\n'
        'On reflection, the final answer:\n'
        '```json\n{"subject": "final", "items": [{"item_id": "1"}]}\n```'
    )
    assert _extract_json(draft_then_final)["subject"] == "final"
    # An earlier brace in the prose (the 2026-09-17 shape).
    assert _extract_json('I weighed {min}/{max} first.\n{"a": 2}') == {"a": 2}
    # A broken draft does not block a good final answer.
    assert _extract_json('Draft {"a": 1,}\nFinal:\n[{"id": "x"}]') == [{"id": "x"}]


def test_extract_json_returns_the_object_not_its_one_inner_array():
    """Reviewer finding, #935: when a brace in the prose breaks the {…} span
    and the answer holds exactly ONE array, the older […] span parses, as the
    object's inner list, and the last-value read was never reached. A caller
    that says it wants an object now gets the object. (The earlier tests
    missed it: they used an object with no array, or with two.)"""
    inner = [{"item_id": "1"}, {"item_id": "2"}]
    prose_brace = (
        'I weighed {min}/{max} first.\n'
        '{"subject": "S", "items": [{"item_id": "1"}, {"item_id": "2"}]}'
    )
    assert _extract_json(prose_brace, want=dict) == {"subject": "S", "items": inner}
    # An array-free draft, then prose, then the final object with one array.
    draft_then_final = (
        '{"subject": "draft"}\n\nOn reflection:\n'
        '{"subject": "S", "items": [{"item_id": "1"}, {"item_id": "2"}]}'
    )
    assert _extract_json(draft_then_final, want=dict)["subject"] == "S"
    # explain_swing's shape: {"reason", "sources": […]}.
    swing = 'Checked {both} feeds.\n{"reason": "r", "sources": [{"url": "https://a.example"}]}'
    assert _extract_json(swing, want=dict)["reason"] == "r"
    # Unchanged without ``want`` (scoring and the scout take either container
    # and unwrap the list themselves): the inner list, as before this branch.
    assert _extract_json(prose_brace) == inner


def test_extract_json_want_keeps_the_callers_type_error_when_nothing_fits():
    """``want`` never invents an answer: when no read yields the wanted
    container the first parsed value comes back, so the caller raises its
    usual "not a JSON object / array"; and a whole-text parse is final."""
    assert _extract_json('Findings: [1, 2]', want=dict) == [1, 2]
    assert _extract_json('[{"subject": "S"}]', want=dict) == [{"subject": "S"}]
    # A reply that gave the wanted container before parses identically.
    wrapped = 'Here it is: {"subject": "S", "items": [{"item_id": "1"}]} done'
    assert _extract_json(wrapped, want=dict) == _extract_json(wrapped)


def test_extract_json_returns_the_array_not_its_one_inner_row():
    """The mirror for the array callers (tips, roundups, author contacts): a
    bracket in the prose breaks the […] span, and the {…} span then parses as
    the array's single row."""
    text = 'I checked [a] first.\n[{"url": "https://a.example", "title": "T"}]'
    assert _extract_json(text) == {"url": "https://a.example", "title": "T"}  # as before
    assert _extract_json(text, want=list) == [{"url": "https://a.example", "title": "T"}]


async def test_tool_loop_takes_a_one_array_object_after_a_prose_brace_without_a_re_ask():
    """End to end: the 2026-09-17 shape used to cost a re-emit, because the
    loop's own check read the inner list and called it "not an object"."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    answer = _sync_msg(
        'I weighed {min}/{max} first.\n'
        '{"subject": "Digest: x", "items": [{"item_id": "1", "blurb": "b"}]}'
    )
    answer.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(return_value=answer)
    resp = await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "hi"}], max_turns=4,
        expect_json_object=True,
    )
    assert resp is answer
    prov._create_checked.assert_awaited_once()


def test_extract_json_never_returns_a_fragment_of_a_broken_answer():
    """The last-value read must not ship an inner row as the whole reply: for
    a broken or cut-off answer it finds nothing, so the caller's re-emit /
    degrade path runs as before."""
    from ai_news.llm.provider import _last_json_value

    broken = '{"items": [{"id": "a"}, {"id": "b"}], "subject": "bad "quote" here"}'
    cut_mid_row = '[{"id": "a"}, {"id": "b"}, {"id": "c", "sc'
    cut_after_row = 'Scores:\n[{"id": "a"}, {"id": "b"}'
    cut_object = '{"items": [{"id": "a"}], "subject": "trunc'
    final_then_braces = '{"a": 2}\nNote: {see above}'
    # A stray closer in the prose must not cancel the unclosed "[" after it.
    stray_closer_then_cut = 'See item 3] for context.\n[{"id": "a"}, {"id": "b"}'
    # Closers inside a string are text: they must not cancel the open "{".
    closers_in_a_string = '{"items": [{"id": "a"}], "note": "]] ok", "more": {"id": "b"}'
    # A complete draft must not win when the final answer after it is cut off.
    draft_then_cut_final = '{"subject": "draft"}\n\nFinal answer:\n{"subject": "fin'
    for text in (broken, cut_mid_row, cut_after_row, cut_object, final_then_braces,
                 stray_closer_then_cut, closers_in_a_string, draft_then_cut_final):
        assert _last_json_value(text) is None, text
    # Where the older span reads find nothing either, the reply still fails.
    for text in (cut_mid_row, cut_after_row, final_then_braces):
        with pytest.raises(ValueError):
            _extract_json(text)


def test_last_json_value_refuses_rows_with_no_enclosing_array():
    """Reviewer finding, #935: rows written one per line (or comma-separated)
    with no array around them returned the LAST ROW. Values separated only by
    spaces, line breaks or commas are a run of records, not a draft and a
    final; the reply fails as it did before this branch."""
    from ai_news.llm.provider import _last_json_value, _score_rows

    per_line = '{"item_id": "a", "score": 5}\n{"item_id": "b", "score": 7}'
    with_commas = '{"item_id": "a", "score": 5},\n{"item_id": "b", "score": 7}'
    # A row with exactly one list field is what _score_rows would unwrap as
    # the row list.
    one_list_field = (
        '{"item_id": "a", "relevance_score": 5, "tags": ["x"]}\n'
        '{"item_id": "b", "relevance_score": 7, "tags": ["y", "z"]}'
    )
    for text in (per_line, with_commas, one_list_field):
        assert _last_json_value(text) is None, text
        with pytest.raises(ValueError):
            _extract_json(text)
        with pytest.raises(ValueError):
            _score_rows(text)
    # A draft and a final with prose between them are still told apart.
    assert _last_json_value('{"subject": "draft"}\nFinal:\n{"subject": "final"}') == {
        "subject": "final"}


def test_last_json_value_refuses_anything_after_a_broken_answer():
    """Reviewer finding, #935: two rarer shapes. An unescaped quote exposes
    closers inside a string, the depth count reads 0, and a row after it came
    back as the answer; and a remark after a broken answer supplied an empty
    list, which an array caller (tips) would take in place of its fallback."""
    from ai_news.llm.provider import _last_json_value

    exposed_closers = '[{"blurb": "he said "no]]" ok", "id": "a"}, {"id": "b"}'
    remark = (
        '[{"submission_id": "1", "url": "https://a.example", "title": "bad "q" t"}]\n'
        'Note: I left "quick_takes" as [] today.'
    )
    remark_with_values = (
        '{"subject": "bad "q" x", "items": [1]}\nNote: I set the tags to ["a"] today.'
    )
    for text in (exposed_closers, remark, remark_with_values):
        assert _last_json_value(text) is None, text
    for text in (exposed_closers, remark):
        with pytest.raises(ValueError):
            _extract_json(text, want=list)


def test_last_json_value_each_guard_holds_on_its_own():
    """Reviewer finding, #935: the tail guard had no test, so removing it
    left the suite green. One reply per guard that ONLY that guard refuses:
    removing any one of them now turns this test red (checked by mutation)."""
    from ai_news.llm.provider import _last_json_value

    only = {
        # an empty container is a remark, not an answer
        "empty value": 'I left it as [] today.',
        # a JSON-looking structure failed to decode before the value
        "broken structure before it": (
            '{"subject": "bad "q" x", "items": [1]}\nNote: I set the tags to ["a"] today.'),
        # an unclosed bracket in the prose before it
        "unclosed bracket before it": 'Compare (set {x and then\nthe list [{"id": "a"}]',
        # it follows a comma, an opener, or a key's colon
        "member after a comma": 'Earlier rows omitted, {"id": "b"}',
        "member after a key": '"more": {"id": "b"}',
        # only whitespace separates it from the value before it
        "run of records": '{"item_id": "a"}\n{"item_id": "b"}',
        # something bracket-like follows it
        "bracket after it": '{"a": 2}\nNote: {see above}',
        # a comma follows it: the list goes on
        "comma after it": 'Rows so far: {"id": "a"}, with more to follow',
    }
    for guard, text in only.items():
        assert _last_json_value(text) is None, guard
    # ... and the plain cases still answer.
    assert _last_json_value('Rows so far: {"id": "a"} and that is all') == {"id": "a"}
    assert _last_json_value('The answer: {"id": "b"}') == {"id": "b"}


def test_a_reply_cut_off_at_max_tokens_is_a_problem_even_when_it_parses():
    from types import SimpleNamespace

    from ai_news.llm.provider import _json_object_problem

    def resp(stop):
        return SimpleNamespace(
            stop_reason=stop,
            content=[SimpleNamespace(type="text", text='{"subject": "S"}')],
        )

    assert _json_object_problem(resp("end_turn")) is None
    assert "max_tokens" in _json_object_problem(resp("max_tokens"))


# Every stop that is not an answer, one the API has not invented yet included.
@pytest.mark.parametrize("stop", [
    "max_tokens", "model_context_window_exceeded", "schema_enforcement_failed",
    "pause_turn", "a_reason_from_next_year"])
def test_only_a_finished_reply_is_read_as_the_answer(stop):
    """The text here is complete, valid JSON. Reading on by default is what
    let a new stop reason through: until 2026-12-22 only ``max_tokens`` was
    checked, and Opus 5.6 and Sonnet 5.6 added ``schema_enforcement_failed``."""
    from types import SimpleNamespace

    from ai_news.llm.provider import _json_object_problem, _reply_text

    def resp(stop):
        return SimpleNamespace(
            stop_reason=stop,
            content=[SimpleNamespace(type="text", text='{"subject": "S"}')])

    assert stop in _json_object_problem(resp(stop))
    with pytest.raises(RuntimeError, match=f"stopped at {stop}"):
        _reply_text(resp(stop), "a call")
    for finished in ("end_turn", "stop_sequence", "tool_use"):
        assert _json_object_problem(resp(finished)) is None
        assert _reply_text(resp(finished), "a call") == '{"subject": "S"}'


def test_json_object_problem_reports_shape_and_parse_failures():
    from types import SimpleNamespace

    from ai_news.llm.provider import _json_object_problem

    def _resp(text):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])

    assert _json_object_problem(_resp('done. {"a": 1}')) is None
    assert _json_object_problem(_resp("[1, 2]")) == "the JSON parsed as a list, not an object"
    problem = _json_object_problem(_resp('prose {"a": } prose'))
    assert problem and "span opening at char" in problem and "Expecting value" in problem


def test_parse_score_group_unwraps_prose_wrapped_object():
    """A scoring reply shaped as prose + {"items": [...]} now extracts as the
    OBJECT (the outermost-span rule above) — the parser must unwrap its lone
    list value instead of iterating dict keys, which left the group unscored."""
    p = ClaudeProvider.__new__(ClaudeProvider)  # parse helper needs no client
    group = [ScoreInput(item_id="a", title="t", url="u", summary="", source_name="s")]
    text = (
        "Here are the scores you asked for:\n"
        '{"items": [{"item_id": "a", "relevance_score": 70, '
        '"relevance_reason": "r", "categories": {}}]}\nDone.'
    )
    results = p._parse_score_group(group, text)
    assert len(results) == 1
    assert results[0].relevance_score == 70
    assert results[0].relevance_reason == "r"
    # Any single list-typed value is unwrapped, not just the "items" key.
    other_key = 'Sure: {"scores": [{"item_id": "a", "relevance_score": 55}]}'
    assert p._parse_score_group(group, other_key)[0].relevance_score == 55
    # An object with no list value is still a group-level failure (retry).
    assert p._parse_score_group(group, '{"item_id": "a", "relevance_score": 9}') == []


def test_ensure_digest_prefix():
    from ai_news.llm.provider import _ensure_digest_prefix
    # adds the prefix when missing
    assert _ensure_digest_prefix("DeepMind gains, UK-US pact") == "Digest: DeepMind gains, UK-US pact"
    # idempotent / case- and space-insensitive
    assert _ensure_digest_prefix("Digest: foo, bar") == "Digest: foo, bar"
    assert _ensure_digest_prefix("digest:foo") == "digest:foo"
    assert _ensure_digest_prefix("Digest : foo") == "Digest : foo"
    # empty → a sensible default, still prefixed
    assert _ensure_digest_prefix("").startswith("Digest: ")
    assert _ensure_digest_prefix(None).startswith("Digest: ")


def test_strip_search_markup_removes_citation_tags():
    """web_search citation tags must not leak into a plain-text blurb."""
    raw = 'A lab agreed to <cite index="6-3,6-4">pre-deployment evals</cite>.'
    assert _strip_search_markup(raw) == "A lab agreed to pre-deployment evals."
    assert _strip_search_markup(None) == ""
    assert _strip_search_markup("no tags here") == "no tags here"
    assert _strip_search_markup("no\0 tags\ud800 here") == "no tags here"  # as the database takes it


def test_parse_revise_result_strips_citations_from_blurbs():
    """A reviewer-added item's blurb/title keep the claim text, drop <cite> tags."""
    data = ReviseInput(subject="S", current_items=[], candidates=[], recent=[], feedback="f")
    parsed = {
        "subject": "S", "intro": "i", "note": "",
        "items": [{
            "item_id": None,
            "title": '<cite index="1-1">Lab signs safety commitment</cite>',
            "url": "https://example.org/x",
            "summary": "ok",
            "blurb": 'It agreed to <cite index="2-2">pre-deployment evals</cite>.',
        }],
    }
    result = _parse_revise_result(parsed, data)
    assert len(result.items) == 1
    assert "<cite" not in result.items[0].blurb
    assert result.items[0].blurb == "It agreed to pre-deployment evals."
    assert result.items[0].title == "Lab signs safety commitment"


def test_parse_revise_result_recommended_is_tristate():
    """Explicit true/false set the flag; an omitted field is None so the apply
    step preserves the item's current recommendation rather than clearing it."""
    data = ReviseInput(
        subject="S",
        current_items=[{"item_id": "1"}, {"item_id": "2"}, {"item_id": "3"}],
        candidates=[], recent=[], feedback="f",
    )
    parsed = {"subject": "S", "intro": "i", "note": "", "items": [
        {"item_id": "1", "blurb": "x", "recommended": True},
        {"item_id": "2", "blurb": "y", "recommended": False},
        {"item_id": "3", "blurb": "z"},  # field omitted
    ]}
    result = _parse_revise_result(parsed, data)
    rec = {it.item_id: it.recommended for it in result.items}
    assert rec["1"] is True
    assert rec["2"] is False
    assert rec["3"] is None  # preserve current


def test_parse_revise_result_ignores_lighter_side_field():
    """The Lighter Side was dropped 2026-08-08: a model that still emits the
    old "lighter_side" patch field must be ignored, not crash the parse."""
    data = ReviseInput(
        subject="S",
        current_items=[{"item_id": "1"}], candidates=[{"item_id": "news"}],
        recent=[], feedback="f",
    )
    base = {"subject": "S", "note": "",
            "items": [{"item_id": "1", "blurb": "x"}],
            "lighter_side": {"item_id": "news", "blurb": "b"}}
    result = _parse_revise_result(base, data)
    assert not hasattr(result, "lighter_side")
    assert [it.item_id for it in result.items] == ["1"]


def test_parse_revise_result_vibes_is_tristate():
    """The optional vibes patch: omitted/null/malformed → None (ship the
    column verbatim); {"drop": true} → drop; {"text": ...} → replace
    (markup-stripped, inline links split into spans by the column's own
    parser); an empty replacement is no opinion, so a careless {"text": ""}
    can't silently blank the column."""
    data = ReviseInput(
        subject="S", current_items=[{"item_id": "1"}],
        candidates=[], recent=[], feedback="f",
        vibes="Old reflection on the old lead.",
    )
    base = {"subject": "S", "intro": "i", "note": "",
            "items": [{"item_id": "1", "blurb": "x"}]}

    assert _parse_revise_result(base, data).vibes is None  # omitted
    assert _parse_revise_result({**base, "vibes": None}, data).vibes is None
    assert _parse_revise_result({**base, "vibes": "bare string"}, data).vibes is None
    assert _parse_revise_result(
        {**base, "vibes": {"drop": True}}, data
    ).vibes == {"drop": True}
    got = _parse_revise_result(
        {**base, "vibes": {"text": 'New take on the <cite index="1-1">new lead</cite>.'}},
        data,
    ).vibes
    assert got == {"text": "New take on the new lead.", "spans": None}
    linked = _parse_revise_result(
        {**base, "vibes": {"text": "See [the report](https://r.example/x).\n\nMore."}},
        data,
    ).vibes
    assert linked["text"] == "See the report.\n\nMore."
    assert linked["spans"] == [
        [{"t": "See "}, {"t": "the report", "u": "https://r.example/x"}, {"t": "."}],
        [{"t": "More."}],
    ]
    # Empty or non-string text (a malformed model reply) is no opinion — never
    # a blanked column, never a TypeError mid-parse.
    for empty in ("", "   ", None, 42, ["a", "list"], {"nested": "dict"}):
        assert _parse_revise_result(
            {**base, "vibes": {"text": empty}}, data
        ).vibes is None


def test_parse_iso_dt_variants():
    from datetime import datetime, timezone

    # Trailing Z, full datetime, and bare date all become tz-aware UTC.
    assert _parse_iso_dt("2026-06-08T12:00:00Z") == datetime(2026, 6, 8, 12, tzinfo=timezone.utc)
    assert _parse_iso_dt("2026-06-08") == datetime(2026, 6, 8, tzinfo=timezone.utc)
    # A naive datetime is assumed UTC; date-with-trailing-junk takes the leading date.
    assert _parse_iso_dt("2026-06-08T12:00:00") == datetime(2026, 6, 8, 12, tzinfo=timezone.utc)
    assert _parse_iso_dt("2026-06-08 (approx)") == datetime(2026, 6, 8, tzinfo=timezone.utc)
    # Unparseable / empty / non-string -> None (kept as undated downstream).
    assert _parse_iso_dt("2 days ago") is None
    assert _parse_iso_dt("") is None
    assert _parse_iso_dt(None) is None
    assert _parse_iso_dt(20260608) is None


def test_format_web_search_user_prompt_includes_window():
    from datetime import datetime, timezone

    from ai_news.llm import prompts

    since = datetime(2026, 6, 5, tzinfo=timezone.utc)
    p = prompts.format_web_search_user_prompt("frontier models", since, 15)
    assert "frontier models" in p
    assert "2026-06-05" in p            # recency window stated for the model
    assert "15 most relevant" in p      # the item cap is wired through
    assert '"published"' in p           # asks for a parseable date field
    # No window line when since is None (e.g. a first run with no cursor).
    assert "on or after" not in prompts.format_web_search_user_prompt("x", None, 8)


async def test_claude_search_web_parses_filters_and_dates(monkeypatch):
    """search_web returns sanitised {title,url,summary,published_at} dicts: bad
    rows and non-http urls are dropped and the ISO ``published`` is coerced to a
    datetime so the adapter can date-filter it."""
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '[{"title": "Real", "url": "https://r", "summary": "s", "published": "2026-06-08"},'
        ' {"title": "no-scheme", "url": "ftp://x", "summary": "s"},'   # dropped: not http(s)
        ' {"title": "", "url": "https://empty"},'                       # dropped: empty title
        ' "not-a-dict",'                                                # dropped
        ' {"title": "NumSum", "url": "https://n", "summary": 123},'     # summary coerced to str
        ' {"title": "Undated", "url": "https://u", "published": "soon"}]'  # bad date -> None
    ))

    results = await prov.search_web("anything", since=datetime(2026, 6, 1, tzinfo=timezone.utc))
    assert [r["url"] for r in results] == ["https://r", "https://n", "https://u"]
    assert results[0]["published_at"] == datetime(2026, 6, 8, tzinfo=timezone.utc)
    assert results[1]["summary"] == "123"   # non-str summary coerced, not passed through
    assert results[2]["published_at"] is None


async def test_claude_search_web_swallows_errors(monkeypatch):
    """A failing search must return [] (never break the daily run), not raise."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=RuntimeError("boom"))
    assert await prov.search_web("q", since=None) == []


async def test_claude_search_web_zero_max_uses_skips_entirely(monkeypatch):
    """An explicit max_uses=0 means 'no search' — falsy-zero must not fall
    through to the full default budget (or to max(1, ...) → one paid search)."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock()
    assert await prov.search_web("q", since=None, max_uses=0) == []
    prov.client.messages.create.assert_not_called()


async def test_claude_search_web_does_not_cap_before_filtering(monkeypatch):
    """The provider must NOT truncate — the cap lives in the adapter, AFTER the
    since-filter, so capping here would risk starving fresh items behind stale
    ones. The provider returns every valid row (max_tokens bounds the model)."""
    import json as _json
    from unittest.mock import AsyncMock

    flood = [{"title": f"t{i}", "url": f"https://x/{i}"} for i in range(10)]
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(_json.dumps(flood)))

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == [f"https://x/{i}" for i in range(10)]


async def test_claude_search_web_repairs_prose_response():
    """A search turn that ends in prose (no JSON) gets ONE re-emit continuation
    — same conversation, tool_choice none, container threaded (the 20260209
    search tool runs code execution; a container-less replay 400s) — instead of
    silently zeroing that source's day (4-8 scout calls/day did through
    2026-07)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prose = NS(content=[NS(type="text", text="I searched; here is what I found.")],
               container=NS(id="cont_scout"))
    fixed = _sync_msg('[{"title": "T", "url": "https://t"}]')
    prov.client.messages.create = AsyncMock(side_effect=[prose, fixed])

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    assert prov.client.messages.create.call_count == 2
    repair = prov.client.messages.create.call_args_list[1].kwargs
    assert repair["tool_choice"] == {"type": "none"}       # no more searching
    assert repair["container"] == "cont_scout"             # code-exec replay needs it
    msgs = repair["messages"]
    assert msgs[1] == {"role": "assistant", "content": prose.content}  # same conversation
    assert "ONLY the JSON array" in msgs[2]["content"]


async def test_claude_search_web_repair_still_failing_returns_empty():
    """A repair that still isn't an array degrades to [] — one repair, no spin,
    and never an exception into the daily run."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg("still prose"))
    assert await prov.search_web("q", since=None) == []
    assert prov.client.messages.create.call_count == 2


async def test_claude_search_web_unwraps_object_items_without_repair():
    """The object-wrapped near-miss ({"items": [...]}) is honoured directly —
    it used to return [] silently, and it must not burn a repair round-trip."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"items": [{"title": "T", "url": "https://t"}]}'
    ))
    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    prov.client.messages.create.assert_called_once()


async def test_claude_search_web_unwraps_any_single_list_wrapper():
    """The unwrap keys on shape, not one guessed name: any dict holding exactly
    ONE list value ({"results": [...]}, whatever the model called it) is
    unambiguous and honoured without a repair round-trip."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"note": "found these", "results": [{"title": "T", "url": "https://t"}]}'
    ))
    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    prov.client.messages.create.assert_called_once()


async def test_claude_search_web_repair_stays_on_failover_model(monkeypatch):
    """The subtle half of the repair: when the first call failed over (outage),
    the re-emit continuation targets the model that actually PRODUCED the
    response — bouncing back to the primary would replay the fallback's turn
    to a different model and re-run the outage."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    fixed = _sync_msg('[{"title": "T", "url": "https://t"}]')
    prov.client.messages.create = AsyncMock(
        side_effect=[_api_error(), _sync_msg("prose, not the array"), fixed]
    )

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    calls = prov.client.messages.create.call_args_list
    assert calls[0].kwargs["model"] == prov.search_model
    assert calls[1].kwargs["model"] == "claude-opus-4-8"   # outage failover
    assert calls[2].kwargs["model"] == "claude-opus-4-8"   # repair stays there


async def test_claude_search_web_no_repair_on_leaked_pause():
    """A pause_turn that leaked past _create_checked's continuation budget ends
    mid-turn with pending server tool uses — a repair appended after it can't
    be a valid request, so the scout skips the known-bad replay and degrades
    to [] directly (the _tool_loop_once leaked-pause precedent) — and notes
    an anomaly, like every degrade-to-[] path."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies

    prov = ClaudeProvider(api_key="sk-ant-test")
    paused = NS(content=[NS(type="text", text="still searching…")],
                stop_reason="pause_turn")
    prov._create_checked = AsyncMock(return_value=paused)
    assert await prov.search_web("q", since=None) == []
    prov._create_checked.assert_called_once()
    notes = drain_anomalies()
    assert any(n["stage"] == "scout" and "paused" in n["message"] for n in notes)


async def test_claude_search_web_skips_repair_when_all_searches_errored(monkeypatch):
    """When EVERY search in the turn errored (server tool-use limit — the
    2026-08-02/05/06 scout outages), the model has no data to ground an array
    in: the re-emit repair can only produce another refusal at the cost of an
    uncached transcript re-read. The scout skips the repair, retries the whole
    call ONCE fresh (the limits are transient), and only a second all-errored
    turn notes an anomaly for the morning preview's OPERATIONAL NOTES and
    degrades to [] — one call per attempt, never a repair round-trip."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_SCOUT_ERROR_RETRY_DELAY_S", 0)
    prov = ClaudeProvider(api_key="sk-ant-test")
    err = NS(type="web_search_tool_result",
             content=NS(type="web_search_tool_result_error",
                        error_code="too_many_requests"))
    resp = NS(content=[err, NS(type="text", text="Searches kept failing; I "
                               "won't fabricate items.")],
              stop_reason="end_turn")
    prov.client.messages.create = AsyncMock(return_value=resp)

    assert await prov.search_web("q", since=None) == []
    # attempt + fresh retry — but no repair round-trip on either
    assert prov.client.messages.create.call_count == 2
    notes = drain_anomalies()
    assert any(n["stage"] == "scout" and "too_many_requests" in n["message"]
               for n in notes)


async def test_claude_search_web_still_repairs_after_partial_search_success():
    """The repair skip keys on ALL searches erroring: a turn where at least
    one search returned results still gets the re-emit continuation — the
    model has real data it could emit as the array."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    err = NS(type="web_search_tool_result",
             content=NS(type="web_search_tool_result_error",
                        error_code="too_many_requests"))
    ok = NS(type="web_search_tool_result",
            content=[NS(type="web_search_result", url="https://a")])
    prose = NS(content=[ok, err, NS(type="text", text="here's what I found…")],
               stop_reason="end_turn")
    fixed = _sync_msg('[{"title": "T", "url": "https://t"}]')
    prov.client.messages.create = AsyncMock(side_effect=[prose, fixed])

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    assert prov.client.messages.create.call_count == 2


async def test_claude_search_web_degrade_paths_note_anomaly():
    """Every degrade-to-[] path notes a "scout" anomaly so a zeroed scout
    reaches the preview's OPERATIONAL NOTES the same morning instead of only
    journald (the X-outage precedent, migration 0022): failed repair, and an
    exception in the call itself."""
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg("still prose"))
    assert await prov.search_web("q", since=None) == []
    notes = drain_anomalies()
    assert any(n["stage"] == "scout" and "re-emit repair" in n["message"]
               for n in notes)

    prov._create_checked = AsyncMock(side_effect=RuntimeError("boom"))
    assert await prov.search_web("q", since=None) == []
    notes = drain_anomalies()
    assert any(n["stage"] == "scout" and "RuntimeError" in n["message"]
               for n in notes)


async def test_claude_search_web_repair_survives_paused_turn_with_late_error():
    """The API answers a resumed pause_turn with the FINAL segment's blocks only,
    so an error there must not read as "every search in the turn errored" when
    an earlier segment searched successfully: the tallies accumulate per segment
    inside _create_checked, and the one-shot repair (which rescued 4-8 scout
    calls/day through 2026-07) still runs on the model's real data."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = NS(type="web_search_tool_result",
            content=[NS(type="web_search_result", url="https://a")])
    paused = NS(content=[ok], stop_reason="pause_turn")
    err = NS(type="web_search_tool_result",
             content=NS(type="web_search_tool_result_error",
                        error_code="too_many_requests"))
    prose = NS(content=[err, NS(type="text", text="here's what I found…")],
               stop_reason="end_turn")
    fixed = _sync_msg('[{"title": "T", "url": "https://t"}]')
    prov.client.messages.create = AsyncMock(side_effect=[paused, prose, fixed])

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    # segment, pause resume, repair — the skip must NOT have fired
    assert prov.client.messages.create.call_count == 3


async def test_claude_search_web_max_uses_exceeded_after_real_searches_repairs():
    """max_uses_exceeded AFTER a successful search means the budget ran dry
    mid-investigation — the model has real data to rescue, so the format
    repair runs (search_ok > 0 keeps the all-errored retry closed)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = NS(type="web_search_tool_result",
            content=[NS(type="web_search_result", url="https://a")])
    err = NS(type="web_search_tool_result",
             content=NS(type="web_search_tool_result_error",
                        error_code="max_uses_exceeded"))
    prose = NS(content=[ok, err, NS(type="text", text="ran out of searches; "
                                    "here's a summary of what I found…")],
               stop_reason="end_turn")
    fixed = _sync_msg('[{"title": "T", "url": "https://t"}]')
    prov.client.messages.create = AsyncMock(side_effect=[prose, fixed])

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    assert prov.client.messages.create.call_count == 2   # repair ran


async def test_claude_search_web_budget_eaten_by_filtering_retries_fresh(
        monkeypatch):
    """max_uses_exceeded with ZERO successful searches means the 20260209
    tool's code-exec dynamic filtering ate the whole budget before a single
    search ran (the 2026-08-15/16/19/20 scoped-scout zero-days) — nothing for
    the repair to rescue, so it takes the ONE fresh retry (new conversation,
    new budget) like any other all-errored turn."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_SCOUT_ERROR_RETRY_DELAY_S", 0)
    prov = ClaudeProvider(api_key="sk-ant-test")
    err = NS(type="web_search_tool_result",
             content=NS(type="web_search_tool_result_error",
                        error_code="max_uses_exceeded"))
    failed = NS(content=[err, NS(type="text", text="every search errored "
                                 "'server tool use limit exceeded'; I won't "
                                 "fabricate items.")],
                stop_reason="end_turn")
    fixed = _sync_msg('[{"title": "T", "url": "https://t"}]')
    prov.client.messages.create = AsyncMock(side_effect=[failed, fixed])

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    assert prov.client.messages.create.call_count == 2   # attempt + fresh retry


async def test_claude_search_web_persistent_filtering_eaten_budget_degrades(
        monkeypatch):
    """The other half of the new boundary: when the fresh retry ALSO comes
    back all-max_uses_exceeded with zero successful searches (a heavy day
    where the filtering machinery eats the budget deterministically), the
    scout degrades to [] after exactly two attempts — no repair round-trip —
    and the anomaly note carries the max_uses_exceeded code, since that's the
    message the reviewer now actually sees in OPERATIONAL NOTES."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_SCOUT_ERROR_RETRY_DELAY_S", 0)
    prov = ClaudeProvider(api_key="sk-ant-test")
    err = NS(type="web_search_tool_result",
             content=NS(type="web_search_tool_result_error",
                        error_code="max_uses_exceeded"))
    failed = NS(content=[err, NS(type="text", text="every search errored "
                                 "'server tool use limit exceeded'.")],
                stop_reason="end_turn")
    prov.client.messages.create = AsyncMock(return_value=failed)

    assert await prov.search_web("q", since=None) == []
    assert prov.client.messages.create.call_count == 2   # attempt + fresh retry
    notes = drain_anomalies()
    assert any(n["stage"] == "scout" and "max_uses_exceeded" in n["message"]
               for n in notes)


async def test_claude_search_web_skip_sees_errors_from_earlier_segments(monkeypatch):
    """The mirror of the paused-turn rescue: a genuine outage whose FINAL
    segment happens to be text-only still skips the futile repair — the
    errored searches live in an earlier pause segment, and _create_checked's
    accumulation is what carries them to the skip check. The all-errored path
    now retries the whole call once, fresh, before degrading — so a real
    outage takes two all-errored turns to zero the scout."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_SCOUT_ERROR_RETRY_DELAY_S", 0)
    prov = ClaudeProvider(api_key="sk-ant-test")

    def _err():
        return NS(type="web_search_tool_result",
                  content=NS(type="web_search_tool_result_error",
                             error_code="too_many_requests"))

    def _refusal():
        return NS(content=[NS(type="text", text="every search failed; I won't "
                              "fabricate items.")],
                  stop_reason="end_turn")

    prov.client.messages.create = AsyncMock(side_effect=[
        NS(content=[_err()], stop_reason="pause_turn"), _refusal(),   # attempt 1
        NS(content=[_err()], stop_reason="pause_turn"), _refusal(),   # fresh retry
    ])

    assert await prov.search_web("q", since=None) == []
    # (resume, but NO repair) × two fresh attempts
    assert prov.client.messages.create.call_count == 4
    notes = drain_anomalies()
    assert any(n["stage"] == "scout" and "too_many_requests" in n["message"]
               and "twice" in n["message"] for n in notes)


async def test_claude_search_web_all_errored_empty_array_still_retries(monkeypatch):
    """The most likely all-errored shape: the prompt demands JSON-only and
    omit-don't-pad, so a scout whose every search errored often emits a
    perfectly-formed empty array — which used to sail through as a silent
    zero-item morning with no retry and no anomaly. It must retry like the
    prose-refusal shape."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_SCOUT_ERROR_RETRY_DELAY_S", 0)
    prov = ClaudeProvider(api_key="sk-ant-test")
    err = NS(type="web_search_tool_result",
             content=NS(type="web_search_tool_result_error",
                        error_code="too_many_requests"))
    empty = NS(content=[err, NS(type="text", text="[]")], stop_reason="end_turn")
    fixed = _sync_msg('[{"title": "T", "url": "https://t"}]')
    prov.client.messages.create = AsyncMock(side_effect=[empty, fixed])

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    assert prov.client.messages.create.call_count == 2


async def test_claude_search_web_all_errored_retries_fresh_once(monkeypatch):
    """A transient server-side tool outage (every search errored, nothing for
    the repair to rescue) gets ONE fresh conversation instead of zeroing the
    scout's day — the 2026-08-02/05/06 outages were exactly this shape."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_SCOUT_ERROR_RETRY_DELAY_S", 0)
    prov = ClaudeProvider(api_key="sk-ant-test")
    err = NS(type="web_search_tool_result",
             content=NS(type="web_search_tool_result_error",
                        error_code="too_many_requests"))
    failed = NS(content=[err, NS(type="text", text="all searches errored.")],
                stop_reason="end_turn")
    fixed = _sync_msg('[{"title": "T", "url": "https://t"}]')
    prov.client.messages.create = AsyncMock(side_effect=[failed, fixed])

    results = await prov.search_web("q", since=None)
    assert [r["url"] for r in results] == ["https://t"]
    assert prov.client.messages.create.call_count == 2   # attempt + fresh retry
    assert not [n for n in drain_anomalies() if n["stage"] == "scout"]


async def test_claude_search_web_anomaly_names_the_scout():
    """``label`` (the adapter passes source.key) reaches the anomaly message,
    so the reviewer — and the revise editor reading OPERATIONAL NOTES as
    trusted context — can see WHICH scout's coverage went thin."""
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._create_checked = AsyncMock(side_effect=RuntimeError("boom"))
    assert await prov.search_web("q", since=None, label="aisi_canada") == []
    notes = drain_anomalies()
    assert any(n["stage"] == "scout" and "aisi_canada" in n["message"]
               for n in notes)


def test_web_search_error_codes_dict_blocks_and_code_squashing():
    """The helper's two documented tolerances: dict-shaped blocks count the
    same as SDK objects, and a server-supplied error_code outside the known
    lowercase_snake shape is squashed before it can reach an unfenced anomaly
    note (anomalies.py's our-own-text contract)."""
    from types import SimpleNamespace as NS

    from ai_news.llm.provider import _web_search_error_codes

    resp = NS(content=[
        {"type": "web_search_tool_result",
         "content": {"error_code": "too_many_requests"}},
        {"type": "web_search_tool_result",
         "content": [{"type": "web_search_result", "url": "https://a"}]},
        NS(type="web_search_tool_result",
           content=NS(error_code='Weird <Code>; "quotes" & 400s!')),
        {"type": "text", "text": "ignored"},
    ])
    codes, ok = _web_search_error_codes(resp)
    assert ok == 1
    assert codes[0] == "too_many_requests"          # known code passes verbatim
    assert codes[1] == "weirdcodequotess"            # junk squashed to [a-z_]


def test_coerce_categories_fills_shape():
    cats = _coerce_categories({"capability_area": "agentic", "tags": "single"})
    assert set(cats) == {
        "capability_area", "risk_type", "governance_area", "lab", "topic", "tags"
    }
    assert cats["tags"] == ["single"]
    assert cats["risk_type"] is None
    assert cats["governance_area"] is None


def test_coerce_categories_caps_tags():
    cats = _coerce_categories({"tags": list("abcdefg")})
    assert len(cats["tags"]) == 5


async def test_stub_scores_relevant_higher_than_noise():
    p = StubProvider()
    results = await p.score_items([
        ScoreInput("1", "Dangerous capability evals for cyber misuse and deception", "u1",
                   "alignment red-teaming of frontier models", "METR"),
        ScoreInput("2", "My cat is cute", "u2", "a cat photo", "Blog"),
    ])
    by = {r.item_id: r for r in results}
    assert by["1"].relevance_score > by["2"].relevance_score
    assert by["1"].relevance_score >= 70
    assert by["1"].categories["risk_type"] is not None


async def test_stub_populates_governance_area():
    p = StubProvider()
    [res] = await p.score_items([
        ScoreInput("g", "UK AISI sets export-control standards for frontier models", "u",
                   "The AI Safety Institute issues governance and policy guidance", "GOV.UK"),
    ])
    assert res.categories["governance_area"] is not None
    # Governance stories get a governance-flavoured topic, not a capability word.
    assert res.categories["topic"] in {"AISI", "export controls", "policy"}


async def test_stub_demotes_funding_news_without_risk_signal():
    p = StubProvider()
    results = await p.score_items([
        ScoreInput("fund", "Coding-assistant startup raises $50M Series B for its AI IDE", "u1",
                   "No new model or benchmark was disclosed; the team will expand go-to-market.", "TechCrunch"),
        ScoreInput("real", "Frontier model dangerous-capability eval finds cyber misuse uplift", "u2",
                   "alignment and deception concerns from a new evaluation", "Lab"),
    ])
    by = {r.item_id: r for r in results}
    # The funding item matched capability buzzwords but is demoted below the real one.
    assert by["fund"].relevance_score < by["real"].relevance_score
    assert "demoted" in by["fund"].relevance_reason.lower()


async def test_stub_assembly_dedups_and_orders():
    p = StubProvider()
    cands = [
        AssembleCandidate("1", "High risk eval", "u1", "cyber misuse alignment", "S", relevance_score=90),
        AssembleCandidate("2", "Low signal", "u2", "nothing", "S", relevance_score=20),
        AssembleCandidate("3", "Dup of recent", "u3", "x", "S", relevance_score=80),
    ]
    recent = [{"title": "Dup of recent", "url": "u3"}]
    res = await p.assemble(cands, recent, target=10)
    ids = [i.item_id for i in res.items]
    assert ids[0] == "1"            # highest score first
    assert "3" not in ids          # deduped against recent issue
    assert res.subject


async def test_stub_assembly_respects_target():
    p = StubProvider()
    cands = [AssembleCandidate(str(i), f"t{i}", f"u{i}", "agentic safety", "S", relevance_score=50 + i) for i in range(8)]
    res = await p.assemble(cands, [], target=3)
    assert len(res.items) == 3


def test_get_provider_returns_stub_without_key(monkeypatch):
    monkeypatch.setattr("ai_news.config.ANTHROPIC_API_KEY", None)
    reset_provider()
    assert isinstance(get_provider(), StubProvider)
    reset_provider()


def test_get_provider_returns_claude_with_key(monkeypatch):
    monkeypatch.setattr("ai_news.config.ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr("ai_news.config.has_llm", lambda: True)
    reset_provider()
    prov = get_provider()
    assert isinstance(prov, ClaudeProvider)
    reset_provider()


async def test_claude_assemble_falls_back_on_bad_json(monkeypatch):
    """A malformed assembly response must not abort the run — fall back to top-N."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._complete = AsyncMock(return_value="this is not json at all")
    cands = [
        AssembleCandidate("a", "Top safety eval", "u1", "alignment", "S", relevance_score=90),
        AssembleCandidate("b", "Lesser item", "u2", "x", "S", relevance_score=50),
    ]
    res = await prov.assemble(cands, recent=[], target=10)
    # Deterministic fallback ships a digest ordered by score.
    assert [i.item_id for i in res.items][0] == "a"
    assert res.subject


async def test_claude_assemble_falls_back_on_wrong_shape(monkeypatch):
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    # A JSON array instead of the expected object.
    prov._complete = AsyncMock(return_value='[{"item_id": "a"}]')
    cands = [AssembleCandidate("a", "Eval", "u1", "alignment safety", "S", relevance_score=80)]
    res = await prov.assemble(cands, recent=[], target=10)
    assert len(res.items) == 1 and res.items[0].item_id == "a"


async def test_claude_assemble_enforces_max_cap():
    """The prompt advertises MAX as a hard ceiling — enforce it even if the model
    over-produces, so the live path matches the stated contract."""
    from unittest.mock import AsyncMock

    from ai_news import config

    n = config.ISSUE_MAX_ITEMS + 5
    cands = [
        AssembleCandidate(str(i), f"Eval {i}", f"u{i}", "alignment", "S", relevance_score=50)
        for i in range(n)
    ]
    items_json = ",".join(f'{{"item_id": "{i}", "blurb": "b"}}' for i in range(n))
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._complete = AsyncMock(
        return_value='{"subject": "s", "intro": "i", "items": [' + items_json + "]}"
    )
    res = await prov.assemble(cands, recent=[], target=config.ISSUE_MAX_ITEMS)
    assert len(res.items) == config.ISSUE_MAX_ITEMS


async def test_claude_assemble_clamps_target_into_envelope():
    """An out-of-range target must not leak into the prompt (which also states the
    fixed MIN/MAX range) — clamp it so the instructions can't contradict."""
    from unittest.mock import AsyncMock

    from ai_news import config

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._complete = AsyncMock(
        return_value='{"subject": "s", "intro": "i", "items": [{"item_id": "a", "blurb": "b"}]}'
    )
    cands = [AssembleCandidate("a", "Eval", "u1", "alignment", "S", relevance_score=80)]
    await prov.assemble(cands, recent=[], target=999)
    # _complete(model, system, user, ...) — neither system nor user may carry 999.
    model, system, user = prov._complete.call_args.args[:3]
    assert "999" not in system and "999" not in user
    assert f"never exceed {config.ISSUE_MAX_ITEMS}" in system


async def test_claude_assemble_parses_recommended_flag():
    """The editor's per-item 'recommended' bool flows into AssembledItem; an
    item that omits it defaults to False (a fresh assembly has nothing to keep)."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._complete = AsyncMock(return_value=(
        '{"subject": "s", "intro": "i", "items": ['
        '{"item_id": "a", "blurb": "b", "recommended": true},'
        '{"item_id": "b", "blurb": "b2", "recommended": false},'
        '{"item_id": "c", "blurb": "b3"}]}'
    ))
    cands = [
        AssembleCandidate("a", "A", "u1", "alignment", "S", relevance_score=90),
        AssembleCandidate("b", "B", "u2", "alignment", "S", relevance_score=80),
        AssembleCandidate("c", "C", "u3", "alignment", "S", relevance_score=70),
    ]
    res = await prov.assemble(cands, recent=[], target=3)
    by_id = {it.item_id: it for it in res.items}
    assert by_id["a"].recommended is True
    assert by_id["b"].recommended is False
    assert by_id["c"].recommended is False


async def test_claude_assemble_parses_already_covered():
    """already_covered ids are validated — known candidate ids only, deduped,
    junk entries dropped — so an invented id can never retire anything."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._complete = AsyncMock(return_value=(
        '{"subject": "s", "items": [{"item_id": "a", "blurb": "b"}],'
        ' "already_covered": ["b", "b", "zzz", null, ""]}'
    ))
    cands = [
        AssembleCandidate("a", "A", "u1", "alignment", "S", relevance_score=90),
        AssembleCandidate("b", "B, ran yesterday", "u2", "alignment", "S", relevance_score=80),
    ]
    res = await prov.assemble(cands, recent=[], target=3)
    assert res.already_covered == ["b"]


async def test_claude_assemble_already_covered_malformed_is_empty():
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._complete = AsyncMock(return_value=(
        '{"subject": "s", "items": [{"item_id": "a", "blurb": "b"}],'
        ' "already_covered": "not-a-list"}'
    ))
    cands = [AssembleCandidate("a", "A", "u1", "alignment", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=3)
    assert res.already_covered == []


async def test_stub_assembly_reports_recent_matches_as_covered():
    """The stub's exact URL/title dedup doubles as its already_covered report —
    but a same-day dup of another (unpublished) candidate is NOT reported: it
    merely stays unselected, still eligible for a future edition."""
    p = StubProvider()
    cands = [
        AssembleCandidate("1", "High risk eval", "u1", "cyber misuse", "S", relevance_score=90),
        AssembleCandidate("2", "High risk eval", "u2", "cyber misuse", "S", relevance_score=85),
        AssembleCandidate("3", "Dup of recent", "u3", "x", "S", relevance_score=80),
    ]
    recent = [{"title": "Dup of recent", "url": "old-url"}]
    res = await p.assemble(cands, recent, target=10)
    assert res.already_covered == ["3"]
    assert [i.item_id for i in res.items] == ["1"]  # "2" unselected, not retired


# --- ClaudeProvider scoring: sync vs batch transport ------------------------

_SCORES_JSON = (
    '[{"item_id": "1", "relevance_score": 80, "relevance_reason": "real eval",'
    '  "categories": {"risk_type": "cyber misuse"}},'
    ' {"item_id": "2", "relevance_score": 10, "relevance_reason": "hype",'
    '  "categories": {}}]'
)


def _two_inputs():
    return [
        ScoreInput("1", "Dangerous capability eval", "u1", "cyber misuse", "Lab"),
        ScoreInput("2", "Cute cat", "u2", "a cat", "Blog"),
    ]


@pytest.fixture
def _batch_every_group(monkeypatch):
    """Batch even a single group.

    score_items only reaches the Batch API from SCORING_BATCH_MIN_GROUPS
    groups up (default 2, so a lone group goes synchronous). The transport
    tests below are about the batch machinery itself, not that policy, and
    they'd silently stop exercising it if the threshold quietly excluded
    their one-group input."""
    from ai_news import config

    monkeypatch.setattr(config, "SCORING_BATCH_MIN_GROUPS", 1)


class _AsyncIter:
    """Minimal async-iterable for mocking batches.results()."""

    def __init__(self, items):
        self._items = list(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)


def _batch_entry(custom_id, text):
    from types import SimpleNamespace as NS

    return NS(custom_id=custom_id,
              result=NS(type="succeeded", message=NS(content=[NS(type="text", text=text)])))


async def test_claude_score_sync_path(monkeypatch):
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov._complete = AsyncMock(return_value=_SCORES_JSON)
    results = {r.item_id: r for r in await prov.score_items(_two_inputs())}
    assert results["1"].relevance_score == 80
    assert results["1"].categories["risk_type"] == "cyber misuse"
    assert results["2"].relevance_score == 10
    prov._complete.assert_awaited_once()  # one group, one synchronous call


async def test_claude_score_batch_path(monkeypatch, _batch_every_group):
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    batches = prov.client.messages.batches
    batches.create = AsyncMock(return_value=NS(id="batch_abc"))
    batches.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    batches.results = AsyncMock(return_value=_AsyncIter([_batch_entry("score-0", _SCORES_JSON)]))

    results = {r.item_id: r for r in await prov.score_items(_two_inputs())}
    assert results["1"].relevance_score == 80
    assert results["2"].relevance_score == 10
    batches.create.assert_awaited_once()           # went through the Batch API
    # custom_id maps the group's results back: both items resolved, none defaulted.
    assert results["1"].relevance_reason == "real eval"


async def test_claude_score_batch_falls_back_to_sync(monkeypatch, _batch_every_group):
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    # Batch submission blows up → score_items must fall back to synchronous.
    prov.client.messages.batches.create = AsyncMock(side_effect=RuntimeError("batch down"))
    prov._complete = AsyncMock(return_value=_SCORES_JSON)
    results = {r.item_id: r for r in await prov.score_items(_two_inputs())}
    assert results["1"].relevance_score == 80
    prov._complete.assert_awaited_once()           # the synchronous fallback ran


async def test_claude_score_batch_canceling_fails_fast_to_sync(monkeypatch, _batch_every_group):
    """A 'canceling' batch must not spin until the timeout — it should raise so
    score_items falls back to the synchronous path immediately."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_x"))
    # Never reaches "ended"; the canceling status must terminate the poll loop.
    b.retrieve = AsyncMock(return_value=NS(processing_status="canceling"))
    b.results = AsyncMock()
    b.cancel = AsyncMock()
    prov._complete = AsyncMock(return_value=_SCORES_JSON)

    results = {r.item_id: r for r in await prov.score_items(_two_inputs())}
    assert results["1"].relevance_score == 80
    prov._complete.assert_awaited_once()           # fell back to synchronous
    # Asserted on the mocks, not via side_effect=AssertionError: both calls sit
    # under a bare `except Exception` (_cancel_batch's, score_items'), which
    # would swallow a raised AssertionError and pass the test anyway.
    b.results.assert_not_awaited()                 # never read a canceling batch
    b.cancel.assert_not_awaited()                  # already canceling — no second cancel


async def test_claude_score_one_group_skips_the_batch_queue(monkeypatch):
    """The 2026-09-04 stall: a lone-group score (the tips step, an
    editor-added item) must go straight out synchronously.

    A one-request batch has no aggregation benefit left — it buys a discount
    on a single call and pays the queue's whole tail latency for it. That
    tail held a morning's digest for 45 minutes."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    prov.client.messages.batches.create = AsyncMock(
        side_effect=AssertionError("a single group must not reach the Batch API")
    )
    prov._complete = AsyncMock(return_value=_SCORES_JSON)

    results = {r.item_id: r for r in await prov.score_items(_two_inputs())}

    assert results["1"].relevance_score == 80
    assert results["2"].relevance_score == 10
    prov._complete.assert_awaited_once()  # one synchronous call, no queue


def _many_inputs(n):
    return [
        ScoreInput(str(i), "Dangerous capability eval", f"u{i}", "cyber misuse", "Lab")
        for i in range(n)
    ]


async def test_claude_score_batches_once_past_the_threshold():
    """The main scoring pass still batches — that's where the discount is."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    # 13 items = two groups: the default threshold, so the first size that batches.
    items = _many_inputs(provider_mod._SCORING_BATCH + 1)
    batches = prov.client.messages.batches
    batches.create = AsyncMock(return_value=NS(id="batch_abc"))
    batches.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    batches.results = AsyncMock(return_value=_AsyncIter([
        _batch_entry(f"score-{i}", _SCORES_JSON) for i in range(2)
    ]))
    prov._complete = AsyncMock(side_effect=AssertionError("must not go synchronous"))

    await prov.score_items(items)

    batches.create.assert_awaited_once()
    assert len(batches.create.await_args.kwargs["requests"]) == 2


async def test_claude_score_batch_threshold_is_configurable(monkeypatch):
    """The knob is read at call time, not snapshotted in __init__."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    # Two groups: batched at the default of 2, synchronous once it's raised.
    items = _many_inputs(provider_mod._SCORING_BATCH + 1)
    batches = prov.client.messages.batches
    batches.create = AsyncMock(return_value=NS(id="batch_abc"))
    batches.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    batches.results = AsyncMock(return_value=_AsyncIter([
        _batch_entry(f"score-{i}", _SCORES_JSON) for i in range(2)
    ]))
    prov._complete = AsyncMock(return_value=_SCORES_JSON)

    await prov.score_items(items)
    batches.create.assert_awaited_once()
    prov._complete.assert_not_awaited()

    monkeypatch.setattr(config, "SCORING_BATCH_MIN_GROUPS", 3)
    await prov.score_items(items)
    assert prov._complete.await_count == 2  # one synchronous call per group


async def test_claude_score_caller_can_refuse_the_batch_queue():
    """A critical-path caller (tips, itemops) opts out regardless of volume.

    The group threshold is a volume backstop; this is the durable guarantee —
    a busy tips morning could otherwise climb past the threshold and land
    back in the queue it was meant to avoid."""
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    # Well over the threshold: only the explicit opt-out keeps this out.
    items = _many_inputs(provider_mod._SCORING_BATCH * 4)
    prov.client.messages.batches.create = AsyncMock(
        side_effect=AssertionError("opted-out caller must not reach the Batch API")
    )
    prov._complete = AsyncMock(return_value=_SCORES_JSON)

    await prov.score_items(items, use_batch=False)

    assert prov._complete.await_count == 4  # one synchronous call per group


async def test_claude_score_empty_items_no_calls():
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    assert await prov.score_items([]) == []


async def test_await_batch_logs_progress(monkeypatch, caplog):
    """A slow batch emits its own periodic progress line — with httpx quieted
    in the daily entrypoint, this is the journal's stuck-batch signal."""
    import asyncio
    import logging
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    # 200s "polls" with sleep stubbed out: waited walks 0→200→400→600, so the
    # 300s progress threshold fires exactly once (at waited=400) before "ended".
    monkeypatch.setattr(config, "BATCH_POLL_INTERVAL_S", 200)
    monkeypatch.setattr(config, "BATCH_MAX_WAIT_S", 10_000)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    prov.client.messages.batches.retrieve = AsyncMock(side_effect=[
        NS(processing_status="in_progress"),
        NS(processing_status="in_progress"),
        NS(processing_status="in_progress"),
        NS(processing_status="ended"),
    ])

    with caplog.at_level(logging.INFO, logger=provider_mod.logger.name):
        await prov._await_batch("batch_slow")

    progress = [r.getMessage() for r in caplog.records if "still" in r.getMessage()]
    assert progress == ["batch batch_slow still in_progress after 400s (timeout at 10000s)"]


def _stuck_batch(prov, monkeypatch):
    """A batch that never leaves in_progress, with the poll clock stubbed so
    BATCH_MAX_WAIT_S trips on the second retrieve."""
    import asyncio
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "BATCH_POLL_INTERVAL_S", 100)
    monkeypatch.setattr(config, "BATCH_MAX_WAIT_S", 100)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_stuck"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="in_progress"))
    b.results = AsyncMock(side_effect=AssertionError("results must not be read"))
    return b


async def test_abandoned_batch_is_cancelled(monkeypatch, caplog, _batch_every_group):
    """2026-09-08: a 34-request scoring batch sat in_progress for the whole
    2700s, was abandoned to the synchronous fallback — and kept running
    server-side, billed in full, so the morning's scoring was paid for twice.
    Abandoning must cancel the batch (its unstarted requests are then not
    billed) and say so, and the sync fallback still runs."""
    import logging
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = _stuck_batch(prov, monkeypatch)
    b.cancel = AsyncMock(return_value=NS(id="batch_stuck", processing_status="canceling"))
    prov._complete = AsyncMock(return_value=_SCORES_JSON)

    with caplog.at_level(logging.WARNING, logger=provider_mod.logger.name):
        results = {r.item_id: r for r in await prov.score_items(_two_inputs())}

    b.cancel.assert_awaited_once_with("batch_stuck")
    assert results["1"].relevance_score == 80          # the sync fallback ran
    prov._complete.assert_awaited_once()
    abandon = [r.getMessage() for r in caplog.records if "abandoning batch" in r.getMessage()]
    assert len(abandon) == 1
    assert "batch_stuck (1 requests): cancel requested" in abandon[0]
    assert "NOT appear in the llm_usage cost ledger" in abandon[0]


async def test_abandoned_batch_cancel_noop_is_not_claimed_as_a_cancel(
    monkeypatch, caplog, _batch_every_group
):
    """The cancel endpoint answers 200 with the batch object even when it
    cancelled nothing — the likeliest case at the timeout boundary is a batch
    that ended between the last poll and the cancel, which comes back
    ``ended``. The abandon line is there for cost diagnosability, so it must
    not say "unstarted requests are not billed" over a no-op."""
    import logging
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = _stuck_batch(prov, monkeypatch)
    b.cancel = AsyncMock(return_value=NS(id="batch_stuck", processing_status="ended"))
    prov._complete = AsyncMock(return_value=_SCORES_JSON)

    with caplog.at_level(logging.WARNING, logger=provider_mod.logger.name):
        results = {r.item_id: r for r in await prov.score_items(_two_inputs())}

    b.cancel.assert_awaited_once_with("batch_stuck")
    assert results["1"].relevance_score == 80          # still fell back to sync
    msgs = [r.getMessage() for r in caplog.records]
    assert any("cancel of abandoned batch batch_stuck was a no-op: processing_status='ended'"
               in m for m in msgs)
    assert any("batch_stuck (1 requests): cancel NOT accepted" in m for m in msgs)
    assert not any("cancel requested" in m for m in msgs)


async def test_abandoned_batch_cancel_failure_is_logged_not_raised(
    monkeypatch, caplog, _batch_every_group
):
    """The cancel is best-effort: the run is already unwinding a timeout to the
    sync fallback, and a cancel that itself errors must not turn that into a
    failed scoring pass — it is logged, and the abandon line says the cancel
    was not accepted (pointing at that log line, NOT claiming the batch runs
    to completion: the likeliest rejection is that it had already ended)."""
    import logging
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = _stuck_batch(prov, monkeypatch)
    b.cancel = AsyncMock(side_effect=RuntimeError("cancel endpoint 500"))
    prov._complete = AsyncMock(return_value=_SCORES_JSON)

    with caplog.at_level(logging.WARNING, logger=provider_mod.logger.name):
        results = {r.item_id: r for r in await prov.score_items(_two_inputs())}

    b.cancel.assert_awaited_once_with("batch_stuck")
    assert results["1"].relevance_score == 80          # still fell back to sync
    msgs = [r.getMessage() for r in caplog.records]
    assert any("could not cancel abandoned batch batch_stuck: cancel endpoint 500" in m
               for m in msgs)
    assert any("batch_stuck (1 requests): cancel NOT accepted (see the preceding line"
               in m for m in msgs)
    assert not any("runs to completion" in m for m in msgs)


def _batch_refused(custom_id):
    """A batch entry the model refused: HTTP-200 'succeeded' with
    stop_reason="refusal" and no text — the shape the 2026-09-09/10 scoring
    batches returned for the cyber-flagged group."""
    from types import SimpleNamespace as NS

    return NS(custom_id=custom_id,
              result=NS(type="succeeded",
                        message=NS(stop_reason="refusal", content=[])))


async def test_claude_score_refused_batch_group_is_rescored_synchronously(
    caplog, _batch_every_group
):
    """2026-09-09 and again 2026-09-10: one scoring group (12 items) came back
    refused from the batch ('batch entry score-27 was refused by the model'),
    its items stayed NEW, were re-queued into the next morning's batch on the
    same model and refused again — then aged out of the candidate window
    unscored, 11 of them innocent group-mates of one cyber-flagged post. The
    batch has no failover channel, so a refused group must be re-scored
    through the synchronous path, whose _create_checked fails over to the
    fallback model on a refusal (the assembly call survived the same morning's
    cyber refusal exactly that way). The other groups keep their batch result;
    the reviewer sees an OPERATIONAL NOTE."""
    import logging
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod

    drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    items = _many_inputs(provider_mod._SCORING_BATCH * 2)   # two groups: 0-11, 12-23
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_abc"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(return_value=_AsyncIter([
        _batch_entry("score-0", _SCORES_JSON),   # group 0 scored in the batch
        _batch_refused("score-1"),               # group 1 refused
    ]))
    # The synchronous retry (one call, for the refused group only).
    prov._complete = AsyncMock(
        return_value='[{"item_id": "12", "relevance_score": 55, "relevance_reason": "sync"}]'
    )

    with caplog.at_level(logging.WARNING, logger=provider_mod.logger.name):
        results = {r.item_id: r for r in await prov.score_items(items)}

    assert len(results) == 24                       # every item scored today
    assert results["1"].relevance_score == 80       # batch result kept
    assert results["12"].relevance_score == 55      # refused group re-scored
    assert results["12"].relevance_reason == "sync"
    prov._complete.assert_awaited_once()
    assert prov._complete.await_args.args[0] == prov.scoring_model
    assert "12" in prov._complete.await_args.args[2]    # the refused group's payload
    msgs = [r.getMessage() for r in caplog.records]
    assert any("1/2 batch group(s) refused by the model; re-scoring them synchronously"
               in m for m in msgs)
    assert not any("returned no result" in m for m in msgs)  # nothing left unscored
    notes = drain_anomalies()
    assert [n["stage"] for n in notes] == ["llm-batch"]
    assert "1 scoring group(s) refused inside the batch" in notes[0]["message"]


async def test_claude_score_refused_group_that_fails_sync_too_stays_unscored(
    _batch_every_group
):
    """If the synchronous retry ALSO fails (the fallback refused as well, or an
    outage), the group keeps the leave-NEW-and-retry-tomorrow degrade — the
    retry never turns a refusal into a 0-score (which URL-dedup would make
    permanent)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    items = _many_inputs(provider_mod._SCORING_BATCH * 2)
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_abc"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(return_value=_AsyncIter([
        _batch_entry("score-0", _SCORES_JSON),
        _batch_refused("score-1"),
    ]))
    prov._complete = AsyncMock(
        side_effect=RuntimeError("fallback model claude-opus-4-8 also refused the request")
    )

    results = {r.item_id: r for r in await prov.score_items(items)}

    prov._complete.assert_awaited_once()
    assert len(results) == 12                       # group 0 only; group 1 stays NEW
    assert "12" not in results
    drain_anomalies()


async def test_claude_score_refused_groups_over_the_cap_stay_unscored(
    monkeypatch, caplog, _batch_every_group
):
    """The refusal trigger is a classifier, and a classifier change refuses
    broadly — the same content was refused on 2026-09-09 AND 2026-09-10. A
    batch where most groups come back refused must not be bought through
    serially at fallback-model prices: re-score at most
    SCORING_BATCH_REFUSED_RESCORE_MAX groups, leave the rest NEW (counted by
    the usual "returned no result" line), and say so in the anomaly."""
    import logging
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod

    drain_anomalies()
    monkeypatch.setattr(config, "SCORING_BATCH_REFUSED_RESCORE_MAX", 1)
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    items = _many_inputs(provider_mod._SCORING_BATCH * 3)   # groups 0-11, 12-23, 24-35
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_abc"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(return_value=_AsyncIter([
        _batch_entry("score-0", _SCORES_JSON),
        _batch_refused("score-1"),
        _batch_refused("score-2"),
    ]))
    prov._complete = AsyncMock(
        return_value='[{"item_id": "12", "relevance_score": 55, "relevance_reason": "sync"}]'
    )

    with caplog.at_level(logging.WARNING, logger=provider_mod.logger.name):
        results = {r.item_id: r for r in await prov.score_items(items)}

    prov._complete.assert_awaited_once()            # exactly the cap, not every refusal
    assert "12" in prov._complete.await_args.args[2]     # the first refused group
    assert results["12"].relevance_score == 55
    assert "24" not in results                      # over the cap: stays NEW
    assert len(results) == 24
    msgs = [r.getMessage() for r in caplog.records]
    assert any("2/3 batch group(s) refused by the model — over the 1-group re-score cap"
               in m for m in msgs)
    assert any("1/3 groups returned no result" in m for m in msgs)
    notes = drain_anomalies()
    assert [n["stage"] for n in notes] == ["llm-batch"]
    assert "2 of 3 scoring group(s) refused inside the batch — over the 1-group" in notes[0]["message"]
    assert "1 re-scored synchronously, 1 left unscored" in notes[0]["message"]


async def test_claude_score_refused_rescore_cap_zero_disables_the_retry(
    monkeypatch, _batch_every_group
):
    """0 is the off switch: every refused group leaves NEW, no sync call."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(config, "SCORING_BATCH_REFUSED_RESCORE_MAX", 0)
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    items = _many_inputs(provider_mod._SCORING_BATCH * 2)
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_abc"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(return_value=_AsyncIter([
        _batch_entry("score-0", _SCORES_JSON),
        _batch_refused("score-1"),
    ]))
    prov._complete = AsyncMock()

    results = {r.item_id: r for r in await prov.score_items(items)}

    prov._complete.assert_not_awaited()
    assert len(results) == 12 and "12" not in results
    # "Disabled" means the pre-2026-09-11 behaviour: no reviewer-visible
    # anomaly either (the over-cap branch would have filed one reading
    # "over the 0-group re-score cap").
    assert drain_anomalies() == []


async def test_complete_batched_refusal_falls_back_to_sync(_batch_every_group):
    """The single-request batch (assembly under ASSEMBLY_USE_BATCH) has the
    same gap: a refused entry must reach the synchronous _create_checked (and
    its fallback-model retry), not be returned as if it were text."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_abc"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(return_value=_AsyncIter([_batch_refused("req-0")]))
    prov._create_checked = AsyncMock(return_value=_sync_msg("sync answer"))

    assert await prov._complete("claude-opus-4-8", "sys", "user", use_batch=True) == "sync answer"
    prov._create_checked.assert_awaited_once()
    drain_anomalies()


# --- a reply cut off at max_tokens is a failure, even when it parses --------

def _cut_off_msg(text):
    """A reply that stopped on max_tokens whose remaining text still PARSES:
    the case a length-free reader would use as a whole answer."""
    from types import SimpleNamespace as NS

    return NS(stop_reason="max_tokens", content=[NS(type="text", text=text)])


async def test_complete_raises_on_a_reply_cut_off_at_max_tokens():
    """_complete returned the text and dropped stop_reason, so a cut-off reply
    reached the JSON reader like a finished one. It now raises, and every
    caller already degrades on an exception. A healthy reply is unchanged."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(return_value=_cut_off_msg(_SCORES_JSON))
    with pytest.raises(RuntimeError, match="stopped at max_tokens"):
        await prov._complete("claude-sonnet-5-6", "sys", "user")

    finished = NS(stop_reason="end_turn", content=[NS(type="text", text="fine")])
    prov.client.messages.create = AsyncMock(return_value=finished)
    assert await prov._complete("claude-sonnet-5-6", "sys", "user") == "fine"
    prov.client.messages.create = AsyncMock(return_value=_sync_msg("also fine"))
    assert await prov._complete("claude-sonnet-5-6", "sys", "user") == "also fine"


async def test_score_group_cut_off_at_max_tokens_stays_unscored_for_retry():
    """The cut-off text here is a complete, valid score list: before, both
    items were scored from it. Now the group fails like any other failed call
    and its items stay NEW for the next run."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(return_value=_cut_off_msg(_SCORES_JSON))
    assert await prov.score_items(_two_inputs()) == []
    prov.client.messages.create.assert_awaited_once()


async def test_assemble_cut_off_reply_degrades_to_the_stub():
    """Same on the plain (no-tool) assembly path: the parseable cut-off answer
    is not used; the deterministic stub ships, with its anomaly note."""
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies

    drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(return_value=_cut_off_msg(_ASM_JSON))
    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]
    assert res.items[0].blurb != "why it matters"  # the cut-off reply's blurb
    assert any(n["stage"] == "assembly" for n in drain_anomalies())


async def test_batch_entry_cut_off_at_max_tokens_is_a_failed_entry(_batch_every_group):
    """A batch entry that stopped on max_tokens is not text: the one-request
    batch re-runs synchronously, and a scoring group stays unscored."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies

    def cut_off_entry(custom_id, text):
        return NS(custom_id=custom_id,
                  result=NS(type="succeeded", message=_cut_off_msg(text)))

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_abc"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(return_value=_AsyncIter([cut_off_entry("req-0", _ASM_JSON)]))
    prov._create_checked = AsyncMock(return_value=_sync_msg("sync answer"))
    assert await prov._complete("claude-opus-4-8", "sys", "user", use_batch=True) == "sync answer"
    prov._create_checked.assert_awaited_once()

    b.results = AsyncMock(return_value=_AsyncIter([cut_off_entry("score-0", _SCORES_JSON)]))
    assert await prov.score_items(_two_inputs()) == []
    drain_anomalies()


async def test_direct_json_calls_treat_a_cut_off_reply_as_a_failed_call():
    """Tips, roundups, author contacts and market swings read JSON straight
    from one call (no tool loop, no _complete). Each cut-off reply below is
    complete, valid JSON; each call must take its existing failure path."""
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import SwingExplainInput

    prov = ClaudeProvider(api_key="sk-ant-test")

    def reply(text):
        prov.client.messages.create = AsyncMock(return_value=_cut_off_msg(text))

    # Tips: the deterministic link extraction, not the model's entry.
    reply('[{"submission_id": "1", "url": "https://lab.example/post",'
          ' "title": "Model title", "summary": "s", "source_name": "Lab"}]')
    tips = await prov.extract_tips(
        [{"id": "1", "sender": "m@e.com", "subject": "", "body": "https://lab.example/post"}])
    assert [t.url for t in tips] == ["https://lab.example/post"]
    assert tips[0].title != "Model title"

    # Roundups: raises, so the roundups step leaves the issue for a retry.
    reply('[{"url": "https://story.example/a", "title": "A", "summary": "s"}]')
    with pytest.raises(RuntimeError, match="stopped at max_tokens"):
        await prov.extract_roundup_items(
            {"title": "Weekly", "url": "https://news.example/issue", "summary": "", "source_name": "N"})

    # Author contacts: no notes today.
    reply('[{"item_id": "id-1", "email": "jane@ex.org", "author_name": "Jane"}]')
    assert await prov.discover_author_contacts(
        [{"item_id": "id-1", "title": "T", "url": "http://e/1", "author": "Jane"}]) == []

    # Market swing: the comment-derived fallback, not the model's reason.
    reply('{"reason": "Model reason", "sources": []}')
    swing = await prov.explain_swing(SwingExplainInput(
        question="Will X happen?", url="https://manifold.markets/m",
        direction="rose", points=12, prob_before=0.4, prob_after=0.52,
    ))
    assert swing.reason != "Model reason"


@pytest.mark.parametrize("level", ["high", "low"])
async def test_every_search_tier_call_states_its_effort(
        level, monkeypatch, _batch_every_group):
    """A call that sends no level runs at its model's API default, and the
    default moved with the model: "high" on Sonnet 5.5, "medium" on Sonnet
    5.6 (2026-12-22). So every Claude call of the search/scoring tier states
    SEARCH_TIER_EFFORT, the scout's re-ask and the scoring batch included."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm.provider import SwingExplainInput

    monkeypatch.setattr(config, "SEARCH_TIER_EFFORT", level)
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.scout_openrouter_model = prov.scoring_openrouter_model = ""  # the Claude paths
    sent = AsyncMock(return_value=_sync_msg("no JSON here"))
    prov.client.messages.create = sent

    async def tips():
        await prov.extract_tips(
            [{"id": "1", "sender": "m@e.com", "subject": "", "body": "https://lab.example/p"}])

    async def roundups():
        with pytest.raises(ValueError):
            await prov.extract_roundup_items({
                "title": "W", "url": "https://news.example/i", "summary": "", "source_name": "N"})

    async def swing():
        await prov.explain_swing(SwingExplainInput(
            question="Will X happen?", url="https://manifold.markets/m",
            direction="rose", points=12, prob_before=0.4, prob_after=0.52))

    calls = {
        "scoring": (lambda: prov.score_items(_two_inputs()), 1),
        "research": (lambda: prov._delegate_research("Was it retracted?"), 1),
        "scout and its re-ask": (lambda: prov.search_web("new evals", None), 2),
        "tips": (tips, 1),
        "roundups": (roundups, 1),
        "author contacts": (lambda: prov.discover_author_contacts(
            [{"item_id": "id-1", "title": "T", "url": "http://e/1", "author": "J"}]), 1),
        "approval": (lambda: prov.interpret_note_approval(
            "Sounds good!", [{"position": 1, "to": "a@e.com", "subject": "s", "body": "b"}]), 1),
        "memo": (lambda: prov.distill_editorial_notes(["keep it short"], window_days=14), 1),
        "manifold": (swing, 1),
    }
    for name, (call, requests) in calls.items():
        sent.reset_mock()
        await call()
        assert [c.kwargs.get("output_config") for c in sent.await_args_list] \
            == [{"effort": level}] * requests, name

    prov.scoring_use_batch = True
    prov._run_batch = AsyncMock(return_value={})
    await prov.score_items(_two_inputs())
    (request,) = prov._run_batch.await_args.args[0]
    assert request["params"]["output_config"] == {"effort": level}


# --- ClaudeProvider assembly/revise: batch transport ------------------------

_ASM_JSON = (
    '{"subject": "Daily AI", "intro": "Today.",'
    ' "items": [{"item_id": "a", "blurb": "why it matters"}]}'
)


def _sync_msg(text):
    """A fake messages.create() response with one text block."""
    from types import SimpleNamespace as NS

    return NS(content=[NS(type="text", text=text)])


async def test_claude_assemble_batch_path():
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    assert prov.assembly_use_batch is True
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_asm"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(return_value=_AsyncIter([_batch_entry("req-0", _ASM_JSON)]))

    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert res.subject == "Digest: Daily AI"  # house-style prefix guaranteed
    assert [i.item_id for i in res.items] == ["a"]
    b.create.assert_awaited_once()  # assembly went through the Batch API


async def test_claude_assemble_batch_falls_back_to_sync():
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    # Batch submit fails → _complete falls back to a synchronous messages.create.
    prov.client.messages.batches.create = AsyncMock(side_effect=RuntimeError("batch down"))
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(_ASM_JSON))

    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]
    prov.client.messages.create.assert_awaited_once()  # synchronous fallback ran


async def test_claude_assemble_sync_when_batch_off():
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    assert prov.assembly_use_batch is False
    prov.client.messages.batches.create = AsyncMock(side_effect=AssertionError("must not batch"))
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(_ASM_JSON))

    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]
    prov.client.messages.create.assert_awaited_once()


async def test_claude_assemble_batch_then_sync_then_stub():
    """Full safety net: batch submit fails AND the synchronous retry fails → the
    deterministic stub assembly still ships an ordered digest."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    prov.client.messages.batches.create = AsyncMock(side_effect=RuntimeError("batch down"))
    prov.client.messages.create = AsyncMock(side_effect=RuntimeError("sync down too"))

    cands = [
        AssembleCandidate("a", "Top safety eval", "u1", "alignment", "S", relevance_score=90),
        AssembleCandidate("b", "Lesser item", "u2", "x", "S", relevance_score=50),
    ]
    res = await prov.assemble(cands, recent=[], target=10)
    # Stub fallback ships a digest ordered by score (highest first).
    assert [i.item_id for i in res.items][0] == "a"
    assert res.subject


async def test_claude_revise_never_batches():
    """Revise is NOT batched: it's a rare, human-triggered, web_search tool-using
    call (multi-turn), so it always goes through messages.create directly even
    when assembly batching is on."""
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import ReviseInput

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    assert prov.assembly_use_batch is True
    # If revise tried to batch, this would raise; it must use messages.create.
    prov.client.messages.batches.create = AsyncMock(side_effect=AssertionError("revise must not batch"))
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"subject": "Revised", "intro": "Updated.",'
        ' "items": [{"item_id": "a", "blurb": "kept"}], "note": ""}'
    ))

    data = ReviseInput(
        subject="Old",
        current_items=[{"item_id": "a", "title": "Eval", "url": "u", "blurb": "b",
                        "source_name": "S", "score": 90}],
        candidates=[], recent=[], feedback="tighten it",
    )
    res = await prov.revise(data)
    assert res.subject == "Digest: Revised"  # house-style prefix guaranteed
    assert [i.item_id for i in res.items] == ["a"]
    prov.client.messages.create.assert_awaited_once()


async def test_claude_revise_search_budget_tracks_config(monkeypatch):
    """Revise's web_search budget comes from ASSEMBLY_WEB_SEARCH_MAX_USES (it
    was a hardcoded 5 until 2026-08-11) — pin it so it can't drift back."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm.provider import ReviseInput

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH_MAX_USES", 7)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"subject": "R", "intro": "", "items": [{"item_id": "a", "blurb": "k"}], "note": ""}'
    ))
    await prov.revise(ReviseInput(
        subject="Old",
        current_items=[{"item_id": "a", "title": "T", "url": "u", "blurb": "b",
                        "source_name": "S", "score": 90}],
        candidates=[], recent=[], feedback="tighten it",
    ))
    tools = prov.client.messages.create.call_args.kwargs["tools"]
    search = next(t for t in tools if t.get("name") == "web_search")
    assert search["max_uses"] == 7


async def test_claude_explain_swing_search_budget_tracks_config(monkeypatch):
    """explain_swing's web_search budget comes from
    MANIFOLD_EXPLAIN_WEB_SEARCH_MAX_USES (was a hardcoded 4) — pin it."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm.provider import SwingExplainInput

    monkeypatch.setattr(config, "MANIFOLD_EXPLAIN_WEB_SEARCH_MAX_USES", 9)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg("not json"))
    await prov.explain_swing(SwingExplainInput(
        question="Will X happen?", url="https://manifold.markets/m",
        direction="rose", points=12, prob_before=0.4, prob_after=0.52,
    ))
    tools = prov.client.messages.create.call_args.kwargs["tools"]
    search = next(t for t in tools if t.get("name") == "web_search")
    assert search["max_uses"] == 9


# --- Model helpers + the editor's web check (assembly web_search) ------------


def test_web_search_tool_version_tracks_model():
    """Models with server-side dynamic filtering get the newer tool revision;
    anything else (Haiku 4.5) stays on the original, which every model
    supports — a 400 on the tool type would silently kill the scout."""
    from ai_news.llm.provider import _web_search_tool

    assert _web_search_tool("claude-fable-5", 3)["type"] == "web_search_20260209"
    assert _web_search_tool("claude-opus-4-8", 3)["type"] == "web_search_20260209"
    assert _web_search_tool("claude-opus-5", 3)["type"] == "web_search_20260209"
    assert _web_search_tool("claude-sonnet-4-6", 3)["type"] == "web_search_20260209"
    assert _web_search_tool("claude-sonnet-5", 3)["type"] == "web_search_20260209"
    assert _web_search_tool("claude-sonnet-5-5", 3)["type"] == "web_search_20260209"
    assert _web_search_tool("claude-sonnet-5-6", 3)["type"] == "web_search_20260209"
    assert _web_search_tool("claude-opus-5-6", 3)["type"] == "web_search_20260209"
    # Haiku 5.5 took both 20260209 revisions in a live request (2026-10-08).
    assert _web_search_tool("claude-haiku-5-5", 3)["type"] == "web_search_20260209"
    assert _web_search_tool("claude-haiku-4-5-20251001", 3)["type"] == "web_search_20250305"
    # max_uses is clamped to >= 1 and passed through.
    assert _web_search_tool("claude-opus-4-8", 0)["max_uses"] == 1
    assert _web_search_tool("claude-opus-4-8", 4)["max_uses"] == 4


def test_web_fetch_tool_version_and_gating():
    """web_fetch is attached only on models that support its dynamic revision
    (Fable/Opus-4.6+/Sonnet 5/4.6/Haiku 5.5); Haiku 4.5 gets None so the editor
    runs without it rather than 400-ing on an unsupported tool type."""
    from ai_news.llm.provider import _web_fetch_tool

    assert _web_fetch_tool("claude-fable-5", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-opus-4-8", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-opus-5", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-sonnet-4-6", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-sonnet-5", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-sonnet-5-5", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-sonnet-5-6", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-opus-5-6", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-opus-4-8", 5)["name"] == "web_fetch"
    assert _web_fetch_tool("claude-haiku-5-5", 5)["type"] == "web_fetch_20260209"
    assert _web_fetch_tool("claude-haiku-4-5-20251001", 5) is None
    # max_uses clamped to >= 1 (the 0 = off decision is made at the call site).
    assert _web_fetch_tool("claude-opus-4-8", 0)["max_uses"] == 1
    assert _web_fetch_tool("claude-opus-4-8", 5)["max_uses"] == 5


def test_web_fetch_tool_bounds_per_fetch_content(monkeypatch):
    """The generous fetch budget (default 50/run) is safe only because each
    fetch's content is capped — one unbounded page must not blow the
    editorial context. 0 disables the cap."""
    from ai_news import config
    from ai_news.llm.provider import _web_fetch_tool

    assert config.ASSEMBLY_WEB_FETCH_MAX_USES == 50  # the 2026-08-05 raise
    tool = _web_fetch_tool("claude-fable-5", config.ASSEMBLY_WEB_FETCH_MAX_USES)
    assert tool["max_uses"] == 50
    assert tool["max_content_tokens"] == config.ASSEMBLY_WEB_FETCH_CONTENT_TOKENS > 0
    monkeypatch.setattr(config, "ASSEMBLY_WEB_FETCH_CONTENT_TOKENS", 0)
    assert "max_content_tokens" not in _web_fetch_tool("claude-fable-5", 50)


def test_model_max_tokens_is_the_model_ceiling():
    """Every call declares the model's full output ceiling — max_tokens must
    never be the limiter (tight budgets truncated scoring JSON live, and
    Mythos-class thinking spends from max_tokens). The ceiling must track the
    catalog: 128K for Fable/Mythos/Opus-4.6+/Sonnet-5/Haiku-5.5, 64K for
    Sonnet-4.6/Haiku-4.5 (the API rejects a max_tokens above the model's real
    limit)."""
    from ai_news.llm.provider import _model_max_tokens

    assert _model_max_tokens("claude-fable-5") == 128_000
    assert _model_max_tokens("claude-mythos-5") == 128_000
    assert _model_max_tokens("claude-opus-4-8") == 128_000
    assert _model_max_tokens("claude-opus-5") == 128_000
    assert _model_max_tokens("claude-sonnet-5") == 128_000
    assert _model_max_tokens("claude-sonnet-5-5") == 128_000
    assert _model_max_tokens("claude-sonnet-5-6") == 128_000
    assert _model_max_tokens("claude-opus-5-6") == 128_000
    assert _model_max_tokens("claude-sonnet-4-6") == 64_000
    assert _model_max_tokens("claude-haiku-5-5") == 128_000
    assert _model_max_tokens("claude-haiku-4-5-20251001") == 64_000


def _refusal_msg():
    from types import SimpleNamespace as NS

    return NS(content=[], stop_reason="refusal", stop_details=None)


def _pause_msg(container_id=None):
    """A fake response for a server-side tool turn that PAUSED mid-turn."""
    from types import SimpleNamespace as NS

    return NS(
        content=[NS(type="server_tool_use", id="srvtoolu_1", name="web_search")],
        stop_reason="pause_turn",
        container=NS(id=container_id) if container_id else None,
    )


async def test_create_checked_resumes_pause_turn_with_container():
    """A server-tool turn that pauses mid-turn is RESUMED, not treated as
    final: the continuation re-sends the conversation with the paused
    assistant content appended and echoes the response's container id back.
    The 20260209 tool revisions run code execution server-side, so a resume
    without ``container`` is a 400 ("container_id is required when there are
    pending tool uses generated by code execution with tools") — the error
    that held the 2026-07-04 digest."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg('{"ok": true}')
    ok.stop_reason = "end_turn"
    paused = _pause_msg("container_abc")
    prov.client.messages.create = AsyncMock(side_effect=[paused, ok])

    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp is ok
    calls = prov.client.messages.create.call_args_list
    assert len(calls) == 2
    # A pause is not a failure: the continuation stays on the SAME model.
    assert calls[1].kwargs["model"] == "claude-fable-5"
    # The container id rides on the continuation...
    assert calls[1].kwargs["container"] == "container_abc"
    # ...and the conversation grew by the paused assistant turn.
    msgs = calls[1].kwargs["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["content"] is paused.content
    # The first request carried no container param at all.
    assert "container" not in calls[0].kwargs


async def test_create_checked_returns_the_whole_paused_turn():
    """The API answers a pause_turn continuation with that segment's NEW
    blocks only (probed live 2026-11-07: none of the paused segment's block
    ids came back), so the returned response must carry the paused segments'
    content in front of the final one — the whole turn, as if it had never
    paused (LLM-2)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    think1 = NS(type="thinking", thinking="plan", signature="sig1")
    use1 = NS(type="server_tool_use", id="srvtoolu_1", name="web_search")
    paused = NS(content=[think1, use1], stop_reason="pause_turn",
                container=NS(id="container_abc"))
    result1 = NS(type="web_search_tool_result", tool_use_id="srvtoolu_1", content=[])
    answer = NS(type="text", text='{"ok": true}')
    final = NS(content=[result1, answer], stop_reason="end_turn", container=None)
    prov.client.messages.create = AsyncMock(side_effect=[paused, final])

    resp = await prov._create_checked(
        model="claude-fable-5", messages=[{"role": "user", "content": "hi"}],
    )
    assert resp.content == [think1, use1, result1, answer]
    assert resp.stop_reason == "end_turn"
    # The continuation itself still replayed just the paused segment.
    resumed = prov.client.messages.create.call_args_list[1].kwargs["messages"]
    assert resumed[1] == {"role": "assistant", "content": [think1, use1]}


async def test_run_tool_loop_replays_the_whole_paused_turn():
    """A turn that paused mid-search and then stopped for a CLIENT tool is
    replayed whole on the next request. Replaying only the final segment
    opens the assistant turn with a ``web_search_tool_result`` whose
    ``server_tool_use`` was in the paused segment — a guaranteed 400
    ("Each web_search_tool_result block must have a corresponding
    server_tool_use block before it", probed live 2026-11-07, LLM-2)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    use1 = NS(type="server_tool_use", id="srvtoolu_1", name="web_search")
    paused = NS(content=[use1], stop_reason="pause_turn", container=None)
    result1 = NS(type="web_search_tool_result", tool_use_id="srvtoolu_1", content=[])
    lookup = NS(type="tool_use", id="tu1", name="lookup", input={})
    tool_stop = NS(content=[result1, lookup], stop_reason="tool_use", container=None)
    done = _sync_msg('{"ok": true}')
    done.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(side_effect=[paused, tool_stop, done])

    async def _lookup(_args):
        return "found"

    resp = await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={"lookup": _lookup}, max_turns=4,
    )
    assert resp is done
    third = prov.client.messages.create.call_args_list[2].kwargs["messages"]
    assert [m["role"] for m in third] == ["user", "assistant", "user"]
    assert third[1]["content"] == [use1, result1, lookup]
    assert third[2]["content"][0]["tool_use_id"] == "tu1"


async def test_create_checked_pause_turn_gives_up_after_cap():
    """A turn that never finishes stops resuming after the cap and returns the
    paused (partial) response so the callers' degrade paths (stub assembly,
    held revise) take over — it must neither loop forever nor raise. A pause
    without a container (the older tool revision) resumes without the param."""
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import _MAX_PAUSE_TURN_CONTINUATIONS

    prov = ClaudeProvider(api_key="sk-ant-test")
    paused = _pause_msg()  # no container — plain (non-code-execution) pause
    prov.client.messages.create = AsyncMock(return_value=paused)

    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp is paused
    calls = prov.client.messages.create.call_args_list
    assert len(calls) == _MAX_PAUSE_TURN_CONTINUATIONS + 1
    assert all("container" not in c.kwargs for c in calls)
    # Each continuation appends one assistant turn to the conversation.
    assert len(calls[-1].kwargs["messages"]) == 1 + _MAX_PAUSE_TURN_CONTINUATIONS


async def test_run_tool_loop_exhausted_pause_is_terminal():
    """``_create_checked`` owns pause resumption; a pause_turn that still
    leaks back to the tool loop (resume cap exhausted) must exit the loop as
    terminal. The loop's old behaviour — replaying the assistant content
    WITHOUT the container id — was the exact 400 that held the 2026-07-04
    digest, so it must never replay a leaked pause."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    paused = _pause_msg("container_abc")
    prov._create_checked = AsyncMock(return_value=paused)

    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={},
        max_turns=4,
    )
    assert resp is paused
    prov._create_checked.assert_awaited_once()  # no container-less replay


async def test_run_tool_loop_exhausted_pause_skips_the_repairs():
    """A leaked (cap-exhausted) pause ends on pending server tool uses, so a
    repair continuation of it is an invalid request: the format repair used to
    400 on both models and file a misleading "unavailable" failover note. It
    returns as-is for the caller's parse to degrade (LLM-8)."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    paused = _pause_msg("container_abc")  # no text: not a JSON object
    prov._create_checked = AsyncMock(return_value=paused)

    resp = await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={}, max_turns=4, expect_json_object=True,
        recheck=lambda parsed: "anything missing?",
        length_check=lambda parsed: ["too long"],
    )
    assert resp is paused
    prov._create_checked.assert_awaited_once()  # no repair turn


def _client_tool_msg(container_id=None):
    """A fake response that stopped for a CLIENT tool after a server-side
    (code-execution-backed) search ran in a container."""
    from types import SimpleNamespace as NS

    return NS(
        content=[NS(type="tool_use", id="tu1", name="lookup", input={})],
        stop_reason="tool_use",
        container=NS(id=container_id) if container_id else None,
    )


async def test_run_tool_loop_threads_container_into_client_tool_continuation():
    """A turn that ran the 20260209 search tools (code execution, container)
    and then stopped for a client tool leaves pending code-execution tool uses
    in the replayed assistant content — the continuation must echo the
    response's container id or the API 400s ("container_id is required when
    there are pending tool uses generated by code execution with tools").
    This was the SECOND hold of the 2026-07-04 digest: the pause_turn resume
    fix didn't cover the client-tool continuation path."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    done = _sync_msg("done")
    done.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(
        side_effect=[_client_tool_msg("container_abc"), done]
    )

    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={"lookup": AsyncMock(return_value="found")},
        max_turns=4,
    )
    assert resp is done
    calls = prov._create_checked.call_args_list
    assert "container" not in calls[0].kwargs  # fresh turn: no container yet
    assert calls[1].kwargs["container"] == "container_abc"


async def test_run_tool_loop_replays_a_paused_turn_with_thinking_whole():
    """The Fable 5.2 side of LLM-2. The API answers a continuation with its new
    blocks only; the next request of the loop must replay the whole turn —
    paused segments first — or it has edited the history: the last segment's
    tool results lose the ``server_tool_use`` they answer (a 400 on any
    model), and on Fable 5.2 its thinking blocks fail the prefix check
    ("bound to a different conversation"), which this account first meets on
    that model. Driven through the real ``_create_checked``, which does the
    stitching."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    paused = _pause_msg("container_abc")
    resumed = NS(
        content=[NS(type="code_execution_tool_result", tool_use_id="srvtoolu_1"),
                 NS(type="thinking", thinking="", signature="sig"),
                 NS(type="tool_use", id="tu1", name="lookup", input={})],
        stop_reason="tool_use", container=None,
    )
    done = _sync_msg("done")
    done.stop_reason = "end_turn"
    # Read before the call: ``_create_checked`` stitches the turn into the
    # final segment's own ``content``.
    whole_turn = list(paused.content) + list(resumed.content)
    prov.client.messages.create = AsyncMock(side_effect=[paused, resumed, done])

    resp = await prov._run_tool_loop(
        model="claude-fable-5-2",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={"lookup": AsyncMock(return_value="found")},
        max_turns=4,
    )
    assert resp is done
    last = prov.client.messages.create.call_args_list[2].kwargs["messages"]
    assert [m["role"] for m in last] == ["user", "assistant", "user"]
    # One assistant turn: the paused segment, then the segment that finished it.
    assert last[1]["content"] == whole_turn
    assert last[2]["content"][0]["tool_use_id"] == "tu1"


async def test_run_tool_loop_json_repair_replays_the_whole_paused_turn():
    """The corrective continuations replay the whole turn too: a final answer
    that arrived as the last segment of a resumed pause and isn't a JSON
    object is re-asked with the paused segment still in front of it — and the
    re-emit's own reply, itself resumed from a pause, is appended whole for
    the tighten pass that follows."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    paused = _pause_msg("container_abc")
    prose = _sync_msg("Here is what I found, in prose.")
    prose.stop_reason = "end_turn"
    long_blurb = _sync_msg('{"blurb": "' + "x" * 50 + '"}')
    long_blurb.stop_reason = "end_turn"
    short = _sync_msg('{"blurb": "x"}')
    short.stop_reason = "end_turn"
    paused2 = _pause_msg("container_abc")
    # Read before the call: the stitch lands in each final segment's ``content``.
    first_turn = list(paused.content) + list(prose.content)
    reemit_turn = list(paused2.content) + list(long_blurb.content)
    prov.client.messages.create = AsyncMock(
        side_effect=[paused, prose, paused2, long_blurb, short])

    resp = await prov._run_tool_loop(
        model="claude-fable-5-2",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={},
        max_turns=4,
        expect_json_object=True,
        length_check=lambda parsed: (
            ["blurb is too long"] if len(parsed.get("blurb", "")) > 10 else []),
    )
    assert resp is short
    calls = prov.client.messages.create.call_args_list
    # The re-emit request: [user, assistant(paused + prose), user(re-emit)].
    reemit = calls[2].kwargs["messages"]
    assert [m["role"] for m in reemit] == ["user", "assistant", "user"]
    assert reemit[1]["content"] == first_turn
    # The tighten request carries the re-emit's whole turn as well.
    tighten = calls[4].kwargs["messages"]
    assert [m["role"] for m in tighten] == ["user", "assistant", "user", "assistant", "user"]
    assert tighten[3]["content"] == reemit_turn


async def test_create_checked_leaked_pause_returns_each_segment_once():
    """When the resume cap runs out, the response returned IS the last paused
    segment, with the ones before it stitched in front — each exactly once."""
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import _MAX_PAUSE_TURN_CONTINUATIONS

    prov = ClaudeProvider(api_key="sk-ant-test")
    segments = [_pause_msg("container_abc") for _ in range(_MAX_PAUSE_TURN_CONTINUATIONS + 1)]
    blocks = [b for seg in segments for b in seg.content]   # before the stitch
    prov.client.messages.create = AsyncMock(side_effect=segments)
    resp = await prov._create_checked(
        model="claude-fable-5-2",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp is segments[-1]
    assert resp.stop_reason == "pause_turn"
    assert resp.content == blocks


async def test_create_checked_stitches_the_accepted_attempt_only(monkeypatch):
    """The stitched turn is the ACCEPTED turn: one that paused and then
    refused is discarded, so its segments must not be glued onto the
    fallback's replacement turn."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _client_tool_msg()
    ok_blocks = list(ok.content)
    prov.client.messages.create = AsyncMock(
        side_effect=[_pause_msg("container_fable"), _refusal_msg(), ok]
    )
    resp = await prov._create_checked(
        model="claude-fable-5-2",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp is ok
    assert resp.content == ok_blocks

    # ...and an accepted resumed turn carries its paused segment in front.
    paused = _pause_msg("container_abc")
    ok2 = _client_tool_msg()
    ok2_blocks = list(ok2.content)
    prov.client.messages.create = AsyncMock(side_effect=[paused, ok2])
    resp = await prov._create_checked(
        model="claude-fable-5-2",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp.content == list(paused.content) + ok2_blocks


async def test_run_tool_loop_container_is_sticky_across_turns():
    """The container id is STICKY for the rest of the loop once seen: a later
    turn whose segment ran no code execution reports ``container=None``
    (verified live — e.g. a bare tool_use answer to a tool_result), but the
    replayed conversation still contains the EARLIER turn's code-execution
    tool uses, and the API rejects any container-less replay of them. Dropping
    the id on such a turn (the first version of this fix echoed only the
    previous response's container) was the THIRD hold of the 2026-07-04
    digest: the editor's second client-tool stop reset the id to None and the
    next request 400'd ("container_id is required when there are pending tool
    uses generated by code execution with tools")."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    done = _sync_msg("done")
    done.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(side_effect=[
        _client_tool_msg("container_abc"),
        _client_tool_msg(),  # no container on this response (no code exec ran)
        done,
    ])

    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={"lookup": AsyncMock(return_value="found")},
        max_turns=4,
    )
    assert resp is done
    calls = prov._create_checked.call_args_list
    assert calls[1].kwargs["container"] == "container_abc"
    assert calls[2].kwargs["container"] == "container_abc"  # sticky, not dropped


async def test_run_tool_loop_container_updates_when_a_new_one_appears():
    """Sticky must not mean stale: when a later response reports a (new)
    container id, the continuation echoes THAT id, not the first one seen."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    done = _sync_msg("done")
    done.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(side_effect=[
        _client_tool_msg("container_abc"),
        _client_tool_msg("container_def"),  # fresh code exec, new container
        done,
    ])

    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={"lookup": AsyncMock(return_value="found")},
        max_turns=4,
    )
    assert resp is done
    calls = prov._create_checked.call_args_list
    assert calls[1].kwargs["container"] == "container_abc"
    assert calls[2].kwargs["container"] == "container_def"


async def test_create_checked_reports_pause_container_to_loop_state():
    """A container learned INSIDE ``_create_checked`` (here: a pause segment's)
    must be surfaced via ``loop_state`` even when the FINAL response reports
    ``container=None`` — the tool loop can only echo what it can see. This
    was one half of the gap that held the 2026-07-17 digest."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    done = _client_tool_msg()  # final segment: no container reported
    prov.client.messages.create = AsyncMock(
        side_effect=[_pause_msg("container_abc"), done]
    )

    state: dict = {}
    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
        loop_state=state,
    )
    assert resp is done
    assert state["container_id"] == "container_abc"
    assert state["model"] == "claude-fable-5"


async def test_create_checked_reports_failover_model_and_container(monkeypatch):
    """A refusal failover's replacement turn runs its code execution entirely
    inside ``_create_checked`` — the caller must learn both the fallback's
    container AND that the fallback produced the response. The 2026-07-17
    digest was held exactly here: Fable 5 web-searched then refused ('bio'),
    its container-bearing response was rightly discarded, and the loop's
    sticky container stayed None, so the next continuation 400'd
    ("container_id is required when there are pending tool uses generated by
    code execution with tools") on both models."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _client_tool_msg("container_opus")
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), ok])

    state: dict = {}
    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
        loop_state=state,
    )
    assert resp is ok
    assert state["container_id"] == "container_opus"
    assert state["model"] == "claude-opus-4-8"


async def test_create_checked_discarded_attempt_container_never_leaks(monkeypatch):
    """A DISCARDED attempt's container must not survive into the failover's
    conversation: if Fable's refused turn ran code execution (a container) and
    the Opus replacement turn ran none, ``loop_state`` must NOT still carry the
    Fable container — echoing it on the next continuation is an
    invalid-container 400 the "container_id is required" restart backstop
    doesn't catch."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    # Fable: pause with a container, then the resumed turn refuses; Opus
    # redoes the turn with NO code execution at all.
    ok = _client_tool_msg()
    prov.client.messages.create = AsyncMock(
        side_effect=[_pause_msg("container_fable"), _refusal_msg(), ok]
    )

    state: dict = {}
    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
        loop_state=state,
    )
    assert resp is ok
    assert "container_id" not in state
    assert state["model"] == "claude-opus-4-8"


async def test_run_tool_loop_uses_loop_state_container_and_model():
    """The loop folds ``loop_state`` into its stickies: a container learned
    inside ``_create_checked`` rides the next continuation even when no
    response the loop saw reported one, and after a mid-loop failover the
    REST of the loop stays on the fallback model (bouncing back replays the
    fallback's signed thinking blocks to a different model and re-runs the
    refusal gauntlet every iteration)."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    done = _sync_msg("done")
    done.stop_reason = "end_turn"
    calls: list[dict] = []

    async def fake_create(**kw):
        calls.append(kw)
        if len(calls) == 1:
            kw["loop_state"]["container_id"] = "container_abc"
            kw["loop_state"]["model"] = "claude-opus-4-8"
            return _client_tool_msg()  # the response itself reports nothing
        return done

    prov._create_checked = fake_create
    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={"lookup": AsyncMock(return_value="found")},
        max_turns=4,
    )
    assert resp is done
    assert "container" not in calls[0]
    assert calls[0]["model"] == "claude-fable-5"
    assert calls[1]["container"] == "container_abc"
    assert calls[1]["model"] == "claude-opus-4-8"


async def test_run_tool_loop_restarts_once_on_container_400():
    """Backstop: a continuation still rejected with the container-id 400 (a
    variant the threading doesn't cover) poisons the conversation — no request
    replaying it can succeed — so the loop restarts the whole pass ONCE from
    the original messages (fresh conversation, fresh container) instead of
    the digest being held for a human."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    done = _sync_msg("done")
    done.stop_reason = "end_turn"
    responses = [
        _client_tool_msg("container_abc"),
        _container_400(),                   # the poisoned continuation
        _client_tool_msg("container_def"),  # restarted pass, fresh container
        done,
    ]
    # Snapshot per call — the loop keeps mutating the messages list it passes,
    # so a plain AsyncMock's recorded args alias the final state.
    seen: list[dict] = []

    async def fake_create(**kw):
        seen.append({
            "roles": [m["role"] for m in kw["messages"]],
            "container": kw.get("container"),
        })
        out = responses[len(seen) - 1]
        if isinstance(out, Exception):
            raise out
        return out

    prov._create_checked = fake_create
    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={"lookup": AsyncMock(return_value="found")},
        max_turns=4,
    )
    assert resp is done
    assert len(seen) == 4
    # The restart began from the ORIGINAL messages with no stale container.
    assert seen[2] == {"roles": ["user"], "container": None}
    # The second (restarted) pass threads its own fresh container.
    assert seen[3]["container"] == "container_def"


async def test_run_tool_loop_other_api_errors_do_not_restart():
    """Only the container-id 400 triggers the restart backstop — any other
    APIError propagates immediately so the callers' degrade paths (stub
    assembly, held revise) take over without a redundant multi-minute redo."""
    from unittest.mock import AsyncMock

    import pytest
    from anthropic import APIError

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._create_checked = AsyncMock(side_effect=_api_error())

    with pytest.raises(APIError):
        await prov._run_tool_loop(
            model="claude-fable-5",
            system="s",
            tools=[],
            messages=[{"role": "user", "content": "hi"}],
            dispatch={},
            max_turns=4,
        )
    prov._create_checked.assert_awaited_once()


async def test_run_tool_loop_json_repair_re_asks_once():
    """``expect_json_object=True``: a terminal response whose text is not a
    JSON object gets ONE corrective continuation — same conversation plus the
    re-emit user message, ``tool_choice: none``, sticky container seeded (the
    replayed content may hold code-execution tool uses) — instead of the whole
    multi-minute editorial pass being thrown away. This is the 2026-07-04
    digest's FOURTH hold ("revise response was not a JSON object")."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    bad = _sync_msg("Here are my findings as a list: [1, 2]")
    bad.stop_reason = "end_turn"
    bad.container = None
    good = _sync_msg('{"subject": "Digest: x"}')
    good.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(side_effect=[
        _client_tool_msg("container_abc"),  # search turn: code exec ran
        bad,                                # answered, but not a JSON object
        good,                               # the repair re-emit
    ])

    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={"lookup": AsyncMock(return_value="found")},
        max_turns=4,
        expect_json_object=True,
    )
    assert resp is good
    calls = prov._create_checked.call_args_list
    assert len(calls) == 3
    repair = calls[2]
    assert repair.kwargs["tool_choice"] == {"type": "none"}
    assert repair.kwargs["container"] == "container_abc"  # sticky through repair
    msgs = repair.kwargs["messages"]
    assert msgs[-2] == {"role": "assistant", "content": bad.content}
    assert "ONLY the single JSON object" in msgs[-1]["content"]


async def test_run_tool_loop_re_emit_cut_off_at_max_tokens_raises():
    """Reviewer finding, #935: the final reply stops at max_tokens, the one
    re-ask fires, and the re-emit stops at max_tokens too, with text that
    PARSES. The callers read the text, not stop_reason, so the loop used to
    hand them a cut-off answer as the whole one. It now raises into their
    degrade paths (stub assembly, held revise, omitted section)."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    first = _sync_msg('{"subject": "Digest: x", "items": [{"item_id": "1"}]}')
    first.stop_reason = "max_tokens"
    again = _sync_msg('{"subject": "Digest: x", "items": [{"item_id": "1"}]}')
    again.stop_reason = "max_tokens"
    prov._create_checked = AsyncMock(side_effect=[first, again])
    with pytest.raises(RuntimeError, match="re-emit stopped at max_tokens"):
        await prov._run_tool_loop(
            model="claude-fable-5", system="s", tools=[], dispatch={},
            messages=[{"role": "user", "content": "hi"}], max_turns=4,
            expect_json_object=True,
        )
    assert prov._create_checked.await_count == 2  # one re-ask, not a loop

    # A re-emit that finishes is taken as before.
    good = _sync_msg('{"subject": "Digest: x"}')
    good.stop_reason = "end_turn"
    first2 = _sync_msg('{"subject": "Digest: x"}')
    first2.stop_reason = "max_tokens"
    prov._create_checked = AsyncMock(side_effect=[first2, good])
    resp = await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "hi"}], max_turns=4,
        expect_json_object=True,
    )
    assert resp is good


def _empty_turn(output_tokens=526):
    """The production shape of an empty turn (2026-12-12 assembly): one
    thinking block, no text, ``end_turn``."""
    from types import SimpleNamespace as NS

    return NS(content=[NS(type="thinking", thinking="", signature="sig")],
              stop_reason="end_turn", container=None,
              usage=NS(output_tokens=output_tokens))


async def test_an_empty_re_ask_is_asked_a_second_time(caplog):
    """19 empty turns from 2026-11-21 to 12-18 (3, then 5, then 11 a week),
    each answered by the one re-ask; a second empty turn at assembly would
    have meant the stub and a held edition. The maintainer's yes,
    2026-12-19: an empty re-ask is asked once more, the same words."""
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test")
    first, again = _empty_turn(), _empty_turn(214)
    good = _sync_msg('{"subject": "Digest: x"}')
    good.stop_reason = "end_turn"
    tight = _sync_msg('{"subject": "Digest: y"}')
    tight.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(side_effect=[first, again, good, tight])
    with caplog.at_level("WARNING", logger="ai_news.llm.provider"):
        await prov._run_tool_loop(
            model="claude-fable-5-2", system="s", tools=[], dispatch={},
            messages=[{"role": "user", "content": "hi"}], max_turns=4,
            expect_json_object=True,
            # One length complaint: the tighten turn must continue the
            # conversation that holds BOTH re-asks and the good answer.
            length_check=lambda parsed: ["subject is too long"] if "x" in parsed["subject"] else [],
        )
    calls = prov._create_checked.call_args_list
    assert len(calls) == 4
    tighten = calls[3].kwargs["messages"]
    assert [m["role"] for m in tighten] == ["user", "assistant", "user", "assistant", "user",
                                            "assistant", "user"]
    assert tighten[5]["content"] == good.content
    second = calls[2].kwargs
    assert second["tool_choice"] == {"type": "none"}
    msgs = second["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"] == first.content and msgs[3]["content"] == again.content
    assert msgs[2]["content"] == msgs[4]["content"] == provider_mod._JSON_REEMIT_PROMPT
    assert caplog.text.count("asking the model to re-emit") == 1
    assert ("tool-loop re-emit is not a JSON object either: an empty turn again; asking"
            " the model a second time (stop_reason=end_turn blocks={'thinking': 1}"
            " output_tokens=214 text_len=0)") in caplog.text


async def test_two_re_asks_at_most_and_only_after_an_empty_one():
    """Empty three times: two re-asks, then the caller's degrade path.
    Prose after the first re-ask: no second one."""
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._create_checked = AsyncMock(side_effect=[_empty_turn(), _empty_turn(), _empty_turn()])
    resp = await prov._run_tool_loop(
        model="claude-fable-5-2", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "hi"}], max_turns=4, expect_json_object=True,
    )
    assert prov._create_checked.await_count == 3
    assert provider_mod._json_object_problem(resp) is not None   # the caller's parse raises

    prose = _sync_msg("I have finished my research.")
    prose.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(side_effect=[_empty_turn(), prose])
    resp = await prov._run_tool_loop(
        model="claude-fable-5-2", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "hi"}], max_turns=4, expect_json_object=True,
    )
    assert resp is prose and prov._create_checked.await_count == 2

    # An empty re-ask that did not END (a leaked pause) is not asked again: it
    # raises, like every re-ask that did not finish, into the same degrade path.
    paused = _empty_turn()
    paused.stop_reason = "pause_turn"
    prov._create_checked = AsyncMock(side_effect=[_empty_turn(), paused])
    with pytest.raises(RuntimeError, match="re-emit stopped at pause_turn"):
        await prov._run_tool_loop(
            model="claude-fable-5-2", system="s", tools=[], dispatch={},
            messages=[{"role": "user", "content": "hi"}], max_turns=4,
            expect_json_object=True,
        )
    assert prov._create_checked.await_count == 2

    # A second re-ask cut off at max_tokens raises like the first would.
    cut = _sync_msg('{"subject": "x"')
    cut.stop_reason = "max_tokens"
    prov._create_checked = AsyncMock(side_effect=[_empty_turn(), _empty_turn(), cut])
    with pytest.raises(RuntimeError, match="re-emit stopped at max_tokens"):
        await prov._run_tool_loop(
            model="claude-fable-5-2", system="s", tools=[], dispatch={},
            messages=[{"role": "user", "content": "hi"}], max_turns=4,
            expect_json_object=True,
        )


async def test_assembly_survives_two_empty_turns_in_a_row(monkeypatch):
    """Through a real caller: the edition is the editor's, not the stub."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)  # the tool-loop path
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    good = _sync_msg(_ASM_JSON)
    good.stop_reason = "end_turn"
    good.container = None
    prov._create_checked = AsyncMock(side_effect=[_empty_turn(), _empty_turn(), good])
    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]
    assert res.items[0].blurb == "why it matters"   # the editor's blurb, not the stub's


async def test_assemble_degrades_to_the_stub_when_the_re_emit_is_cut_off_too(monkeypatch):
    """The same case through a real caller: the cut-off, parseable re-emit is
    not used; the deterministic stub ships with its anomaly note."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)  # the tool-loop path
    drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(
        side_effect=[_cut_off_msg(_ASM_JSON), _cut_off_msg(_ASM_JSON)])
    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]
    assert res.items[0].blurb != "why it matters"  # the cut-off reply's blurb
    assert any(n["stage"] == "assembly" for n in drain_anomalies())


async def test_run_tool_loop_json_repair_not_triggered_when_object_present():
    """A terminal response that already carries the JSON object (even wrapped
    in prose) returns as-is — no extra request."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg('After checking, here it is: {"subject": "Digest: x"}')
    ok.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(return_value=ok)

    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={},
        max_turns=4,
        expect_json_object=True,
    )
    assert resp is ok
    prov._create_checked.assert_awaited_once()


async def test_run_tool_loop_json_repair_failure_returns_for_caller_degrade():
    """A repair that STILL isn't a JSON object is returned as-is: the caller's
    parse raises (now with response diagnostics in the message) and its degrade
    path — stub assembly / held revise / omitted check-in — takes over."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    bad = _sync_msg("no json here")
    bad.stop_reason = "end_turn"
    still_bad = _sync_msg("[]")
    still_bad.stop_reason = "end_turn"
    prov._create_checked = AsyncMock(side_effect=[bad, still_bad])

    resp = await prov._run_tool_loop(
        model="claude-fable-5",
        system="s",
        tools=[],
        messages=[{"role": "user", "content": "hi"}],
        dispatch={},
        max_turns=4,
        expect_json_object=True,
    )
    assert resp is still_bad
    assert prov._create_checked.await_count == 2


def test_response_diagnostics_describes_the_response():
    from types import SimpleNamespace as NS

    resp = NS(
        content=[NS(type="thinking"), NS(type="text", text="oops [1]")],
        stop_reason="max_tokens",
        usage=NS(output_tokens=131072),
    )
    diag = _response_diagnostics(resp)
    assert "stop_reason=max_tokens" in diag
    assert "output_tokens=131072" in diag
    assert "text_len=8" in diag
    assert "text_head" not in diag  # excerpt only on request (journal logs)
    full = _response_diagnostics(resp, excerpt=True)
    assert "text_head='oops [1]'" in full


async def test_create_checked_seed_container_rides_failover(monkeypatch):
    """A caller-seeded container (a tool-loop continuation) rides every
    attempt for that conversation — including the outage failover, which
    replays the SAME messages and would hit the identical 400 without it."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg("done")
    ok.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(side_effect=[_api_error(), ok])

    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
        container="container_abc",
    )
    assert resp is ok
    calls = prov.client.messages.create.call_args_list
    assert calls[0].kwargs["container"] == "container_abc"
    assert calls[1].kwargs["model"] == "claude-opus-4-8"
    assert calls[1].kwargs["container"] == "container_abc"


async def test_create_checked_pause_then_refusal_still_fails_over(monkeypatch):
    """Refusal failover applies to the FINISHED turn: a pause resumes on the
    same model, and only the resumed turn's refusal triggers the fallback —
    which restarts from the original conversation (no stale container or
    paused content from the primary's turn)."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg("done")
    ok.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(
        side_effect=[_pause_msg("c1"), _refusal_msg(), ok]
    )

    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp is ok
    calls = prov.client.messages.create.call_args_list
    assert calls[1].kwargs["container"] == "c1"          # the resume
    assert calls[2].kwargs["model"] == "claude-opus-4-8"  # the failover
    assert [m["role"] for m in calls[2].kwargs["messages"]] == ["user"]
    assert "container" not in calls[2].kwargs


async def test_create_checked_retries_refusal_on_fallback(monkeypatch):
    """A protected-model refusal retries once on ASSEMBLY_FALLBACK_MODEL; the
    fallback's answer is returned."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg('{"ok": true}')
    ok.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), ok])

    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp is ok
    calls = prov.client.messages.create.call_args_list
    assert calls[0].kwargs["model"] == "claude-fable-5"
    assert calls[0].kwargs["max_tokens"] == 128_000  # the model ceiling, always
    assert calls[0].kwargs["timeout"] > 0   # explicit timeout suppresses the
    assert calls[1].kwargs["timeout"] > 0   # SDK's no-streaming guard
    assert calls[1].kwargs["model"] == "claude-opus-4-8"
    assert calls[1].kwargs["max_tokens"] == 128_000


async def test_create_checked_raises_when_fallback_also_refuses(monkeypatch):
    """Both models refusing raises — callers' degrade paths (stub assembly,
    held revise) take over rather than shipping an empty response."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), _refusal_msg()])

    # Its own class (the tool loop's picture resend reads it), still a
    # RuntimeError for every degrade path that read it before.
    from ai_news.llm.provider import ModelRefusedError
    assert issubclass(ModelRefusedError, RuntimeError)
    with pytest.raises(ModelRefusedError, match="also refused"):
        await prov._create_checked(
            model="claude-fable-5",
            messages=[{"role": "user", "content": "hi"}],
        )
    # With no fallback to ask (the primary IS the fallback), the same class.
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg()])
    with pytest.raises(ModelRefusedError, match="model claude-opus-4-8 refused"):
        await prov._create_checked(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
        )


def _api_error():
    """A transport-level outage from the Anthropic client (an ``APIError``
    subclass) that reaches ``_create_checked``'s failover on its FIRST raise:
    a timeout, which is never retried (LLM-3). The retried kinds (429, 5xx,
    a dropped connection) are covered by the ``_retry_transient`` tests."""
    import httpx
    from anthropic import APITimeoutError

    return APITimeoutError(
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )


def _container_400():
    """The REAL shape of the container-id rejection: a ``BadRequestError``
    (``APIStatusError`` subclass, ``status_code=400``) whose body carries the
    API's message — the restart backstop keys on BOTH, so the fake must be
    faithful (a connection error with the words stuffed in wouldn't be)."""
    import httpx
    from anthropic import BadRequestError

    body = {"type": "error", "error": {
        "type": "invalid_request_error",
        "message": "container_id is required when there are pending tool"
                   " uses generated by code execution with tools.",
    }}
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx.Response(400, request=req, json=body),
        body=body,
    )


async def test_create_checked_fails_over_to_fallback_on_outage(monkeypatch):
    """When the primary editorial model is unavailable (an APIError after our
    own transient retries, or a timeout), the call fails over to ASSEMBLY_FALLBACK_MODEL — a Fable
    5 outage keeps editorial quality instead of degrading straight to stub. The
    fallback declares its own output ceiling."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg('{"ok": true}')
    ok.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(side_effect=[_api_error(), ok])

    resp = await prov._create_checked(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp is ok
    calls = prov.client.messages.create.call_args_list
    assert calls[0].kwargs["model"] == "claude-fable-5"
    assert calls[1].kwargs["model"] == "claude-opus-4-8"
    assert calls[1].kwargs["max_tokens"] == 128_000  # ceiling re-scaled for the fallback


@pytest.mark.parametrize("make, label", [
    (lambda: _status_error(400), "HTTP 400"),
    (_api_error, "timed out"),
])
async def test_create_checked_failover_note_names_the_failure(monkeypatch, make, label):
    """Any non-account APIError fails over, a deterministic 400 included (it
    may be model-specific), and the reviewer-visible note says what happened —
    it used to call a 400 "unavailable" (LLM-7)."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg("fine")
    prov.client.messages.create = AsyncMock(side_effect=[make(), ok])

    assert await prov._create_checked(
        model="claude-opus-5-5", messages=[{"role": "user", "content": "hi"}]) is ok
    notes = [n["message"] for n in drain_anomalies()]
    assert notes == [f"claude-opus-5-5 failed ({label}); failed over to claude-opus-4-8"]


async def test_create_checked_outage_propagates_when_fallback_also_down(monkeypatch):
    """If the fallback is *also* unavailable, the APIError propagates so the
    caller's degrade path (stub assembly / held revise) takes over rather than
    the run hanging on a dead model."""
    from unittest.mock import AsyncMock

    from anthropic import APIError

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=[_api_error(), _api_error()])

    with pytest.raises(APIError):
        await prov._create_checked(
            model="claude-fable-5",
            messages=[{"role": "user", "content": "hi"}],
        )


async def test_create_checked_no_self_failover_when_primary_is_fallback(monkeypatch):
    """An outage on a primary that already IS the fallback (e.g. the Opus search
    stage) has nothing to fail over to — the error propagates after our own
    transient retries, with no pointless second attempt on the same model."""
    from unittest.mock import AsyncMock

    from anthropic import APIError

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=_api_error())

    with pytest.raises(APIError):
        await prov._create_checked(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
        )
    prov.client.messages.create.assert_awaited_once()


async def test_create_checked_rederives_effort_tools_addendum_for_fallback(monkeypatch):
    """On failover, output_config (effort), the web_fetch tool, and its
    system-prompt addendum are all re-derived for the target — a fallback that
    supports none of them (Haiku) gets none, instead of a 400 (effort) or being
    told about a web_fetch tool it lacks."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm import prompts
    from ai_news.llm.provider import _web_fetch_tool, _web_search_tool

    # A fallback that supports NEITHER effort NOR web_fetch.
    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg('{"ok": true}')
    ok.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), ok])

    system = [{
        "type": "text",
        "text": "EDITOR INSTRUCTIONS." + prompts.ASSEMBLY_EDITOR_FETCH_ADDENDUM,
        "cache_control": {"type": "ephemeral"},
    }]
    await prov._create_checked(
        model="claude-fable-5",
        system=system,
        tools=[_web_search_tool("claude-fable-5", 4),
               _web_fetch_tool("claude-fable-5", 5)],
        messages=[{"role": "user", "content": "hi"}],
        output_config={"effort": "xhigh"},
    )
    primary, fb = prov.client.messages.create.call_args_list
    # Primary (Fable) carried everything.
    assert primary.kwargs["output_config"] == {"effort": "xhigh"}
    assert {t["name"] for t in primary.kwargs["tools"]} == {"web_search", "web_fetch"}
    assert prompts.ASSEMBLY_EDITOR_FETCH_ADDENDUM in primary.kwargs["system"][0]["text"]
    # Fallback (Haiku): effort dropped, web_fetch dropped, addendum stripped,
    # web_search downgraded to the revision Haiku accepts. cache_control kept.
    assert "output_config" not in fb.kwargs
    assert [t["name"] for t in fb.kwargs["tools"]] == ["web_search"]
    assert fb.kwargs["tools"][0]["type"] == "web_search_20250305"
    assert prompts.ASSEMBLY_EDITOR_FETCH_ADDENDUM not in fb.kwargs["system"][0]["text"]
    assert fb.kwargs["system"][0]["text"] == "EDITOR INSTRUCTIONS."
    assert fb.kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}


async def test_create_checked_keeps_effort_and_web_fetch_for_supporting_fallback(monkeypatch):
    """The default fallback (Opus) supports both effort and web_fetch, so they
    carry through unchanged — the re-derivation only strips for a model that
    can't accept them."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm import prompts
    from ai_news.llm.provider import _web_fetch_tool

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg('{"ok": true}')
    ok.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), ok])

    system = [{"type": "text",
               "text": "EDITOR." + prompts.ASSEMBLY_EDITOR_FETCH_ADDENDUM}]
    await prov._create_checked(
        model="claude-fable-5",
        system=system,
        tools=[_web_fetch_tool("claude-fable-5", 5)],
        messages=[{"role": "user", "content": "hi"}],
        output_config={"effort": "xhigh"},
    )
    fb = prov.client.messages.create.call_args_list[1]
    assert fb.kwargs["output_config"] == {"effort": "xhigh"}
    assert [t["name"] for t in fb.kwargs["tools"]] == ["web_fetch"]
    assert prompts.ASSEMBLY_EDITOR_FETCH_ADDENDUM in fb.kwargs["system"][0]["text"]


def test_strip_fetch_addendum_handles_both_system_shapes():
    """The helper strips the addendum from either the plain-string or the
    content-block-list system shape, preserves other block keys, and no-ops when
    the addendum is absent (e.g. revise's system)."""
    from ai_news.llm import prompts
    from ai_news.llm.provider import _strip_fetch_addendum

    add = prompts.ASSEMBLY_EDITOR_FETCH_ADDENDUM
    assert _strip_fetch_addendum("BASE" + add) == "BASE"
    out = _strip_fetch_addendum(
        [{"type": "text", "text": "BASE" + add, "cache_control": {"x": 1}}]
    )
    assert out[0]["text"] == "BASE"
    assert out[0]["cache_control"] == {"x": 1}
    assert _strip_fetch_addendum("no addendum here") == "no addendum here"


async def test_claude_assemble_survives_primary_outage_via_failover(monkeypatch):
    """The marquee case: the primary editorial model is fully down, so assembly
    fails over to Opus and STILL ships a real editorial digest (subject "Digest:
    S"), not the deterministic stub. The fallback call re-derives the web_search
    tool for Opus (the newer revision)."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.assembly_model = "claude-fable-5"  # the down primary editorial model
    good = _sync_msg('{"subject": "S", "intro": "i", "items": [{"item_id": "a", "blurb": "kept"}]}')
    good.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(side_effect=[_api_error(), good])

    cands = [AssembleCandidate("a", "Top eval", "https://u1", "alignment", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)

    assert res.subject == "Digest: S"  # the failover's editorial output, not the stub
    assert [i.item_id for i in res.items] == ["a"]
    calls = prov.client.messages.create.call_args_list
    assert calls[0].kwargs["model"] == "claude-fable-5"
    assert calls[1].kwargs["model"] == "claude-opus-4-8"
    # web_search re-derived for the Opus fallback (the newer dynamic revision).
    assert calls[1].kwargs["tools"][0]["type"] == "web_search_20260209"
    assert calls[1].kwargs["tools"][0]["name"] == "web_search"


async def test_claude_assemble_editor_search_path(monkeypatch):
    """With ASSEMBLY_WEB_SEARCH on, assembly is a synchronous tool-using call
    (never batched) and may add editor-found items: item_id null + a real URL.
    Unsourced/duplicate/over-cap additions are dropped in code."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    monkeypatch.setattr(config, "ASSEMBLY_MAX_NEW_ITEMS", 1)
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)  # batch must be ignored
    prov.client.messages.batches.create = AsyncMock(side_effect=AssertionError("must not batch"))
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"subject": "S", "intro": "i", "items": ['
        '{"item_id": "a", "blurb": "kept"},'
        '{"item_id": null, "blurb": "found", "title": "New org", '
        ' "url": "https://example.org/launch", "summary": "s", "source_name": "Example"},'
        '{"item_id": null, "blurb": "dup", "title": "Dup", "url": "https://example.org/launch"},'
        '{"item_id": null, "blurb": "unsourced", "title": "NoUrl"},'
        '{"item_id": "ghost", "blurb": "unknown id"}]}'
    ))

    cands = [AssembleCandidate("a", "Top eval", "https://u1", "alignment", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)

    # The tool-using call carried web_search and went through messages.create.
    kwargs = prov.client.messages.create.call_args.kwargs
    assert kwargs["tools"][0]["name"] == "web_search"
    assert "Editor's web check" in kwargs["system"][0]["text"]
    # Kept: the pool item + exactly one valid new item (dup URL + unsourced +
    # unknown-id entries dropped; cap of 1 enforced).
    assert [(i.item_id, i.url) for i in res.items] == [
        ("a", None), (None, "https://example.org/launch"),
    ]
    assert res.items[1].title == "New org"


async def test_claude_assemble_editor_search_refusal_degrades_to_stub(monkeypatch):
    """Primary + fallback both refusing must not abort the run — the
    deterministic stub assembly still ships a digest."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), _refusal_msg()])

    cands = [AssembleCandidate("a", "Top eval", "https://u1", "alignment", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]  # stub fallback shipped


async def test_claude_assemble_ignores_additions_when_search_off(monkeypatch):
    """Without the web check the editor has no search channel, so an
    item_id-null entry can't have a verified URL — it must be dropped."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", False)
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"subject": "S", "intro": "i", "items": ['
        '{"item_id": "a", "blurb": "kept"},'
        '{"item_id": null, "blurb": "found", "title": "New", "url": "https://example.org/x"}]}'
    ))

    cands = [AssembleCandidate("a", "Top eval", "https://u1", "alignment", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [(i.item_id, i.url) for i in res.items] == [("a", None)]


async def test_create_checked_rederives_search_tool_for_fallback(monkeypatch):
    """The refusal retry must re-pick the web_search tool REVISION for the
    fallback model — a fallback without the newer revision (e.g. Haiku) would
    otherwise 400 on the primary's tool type and the retry could never work."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm.provider import _web_search_tool

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg('{"ok": true}')
    ok.stop_reason = "end_turn"
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), ok])

    await prov._create_checked(
        model="claude-fable-5",
        tools=[_web_search_tool("claude-fable-5", 4)],
        messages=[{"role": "user", "content": "hi"}],
    )
    calls = prov.client.messages.create.call_args_list
    assert calls[0].kwargs["tools"][0]["type"] == "web_search_20260209"
    fallback_tool = calls[1].kwargs["tools"][0]
    assert fallback_tool["type"] == "web_search_20250305"  # re-derived for Haiku
    assert fallback_tool["max_uses"] == 4                  # budget preserved


# --- ClaudeProvider: vibes (the closing column) ------------------------------


async def test_claude_scoring_ignores_legacy_lighter_side_flag():
    """The Lighter Side was dropped 2026-08-08: a scorer that still emits the
    old "lighter_side" boolean parses fine and the flag goes nowhere."""
    p = ClaudeProvider.__new__(ClaudeProvider)  # parse helper needs no client
    group = [ScoreInput(item_id="a", title="fun tweet", url="u1", summary="", source_name="s")]
    text = (
        '[{"item_id": "a", "relevance_score": 12, "relevance_reason": "fun",'
        '  "categories": {}, "lighter_side": true}]'
    )
    out = {r.item_id: r for r in p._parse_score_group(group, text)}
    assert not hasattr(out["a"], "lighter_side")
    assert out["a"].relevance_score == 12


async def test_claude_scoring_parses_author_affiliation():
    """The scorer's optional "author_affiliation" lands on ScoreResult (clamped);
    absent/empty -> None."""
    p = ClaudeProvider.__new__(ClaudeProvider)
    group = [ScoreInput(item_id="a", title="paper", url="u1", summary="", source_name="s"),
             ScoreInput(item_id="b", title="news", url="u2", summary="", source_name="s")]
    text = (
        '[{"item_id": "a", "relevance_score": 70, "relevance_reason": "r",'
        '  "categories": {}, "author_affiliation": "UK AISI"},'
        ' {"item_id": "b", "relevance_score": 80, "relevance_reason": "r",'
        '  "categories": {}, "author_affiliation": null}]'
    )
    out = {r.item_id: r for r in p._parse_score_group(group, text)}
    assert out["a"].author_affiliation == "UK AISI"
    assert out["b"].author_affiliation is None


async def test_claude_assemble_ignores_leftover_vibes_and_lighter_side():
    """Neither closing section is the assembly call's any more: a leftover
    "vibes" field (the column has its own call since 2026-09-27) or
    "lighter_side" field (dropped 2026-08-08) from an older model transcript
    is simply ignored."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._complete = AsyncMock(return_value=(
        '{"subject": "S", "intro": "i",'
        ' "items": [{"item_id": "a", "blurb": "b"}],'
        ' "vibes": "Para one.\\n\\nPara two with a take.",'
        ' "lighter_side": {"item_id": "a", "blurb": "ignored"}}'
    ))
    cands = [AssembleCandidate("a", "T", "u", "s", "S", relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]
    assert not hasattr(res, "vibes")
    assert not hasattr(res, "lighter_side")


async def test_stub_writes_no_vibes():
    """The deterministic stub writes no column (the section is simply left out)."""
    from ai_news.llm.provider import VibesInput

    res = await StubProvider().write_vibes(VibesInput(edition_block="EDITION"))
    assert res.text == "" and res.spans is None


async def test_claude_assemble_attaches_web_fetch_for_capable_model(monkeypatch):
    """On a fetch-capable editorial model the assemble call carries BOTH the
    web_search and web_fetch tools, and the system prompt gains the read-the-
    article addendum so the editor knows it may open candidate URLs."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    monkeypatch.setattr(config, "ASSEMBLY_WEB_FETCH_MAX_USES", 5)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.assembly_model = "claude-opus-4-8"  # a model that supports web_fetch
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"subject": "S", "intro": "i", "items": [{"item_id": "a", "blurb": "kept"}]}'
    ))

    cands = [AssembleCandidate("a", "Top eval", "https://u1", "alignment", "S", relevance_score=90)]
    await prov.assemble(cands, recent=[], target=5)

    kwargs = prov.client.messages.create.call_args.kwargs
    by_name = {t["name"]: t for t in kwargs["tools"]}
    assert by_name["web_search"]["type"] == "web_search_20260209"
    assert by_name["web_fetch"]["type"] == "web_fetch_20260209"
    assert by_name["web_fetch"]["max_uses"] == 5
    assert "Reading the full article" in kwargs["system"][0]["text"]


async def test_claude_assemble_omits_web_fetch_for_haiku(monkeypatch):
    """The default dev/test editorial model (Haiku) doesn't get web_fetch — the
    editor's search still works, but no unsupported tool type is sent, and the
    fetch addendum is absent."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.assembly_model = "claude-haiku-4-5-20251001"
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"subject": "S", "intro": "i", "items": [{"item_id": "a", "blurb": "kept"}]}'
    ))

    cands = [AssembleCandidate("a", "Top eval", "https://u1", "alignment", "S", relevance_score=90)]
    await prov.assemble(cands, recent=[], target=5)

    kwargs = prov.client.messages.create.call_args.kwargs
    names = [t["name"] for t in kwargs["tools"]]
    assert "web_search" in names and "web_fetch" not in names
    assert "Reading the full article" not in kwargs["system"][0]["text"]


async def test_claude_assemble_web_fetch_off_when_budget_zero(monkeypatch):
    """AI_ASSEMBLY_WEB_FETCH_MAX_USES=0 disables fetch while keeping the editor's
    search — the per-run kill-switch (no separate on/off flag)."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    monkeypatch.setattr(config, "ASSEMBLY_WEB_FETCH_MAX_USES", 0)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.assembly_model = "claude-opus-4-8"
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '{"subject": "S", "intro": "i", "items": [{"item_id": "a", "blurb": "kept"}]}'
    ))

    cands = [AssembleCandidate("a", "Top eval", "https://u1", "alignment", "S", relevance_score=90)]
    await prov.assemble(cands, recent=[], target=5)

    kwargs = prov.client.messages.create.call_args.kwargs
    names = [t["name"] for t in kwargs["tools"]]
    assert "web_search" in names and "web_fetch" not in names


async def test_create_checked_rederives_web_fetch_for_fallback(monkeypatch):
    """On failover, web_fetch is re-derived for a capable fallback (Opus) and
    DROPPED for one that doesn't support it (Haiku) — so the failover still runs
    rather than 400-ing on the primary's tool type, just without the fetch tool."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm.provider import _web_fetch_tool, _web_search_tool

    ok = _sync_msg('{"ok": true}')
    ok.stop_reason = "end_turn"
    primary_tools = [_web_search_tool("claude-fable-5", 4), _web_fetch_tool("claude-fable-5", 5)]

    # Capable fallback (Opus): both tools re-derived to the dynamic revision.
    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), ok])
    await prov._create_checked(
        model="claude-fable-5", tools=primary_tools,
        messages=[{"role": "user", "content": "hi"}],
    )
    fb = {t["name"]: t for t in prov.client.messages.create.call_args_list[1].kwargs["tools"]}
    assert fb["web_search"]["type"] == "web_search_20260209"
    assert fb["web_fetch"]["type"] == "web_fetch_20260209"
    assert fb["web_fetch"]["max_uses"] == 5  # budget preserved across failover

    # Incapable fallback (Haiku): web_fetch dropped, web_search re-derived.
    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=[_refusal_msg(), ok])
    await prov._create_checked(
        model="claude-fable-5", tools=primary_tools,
        messages=[{"role": "user", "content": "hi"}],
    )
    names = [t["name"] for t in prov.client.messages.create.call_args_list[1].kwargs["tools"]]
    assert names == ["web_search"]  # fetch dropped for the incapable fallback


# --- tips: X status pre-fetch --------------------------------------------------


async def test_extract_tips_prefetches_tweet_context(monkeypatch):
    """x.com status links are resolved via the X API before the call, and the
    fetched text rides the user prompt — web_fetch can't read x.com, so this
    is how the model sees what a forwarded tweet actually says."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)
    calls = {}

    async def fake_contexts(urls, *, max_tweets):
        calls["urls"] = list(urls)
        calls["max_tweets"] = max_tweets
        return {"https://x.com/a/status/9": "TWEET SAYS: eval results are out"}

    monkeypatch.setattr("ai_news.sources.x.fetch_status_contexts", fake_contexts)

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '[{"submission_id": "1", "url": "https://x.com/a/status/9",'
        ' "title": "Eval results are out", "summary": "s", "source_name": "@a on X"}]'
    ))
    out = await prov.extract_tips(
        [{"id": "1", "sender": "m@e.com", "subject": "fwd",
          "body": "look: https://x.com/a/status/9"}]
    )

    assert calls["urls"] == ["https://x.com/a/status/9"]
    assert calls["max_tweets"] == config.TIPS_MAX_LINKS
    user_msg = prov.client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert "FETCHED TWEET CONTENT" in user_msg
    assert "TWEET SAYS: eval results are out" in user_msg
    assert out[0].title == "Eval results are out"


async def test_extract_tips_skips_tweet_prefetch_without_token(monkeypatch):
    """No X token (the hermetic default) → no lookup attempt, prompt unchanged."""
    from unittest.mock import AsyncMock

    async def boom(urls, *, max_tweets):
        raise AssertionError("must not be called without a token")

    monkeypatch.setattr("ai_news.sources.x.fetch_status_contexts", boom)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg("[]"))
    await prov.extract_tips(
        [{"id": "1", "sender": "m@e.com", "subject": "", "body": "https://x.com/a/status/9"}]
    )
    user_msg = prov.client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert "FETCHED TWEET CONTENT" not in user_msg


async def test_extract_tips_prefetch_failure_is_nonfatal(monkeypatch):
    """A blown-up lookup (bug, not API error — those already degrade inside
    fetch_status_contexts) must not lose the tip call."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)

    async def boom(urls, *, max_tweets):
        raise RuntimeError("unexpected")

    monkeypatch.setattr("ai_news.sources.x.fetch_status_contexts", boom)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '[{"submission_id": "1", "url": "https://x.com/a/status/9",'
        ' "title": "T", "summary": "s", "source_name": ""}]'
    ))
    out = await prov.extract_tips(
        [{"id": "1", "sender": "m@e.com", "subject": "", "body": "https://x.com/a/status/9"}]
    )
    assert out[0].title == "T"  # the call still ran, minus the enrichment


# --- tips: shortlink resolution --------------------------------------------------


async def test_extract_tips_resolves_shortlinks(monkeypatch):
    """t.co wrappers are unwrapped server-side: the map rides the prompt, the
    tweet pre-fetch looks up the destination, and the output URL is remapped
    to the destination even when the model echoes the shortener."""
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", "test-token", raising=False)

    async def fake_resolve(urls):
        assert "https://t.co/abc" in urls
        return {"https://t.co/abc": "https://x.com/a/status/9"}

    contexts = {}

    async def fake_contexts(urls, *, max_tweets):
        contexts["urls"] = list(urls)
        return {"https://x.com/a/status/9": "TWEET SAYS: grok shipped"}

    monkeypatch.setattr("ai_news.sources.base.resolve_short_urls", fake_resolve)
    monkeypatch.setattr("ai_news.sources.x.fetch_status_contexts", fake_contexts)

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '[{"submission_id": "1", "url": "https://t.co/abc",'
        ' "title": "Grok shipped", "summary": "s", "source_name": "@a on X"}]'
    ))
    out = await prov.extract_tips(
        [{"id": "1", "sender": "m@e.com", "subject": "", "body": "https://t.co/abc"}]
    )

    assert contexts["urls"] == ["https://x.com/a/status/9"]  # looked up post-resolution
    user_msg = prov.client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert "RESOLVED REDIRECT LINKS" in user_msg
    assert "https://x.com/a/status/9" in user_msg
    assert out[0].url == "https://x.com/a/status/9"  # remapped despite the echo


async def test_extract_tips_resolution_failure_is_nonfatal(monkeypatch):
    """A blown-up resolver must not lose the tip call."""
    from unittest.mock import AsyncMock

    async def boom(urls):
        raise RuntimeError("dns exploded")

    monkeypatch.setattr("ai_news.sources.base.resolve_short_urls", boom)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(
        '[{"submission_id": "1", "url": "https://t.co/abc",'
        ' "title": "T", "summary": "", "source_name": ""}]'
    ))
    out = await prov.extract_tips(
        [{"id": "1", "sender": "m@e.com", "subject": "", "body": "https://t.co/abc"}]
    )
    assert out[0].title == "T"  # the call still ran, minus the resolution


async def test_extract_tips_fallback_carries_resolution(monkeypatch):
    """Model outage → deterministic fallback still stores the destination URL
    (and derives its slug title from it, not from the shortener)."""
    from unittest.mock import AsyncMock

    async def fake_resolve(urls):
        return {"https://t.co/abc": "https://openai.com/index/introducing-gpt-live/"}

    monkeypatch.setattr("ai_news.sources.base.resolve_short_urls", fake_resolve)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=RuntimeError("api down"))
    out = await prov.extract_tips(
        [{"id": "1", "sender": "m@e.com", "subject": "", "body": "https://t.co/abc"}]
    )
    assert out[0].url == "https://openai.com/index/introducing-gpt-live/"
    assert "introducing gpt live" in out[0].title


# --- Quick Takes parsers --------------------------------------------------------


def test_parse_quick_takes_validates_dedupes_and_caps(monkeypatch):
    from ai_news import config
    from ai_news.llm.provider import _parse_quick_takes

    monkeypatch.setattr(config, "QUICK_TAKES_MAX", 2)
    cands = [AssembleCandidate(item_id=str(i), title=f"t{i}", url=f"https://q/{i}")
             for i in range(4)]
    raw = [
        {"item_id": "1", "blurb": "note"},
        {"item_id": "1", "blurb": "dupe — dropped"},
        {"item_id": "99", "blurb": "unknown id — dropped"},
        "not-a-dict",
        {"item_id": None},
        {"item_id": "2", "blurb": ""},
        {"item_id": "3", "blurb": "over the cap — dropped"},
    ]
    out = _parse_quick_takes(raw, cands)
    assert [(t.item_id, t.blurb) for t in out] == [("1", "note"), ("2", "")]
    # Malformed / absent → [] (section simply omitted).
    assert _parse_quick_takes(None, cands) == []
    assert _parse_quick_takes({"item_id": "1"}, cands) == []


def test_parse_revise_result_quick_takes_is_tristate_and_validated():
    from ai_news.llm.provider import _parse_revise_quick_takes

    data = ReviseInput(
        subject="s",
        current_items=[{"item_id": "c1", "title": "cur", "url": "https://c/1"}],
        candidates=[{"item_id": "n1", "title": "news", "url": "https://n/1"}],
        recent=[], feedback="f",
        quick_take_candidates=[{"item_id": "7", "title": "t", "url": "https://q/7"}],
    )
    # Absent / malformed → None (keep verbatim).
    assert _parse_revise_quick_takes(None, data) is None
    assert _parse_revise_quick_takes("x", data) is None
    assert _parse_revise_quick_takes({}, data) is None
    # Drop.
    assert _parse_revise_quick_takes({"drop": True}, data) == {"drop": True}
    # Replace: ids the revise call actually saw survive — the flagged pool AND
    # (reviewer-requested) news candidates / current items; invented ids die.
    out = _parse_revise_quick_takes(
        {"items": [{"item_id": "7", "blurb": "b"}, {"item_id": "n1", "blurb": "tip"},
                   {"item_id": "c1", "blurb": ""}, {"item_id": "8", "blurb": "x"}]},
        data,
    )
    assert out == {"items": [{"item_id": "7", "blurb": "b"},
                             {"item_id": "n1", "blurb": "tip"},
                             {"item_id": "c1", "blurb": ""}]}
    # A replacement that validates to nothing is no opinion, not a silent wipe.
    assert _parse_revise_quick_takes({"items": [{"item_id": "8"}]}, data) is None


def test_parse_revise_quick_takes_accepts_current_card_ids():
    """The issue's own cards carry the id of the item behind them (resolved by
    apply_feedback) and that id validates — a kept card is re-listed by it
    even when its post is in no pool (2026-09-04: "the Chollet post's id isn't
    in today's pools", so the editor re-anchored the slot). A card without an
    id contributes nothing; an invented id still dies."""
    from ai_news.llm.provider import _parse_revise_quick_takes

    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[], feedback="f",
        quick_take_candidates=[{"item_id": "7", "title": "t", "url": "https://q/7"}],
        quick_takes=[
            {"title": "kept", "url": "https://x.com/k/status/1", "quote": "k",
             "item_id": "k1"},
            {"title": "legacy", "url": "https://x.com/l/status/2", "quote": "l"},
        ],
    )
    out = _parse_revise_quick_takes(
        {"items": [{"item_id": "k1", "blurb": ""}, {"item_id": "7", "blurb": "b"},
                   {"item_id": "nope", "blurb": ""}]},
        data,
    )
    assert out == {"items": [{"item_id": "k1", "blurb": ""}, {"item_id": "7", "blurb": "b"}]}


def test_parse_revise_quick_takes_blurb_is_tristate():
    """An entry that names only the id (or sends blurb: null) has NO opinion on
    the note — the apply step keeps the note a re-listed card already carries;
    "" is the explicit clear (#602 review: re-listing is now the standard way
    to keep a card, and the rebuild used to strip its note silently)."""
    from ai_news.llm.provider import _parse_revise_quick_takes

    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[], feedback="f",
        quick_takes=[{"title": "a", "url": "https://x.com/a/status/1", "quote": "a",
                      "item_id": "a1", "blurb": "who they are"},
                     {"title": "b", "url": "https://x.com/b/status/2", "quote": "b",
                      "item_id": "b1", "blurb": "old note"},
                     {"title": "c", "url": "https://x.com/c/status/3", "quote": "c",
                      "item_id": "c1", "blurb": "stale"}],
    )
    out = _parse_revise_quick_takes(
        {"items": [{"item_id": "a1"}, {"item_id": "b1", "blurb": None},
                   {"item_id": "c1", "blurb": ""}]},
        data,
    )
    assert out == {"items": [{"item_id": "a1", "blurb": None},
                             {"item_id": "b1", "blurb": None},
                             {"item_id": "c1", "blurb": ""}]}


def test_parse_revise_result_accepts_current_card_ids_for_news():
    """The editor sees each current card's item_id (2026-09-04) and may
    promote the card to a story — for the post in NO pool that the id exists
    for, the news path must admit it too, or the ask dies as an unknown id
    where the id-less add-by-url path used to work (#602 review)."""
    data = ReviseInput(
        subject="S", current_items=[{"item_id": "1"}], candidates=[], recent=[],
        feedback="run the second quick take as a full story",
        quick_takes=[
            {"title": "card", "url": "https://x.com/k/status/1", "quote": "k",
             "item_id": "card-1"},
            {"title": "legacy", "url": "https://x.com/l/status/2", "quote": "l"},
        ],
    )
    res = _parse_revise_result(
        {"subject": "S", "items": [{"item_id": "1", "blurb": "x"},
                                   {"item_id": "card-1", "blurb": "Now a story."},
                                   {"item_id": "ghost", "blurb": "invented"}]},
        data,
    )
    assert [it.item_id for it in res.items] == ["1", "card-1"]
    assert res.lead_dropped is False


def test_parse_revise_quick_takes_uses_roomier_revise_cap(monkeypatch):
    """An explicit reviewer list may exceed the editor's daily pick cap
    (QUICK_TAKES_MAX) up to QUICK_TAKES_REVISE_MAX — 'add these two takes' on a
    full 3-card day must not silently truncate back to 3."""
    from ai_news import config
    from ai_news.llm.provider import _parse_revise_quick_takes

    monkeypatch.setattr(config, "QUICK_TAKES_MAX", 3)
    monkeypatch.setattr(config, "QUICK_TAKES_REVISE_MAX", 5)
    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[],
        feedback="f",
        quick_take_candidates=[
            {"item_id": str(i), "title": "t", "url": f"https://q/{i}"}
            for i in range(8)
        ],
    )
    out = _parse_revise_quick_takes(
        {"items": [{"item_id": str(i)} for i in range(8)]}, data
    )
    assert [e["item_id"] for e in out["items"]] == ["0", "1", "2", "3", "4"]


def test_parse_revise_quick_takes_over_cap_files_an_anomaly(monkeypatch):
    """Entries past QUICK_TAKES_REVISE_MAX are cut, but never silently: the
    editor lists a reviewer's added cards LAST, so the cut lands on the asked-
    for ones. Retro 2026-10-02: @dioscuri (09-28) and @deanwball (09-29, 10-01)
    were each reported "added" by the revise note and absent from the sent
    edition, which shipped exactly the old 6-card cap each time. The
    anomaly puts the cut in the ack's pipeline account; a duplicate past the
    cap is still just a duplicate, not a second cut card."""
    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import _parse_revise_quick_takes

    drain_anomalies()
    monkeypatch.setattr(config, "QUICK_TAKES_MAX", 5)
    monkeypatch.setattr(config, "QUICK_TAKES_REVISE_MAX", 6)
    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[], feedback="f",
        quick_take_candidates=[
            {"item_id": str(i), "title": "t", "url": f"https://q/{i}"}
            for i in range(9)
        ],
    )
    ids = [str(i) for i in range(9)] + ["8"]  # a duplicate past the cap
    out = _parse_revise_quick_takes({"items": [{"item_id": i} for i in ids]}, data)
    assert [e["item_id"] for e in out["items"]] == ["0", "1", "2", "3", "4", "5"]
    notes = [n for n in drain_anomalies() if n["stage"] == "revise"]
    assert len(notes) == 1
    assert "6-card cap" in notes[0]["message"]
    assert "last 3 cards" in notes[0]["message"]

    # Within the cap: no anomaly.
    out = _parse_revise_quick_takes(
        {"items": [{"item_id": str(i)} for i in range(6)]}, data
    )
    assert len(out["items"]) == 6
    assert not [n for n in drain_anomalies() if n["stage"] == "revise"]


def test_parse_revise_quick_takes_section_off_files_no_cap_anomaly(monkeypatch):
    """QUICK_TAKES_MAX=0 is the operator's off switch, not a cut reviewer
    request — every entry is refused, with no over-cap anomaly."""
    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import _parse_revise_quick_takes

    drain_anomalies()
    monkeypatch.setattr(config, "QUICK_TAKES_MAX", 0)
    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[], feedback="f",
        quick_take_candidates=[{"item_id": "1", "title": "t", "url": "https://q/1"}],
    )
    assert _parse_revise_quick_takes({"items": [{"item_id": "1"}]}, data) is None
    assert not [n for n in drain_anomalies() if "cap" in n["message"]]


async def test_claude_scoring_parses_quick_take_flag():
    """The live scoring parse carries the per-item quick_take bool through."""
    import json as _json
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    rows = [
        {"item_id": "a", "relevance_score": 12, "relevance_reason": "short",
         "categories": {}, "quick_take": True},
        {"item_id": "b", "relevance_score": 50, "relevance_reason": "news",
         "categories": {}},
    ]
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(_json.dumps(rows)))
    out = await prov.score_items([
        ScoreInput("a", "a take", "https://q/a"),
        ScoreInput("b", "a story", "https://q/b"),
    ])
    assert [r.quick_take for r in out] == [True, False]


async def test_quick_takes_cap_zero_yields_none(monkeypatch):
    """QUICK_TAKES_MAX=0 is a legal 'section off' setting — no take may slip
    through any of the three cap sites (parse, revise-parse, stub picker)."""
    from ai_news import config
    from ai_news.llm.provider import _parse_quick_takes, _parse_revise_quick_takes

    monkeypatch.setattr(config, "QUICK_TAKES_MAX", 0)
    cands = [AssembleCandidate(item_id="1", title="t", url="https://q/1")]
    assert _parse_quick_takes([{"item_id": "1", "blurb": "b"}], cands) == []

    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[],
        feedback="f",
        quick_take_candidates=[{"item_id": "1", "title": "t", "url": "https://q/1"}],
    )
    assert _parse_revise_quick_takes({"items": [{"item_id": "1"}]}, data) is None

    res = await StubProvider().assemble([], [], 5, quick_take_candidates=cands)
    assert res.quick_takes == []


# --- Parser drops are never silent; flags never misread -----------------------


def test_parse_score_group_tolerates_per_item_type_slips():
    """One item's non-string reason / non-object categories must not raise
    out of the whole group — that would leave EVERY item in it unscored."""
    p = ClaudeProvider.__new__(ClaudeProvider)
    group = [ScoreInput(item_id="a", title="t", url="u"),
             ScoreInput(item_id="b", title="t", url="u")]
    text = ('[{"item_id": "a", "relevance_score": 70, "relevance_reason": 12,'
            ' "categories": "not-an-object"},'
            ' {"item_id": "b", "relevance_score": 40, "relevance_reason": "fine",'
            ' "categories": {"lab": "X"}}]')
    out = {r.item_id: r for r in p._parse_score_group(group, text)}
    assert out["a"].relevance_score == 70 and out["a"].relevance_reason == "12"
    assert out["a"].categories["lab"] is None and out["a"].categories["tags"] == []
    assert out["b"].categories["lab"] == "X"
    assert _coerce_categories("junk") == _coerce_categories(None)


def test_parse_quick_takes_dropped_picks_are_logged(caplog):
    """An invented id is a lost card: WARNING + an assembly anomaly note (the
    items parser's rule), so the thin section is explained to the reviewer."""
    from ai_news import anomalies
    from ai_news.llm.provider import _parse_quick_takes

    cands = [AssembleCandidate(item_id="1", title="t", url="https://q/1")]
    with caplog.at_level("WARNING"):
        out = _parse_quick_takes(
            [{"item_id": "1", "blurb": ""}, {"item_id": "1"}, {"item_id": "nope"}], cands)
    assert [t.item_id for t in out] == ["1"]
    assert "unknown item id" in caplog.text and "duplicate item id" in caplog.text
    assert [(n["stage"], n["message"]) for n in anomalies.drain_anomalies()] == [
        ("assembly", "quick-take pick dropped: unknown item id")]


def test_parse_revise_quick_takes_dropped_entries_are_logged(caplog):
    """A dropped revise entry may be a lost reviewer request (the 2026-07-12
    class): every discard and every ignored shape logs, the unknown id also
    lands a revise anomaly note."""
    from ai_news import anomalies
    from ai_news.llm.provider import _parse_revise_quick_takes

    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[], feedback="f",
        quick_take_candidates=[{"item_id": "7", "title": "t", "url": "https://q/7"}],
    )
    with caplog.at_level("WARNING"):
        assert _parse_revise_quick_takes({"items": [{"item_id": "8"}]}, data) is None
        assert _parse_revise_quick_takes(["a bare list"], data) is None
        assert _parse_revise_quick_takes({"items": "x"}, data) is None
    assert "unknown item id" in caplog.text
    assert "validated to zero entries" in caplog.text
    assert "not an object" in caplog.text and "'items' is not a list" in caplog.text
    (note,) = anomalies.drain_anomalies()
    assert note["stage"] == "revise" and "unknown item id" in note["message"]


def test_parse_revise_patches_log_ignored_shapes(caplog):
    """The vibes / checkins patches ignore a wrong-shaped value (no opinion)
    — but say so, since the reviewer's rewrite may be inside it."""
    data = ReviseInput(subject="S", current_items=[{"item_id": "1"}],
                       candidates=[], recent=[], feedback="f", vibes="old",
                       checkins=[{"kind": "30d", "items": [{"url": "https://a"}]}])
    base = {"subject": "S", "items": [{"item_id": "1", "blurb": "x"}]}
    with caplog.at_level("WARNING"):
        res = _parse_revise_result({**base, "vibes": "bare string", "checkins": {"kind": "30d"}}, data)
    assert res.vibes is None and res.checkins is None
    assert "revise vibes patch: not an object" in caplog.text
    assert "revise checkins patch: not a list" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):
        res = _parse_revise_result({**base, "vibes": None, "checkins": None}, data)
    assert res.vibes is None and res.checkins is None
    assert "patch" not in caplog.text  # null is the documented no-opinion, not a slip


def test_bool_opinion_reads_string_spellings():
    """The shared tri-state coercion: the string "false" is False (the old
    bool() read it as True); null, numbers, and junk are no opinion — only a
    real opinion may flip a flag whose True is itself the state change."""
    from ai_news.llm.provider import _parse_bool_opinion

    assert _parse_bool_opinion(True) is True and _parse_bool_opinion(False) is False
    assert _parse_bool_opinion("false") is False and _parse_bool_opinion(" Yes ") is True
    for junk in (None, 0, 1, "maybe", "<true shows the note>", 2, [], {}):
        assert _parse_bool_opinion(junk) is None
    # revise: "false" clears the flag, junk preserves it (None)
    data = ReviseInput(subject="S", current_items=[{"item_id": "1"}, {"item_id": "2"}],
                       candidates=[], recent=[], feedback="f")
    res = _parse_revise_result({"subject": "S", "items": [
        {"item_id": "1", "blurb": "x", "recommended": "false"},
        {"item_id": "2", "blurb": "y", "recommended": "<placeholder>"}]}, data)
    assert [it.recommended for it in res.items] == [False, None]
    # assembly: only a real true bolds a headline
    p = ClaudeProvider.__new__(ClaudeProvider)
    items = p._parse_assembled_items(
        {"items": [{"item_id": "a", "blurb": "b", "recommended": "false"},
                   {"item_id": "b", "blurb": "b", "recommended": "true"}]},
        [AssembleCandidate("a", "T", "https://u/a"), AssembleCandidate("b", "T", "https://u/b")],
    )
    assert [it.recommended for it in items] == [False, True]


async def test_extract_tips_attributes_to_the_sole_submission(caplog):
    """A mangled submission_id can't be guessed across several submissions —
    dropped, and LOGGED, because the tips step consumes the tip either way —
    but with ONE submission every link came from it, so the entry is repaired
    instead of lost."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test")
    reply = ('[{"submission_id": "garbled", "url": "https://lab.example/post",'
             ' "title": "Lab posts eval", "summary": "s", "source_name": "Lab"}]')
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(reply))
    out = await prov.extract_tips(
        [{"id": "1", "sender": "m@e.com", "subject": "", "body": "https://lab.example/post"}])
    assert [(t.submission_id, t.url) for t in out] == [("1", "https://lab.example/post")]
    with caplog.at_level("WARNING"):
        out = await prov.extract_tips([
            {"id": "1", "sender": "m@e.com", "subject": "", "body": "https://lab.example/post"},
            {"id": "2", "sender": "m@e.com", "subject": "", "body": "https://other.example/x"},
        ])
    assert out == []
    assert "unknown submission_id" in caplog.text


def test_parse_revise_result_accepts_reply_link_ids():
    """The reply's pre-fetched X posts ride ReviseInput.reply_links (and the
    quick-take pool), NOT ``candidates`` — yet the prompt offers each as
    "ready to quote, add, or ignore" and apply_feedback resolves their ids.
    The parser must admit them on BOTH the news and the quick-takes path."""
    data = ReviseInput(
        subject="S", current_items=[{"item_id": "1"}], candidates=[], recent=[],
        feedback="add the lab's thread as a story",
        reply_links=[{"url": "https://x.com/lab/status/9", "item_id": "rl-9"}],
    )
    res = _parse_revise_result(
        {"subject": "S", "items": [{"item_id": "1", "blurb": "x"},
                                   {"item_id": "rl-9", "blurb": "From the lab's thread."}]},
        data,
    )
    assert [it.item_id for it in res.items] == ["1", "rl-9"]
    assert res.lead_dropped is False
    res = _parse_revise_result(
        {"subject": "S", "items": [{"item_id": "1", "blurb": "x"}],
         "quick_takes": {"items": [{"item_id": "rl-9", "blurb": "the lab, replying"}]}},
        data,
    )
    assert res.quick_takes == {"items": [{"item_id": "rl-9", "blurb": "the lab, replying"}]}


def test_parse_revise_result_flags_a_lead_slot_drop():
    """A parser drop while fewer than two items had been kept sets
    ``lead_dropped`` (the subject names the top two, so a rewritten subject
    may now advertise a missing story); a tail drop does not."""
    data = ReviseInput(subject="S", current_items=[{"item_id": "1"}, {"item_id": "2"}],
                       candidates=[], recent=[], feedback="f")
    lead = _parse_revise_result(
        {"subject": "Digest: ghost story, 1",
         "items": [{"item_id": "ghost", "blurb": "x"}, {"item_id": "1", "blurb": "y"},
                   {"item_id": "2", "blurb": "z"}]},
        data,
    )
    assert [it.item_id for it in lead.items] == ["1", "2"] and lead.lead_dropped is True
    tail = _parse_revise_result(
        {"subject": "S", "items": [{"item_id": "1", "blurb": "x"}, {"item_id": "2", "blurb": "y"},
                                   {"item_id": None, "blurb": "unsourced"}]},
        data,
    )
    assert [it.item_id for it in tail.items] == ["1", "2"] and tail.lead_dropped is False


def test_parse_revise_result_accepts_quick_take_pool_ids_for_news():
    """A reviewer may promote a QUICK TAKE CANDIDATES entry to a story: the
    pool's ids are admitted on the news path (the flag is a routing hint, not
    a wall — assembly's 2026-08-05 rule, mirrored); an invented id still dies."""
    data = ReviseInput(
        subject="S", current_items=[{"item_id": "1"}], candidates=[], recent=[],
        feedback="run the flagged post as a story",
        quick_take_candidates=[{"item_id": "q7", "title": "t", "url": "https://q/7"}],
    )
    res = _parse_revise_result(
        {"subject": "S", "items": [{"item_id": "1", "blurb": "x"},
                                   {"item_id": "q7", "blurb": "Now a story."},
                                   {"item_id": "ghost", "blurb": "invented"}]},
        data,
    )
    assert [it.item_id for it in res.items] == ["1", "q7"]
    assert res.lead_dropped is False  # the invented id was a tail drop


def test_configured_editorial_pin_clears_every_model_gate():
    """The gates that decide tool revisions, output ceiling and effort are all
    PREFIX matches, and every other test in this file spells a model id by
    hand — so a pin bump (`claude-fable-5` → `claude-fable-5-1`, 2026-09-04;
    Fable 5.1 → `claude-opus-5-5`, 2026-09-23; `claude-fable-5-2`, 2026-11-10;
    `claude-opus-5-6`, 2026-12-22)
    could silently land on a model none of them cover. This one asserts
    against ``config.MODEL_EDITORIAL`` itself — and ``MODEL_FABLE``, the
    one-env-var rollback target, and the search tier's pin: whatever
    the editorial calls are pinned to must get the dynamic search + fetch tools,
    the 128K ceiling, the effort param, and a real price row — a pin that
    quietly loses one of those degrades the editor instead of erroring."""
    from ai_news import config
    from ai_news.llm import pricing
    from ai_news.llm.provider import (
        _effort_config, _model_max_tokens, _web_fetch_tool, _web_search_tool,
    )

    for pin in (config.MODEL_EDITORIAL, config.MODEL_FABLE, config.MODEL_SONNET):
        assert _web_search_tool(pin, 3)["type"] == "web_search_20260209"
        assert _web_fetch_tool(pin, 5)["type"] == "web_fetch_20260209"
        assert _model_max_tokens(pin) == 128_000
        assert _effort_config(pin, "high") == {"output_config": {"effort": "high"}}
        # ...and it prices at a real tier, not the unknown-model overestimate.
        assert pricing.rates_for(pin) is not pricing._FALLBACK


# --- Account-level rejections (2026-08-31: "credit balance is too low") ------


def _billing_400():
    """The REAL shape of the 2026-08-31 rejection: a ``BadRequestError`` (400
    ``invalid_request_error``) whose message is the credit-balance notice — by
    status alone it is indistinguishable from any malformed request."""
    import httpx
    from anthropic import BadRequestError

    body = {"type": "error", "error": {
        "type": "invalid_request_error",
        "message": "Your credit balance is too low to access the Anthropic API. "
                   "Please go to Plans & Billing to upgrade or purchase credits.",
    }}
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx.Response(400, request=req, json=body),
        body=body,
    )


def _auth_401():
    """A revoked/invalid key — the API's ``authentication_error``."""
    import httpx
    from anthropic import AuthenticationError

    body = {"type": "error", "error": {
        "type": "authentication_error", "message": "invalid x-api-key",
    }}
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return AuthenticationError(
        f"Error code: 401 - {body}",
        response=httpx.Response(401, request=req, json=body),
        body=body,
    )


def _permission_403():
    """The API's ``permission_error`` — "does not have permission to use the
    specified resource", which may be scoped to one MODEL, not the account."""
    import httpx
    from anthropic import PermissionDeniedError

    body = {"type": "error", "error": {
        "type": "permission_error",
        "message": "Your API key does not have permission to use the specified resource.",
    }}
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return PermissionDeniedError(
        f"Error code: 403 - {body}",
        response=httpx.Response(403, request=req, json=body),
        body=body,
    )


def _billing_error_400():
    """The API's dedicated ``billing_error`` type (the SDK's ``BillingError``)
    with a message that does NOT carry the credit-balance wording — the
    predicate must key on the type, not only the 2026-08-31 phrasing."""
    import httpx
    from anthropic import BadRequestError

    body = {"type": "error", "error": {
        "type": "billing_error", "message": "There is an issue with your account billing.",
    }}
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx.Response(400, request=req, json=body),
        body=body,
    )


def _batch_errored(custom_id, etype, message):
    """A faithful errored batch entry: the SDK's own pydantic type, so the
    predicate is exercised against the nested ``result.error.error`` shape
    ``batches.results()`` actually yields."""
    from anthropic.types.messages import MessageBatchIndividualResponse

    return MessageBatchIndividualResponse.model_validate({
        "custom_id": custom_id,
        "result": {"type": "errored", "error": {
            "type": "error", "error": {"type": etype, "message": message},
        }},
    })


def test_is_account_error_keys_on_status_and_credit_message():
    """401/403 by status; a 400 only when it is the billing rejection (the
    ``billing_error`` type or the credit-balance notice). An ordinary 400
    (the container-id rejection) and a transport outage are NOT account
    errors — those keep their existing backstop / failover."""
    from ai_news.llm.provider import _is_account_error

    assert _is_account_error(_billing_400())
    assert _is_account_error(_billing_error_400())
    assert _is_account_error(_auth_401())
    assert _is_account_error(_permission_403())
    assert not _is_account_error(_container_400())
    assert not _is_account_error(_api_error())
    assert not _is_account_error(RuntimeError("credit balance"))  # no status


def test_is_batch_account_error_keys_on_error_type_and_message():
    """The batch twin sees no HTTP status — only the error object. The three
    account-level types and the credit notice trip it; an overloaded/API
    error entry (a real mid-batch outage) and a succeeded entry do not."""
    from ai_news.llm.provider import _is_batch_account_error

    credit = "Your credit balance is too low to access the Anthropic API."
    assert _is_batch_account_error(_batch_errored("score-0", "billing_error", "billing").result)
    assert _is_batch_account_error(_batch_errored("score-0", "invalid_request_error", credit).result)
    assert _is_batch_account_error(_batch_errored("score-0", "authentication_error", "bad key").result)
    assert _is_batch_account_error(_batch_errored("score-0", "permission_error", "no").result)
    assert not _is_batch_account_error(_batch_errored("score-0", "overloaded_error", "busy").result)
    assert not _is_batch_account_error(_batch_errored("score-0", "api_error", "oops").result)
    assert not _is_batch_account_error(_batch_entry("score-0", "[]").result)


async def test_create_checked_account_error_raises_without_failover(monkeypatch):
    """An exhausted credit balance is account-level: the Opus failover runs on
    the same account and would 400 identically (it did on 2026-08-31), and
    letting the callers' stub path take over shipped a stub preview under a
    green heartbeat. ``_create_checked`` raises ``LLMAccountError`` after ONE
    request, noting the anomaly, so the must-ship stages abort the run."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import LLMAccountError

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=_billing_400())

    with pytest.raises(LLMAccountError, match="credit balance"):
        await prov._create_checked(
            model="claude-fable-5-1",
            messages=[{"role": "user", "content": "hi"}],
        )
    prov.client.messages.create.assert_awaited_once()  # no fallback attempt
    notes = drain_anomalies()
    assert [n["stage"] for n in notes] == ["llm-account"]
    assert "HTTP 400" in notes[0]["message"]


async def test_create_checked_invalid_key_raises_without_failover(monkeypatch):
    """Same for a 401 — the skill's table already calls ``invalid_api_key``
    IMMEDIATE; the code must page, not fail over and stub."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import LLMAccountError

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=_auth_401())

    with pytest.raises(LLMAccountError, match="HTTP 401"):
        await prov._create_checked(
            model="claude-fable-5-1",
            messages=[{"role": "user", "content": "hi"}],
        )
    prov.client.messages.create.assert_awaited_once()
    drain_anomalies()


async def test_create_checked_account_error_on_fallback_model_too(monkeypatch):
    """When the primary already IS the fallback (a stage pinned to Opus), the
    account error still surfaces as ``LLMAccountError`` — not as the raw
    ``APIError`` the callers' degrade paths would swallow."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import LLMAccountError

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=_billing_400())

    with pytest.raises(LLMAccountError):
        await prov._create_checked(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
        )
    prov.client.messages.create.assert_awaited_once()
    drain_anomalies()


async def test_create_checked_403_keeps_its_single_failover(monkeypatch):
    """A 403 ``permission_error`` can be scoped to the MODEL (an org not
    granted the pinned Fable tier), the one account-class status where the
    Opus fallback may genuinely succeed — and the "survive a primary-model
    outage" invariant says it must be tried. So a 403 fails over ONCE like an
    outage; a fallback that answers ships, with the usual editorial-model
    note and no account anomaly."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = NS(stop_reason="end_turn", content=[NS(type="text", text="fine")])
    prov.client.messages.create = AsyncMock(side_effect=[_permission_403(), ok])

    resp = await prov._create_checked(
        model="claude-fable-5-1",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp is ok
    assert prov.client.messages.create.await_count == 2
    assert prov.client.messages.create.await_args.kwargs["model"] == "claude-opus-4-8"
    assert [n["stage"] for n in drain_anomalies()] == ["editorial-model"]


async def test_create_checked_403_on_fallback_too_is_an_account_error(monkeypatch):
    """...but when the fallback is rejected as well (403 on both, or a
    billing 400 on the retry) the rejection is account-wide after all, and
    it surfaces as ``LLMAccountError`` — not as the raw ``APIError`` the
    callers' stub / held paths would swallow."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import LLMAccountError

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=[_permission_403(), _permission_403()])

    with pytest.raises(LLMAccountError, match="HTTP 403"):
        await prov._create_checked(
            model="claude-fable-5-1",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert prov.client.messages.create.await_count == 2  # one failover, then abort
    assert [n["stage"] for n in drain_anomalies()] == ["editorial-model", "llm-account"]


async def test_create_checked_403_when_primary_is_fallback_aborts(monkeypatch):
    """A stage pinned to the fallback model has nothing to fail over to: the
    403 is raised as ``LLMAccountError`` after one request."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import LLMAccountError

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=_permission_403())

    with pytest.raises(LLMAccountError, match="HTTP 403"):
        await prov._create_checked(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
        )
    prov.client.messages.create.assert_awaited_once()
    drain_anomalies()


async def test_claude_assemble_account_error_is_not_stubbed():
    """The deterministic stub is a safety net for a broken RESPONSE (malformed
    JSON) — with the account dead, a stub edition would enter review and ship
    itself at the no-reply floor. ``assemble`` lets the account error through
    so the run fails loudly (fail heartbeat + OnFailure email)."""
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import LLMAccountError

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(side_effect=_billing_400())

    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S",
                               relevance_score=90)]
    with pytest.raises(LLMAccountError):
        await prov.assemble(cands, recent=[], target=5)
    notes = drain_anomalies()
    # No "assembled by the deterministic fallback" note — nothing was assembled.
    assert [n["stage"] for n in notes] == ["llm-account"]


async def test_claude_assemble_outage_still_degrades_to_stub(monkeypatch):
    """Contrast: a genuine outage on primary AND fallback keeps the existing
    safety net — the stub ships (the stub tests above cover the JSON case)."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.anomalies import drain_anomalies

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(side_effect=_api_error())

    cands = [AssembleCandidate("a", "Top eval", "u1", "alignment safety", "S",
                               relevance_score=90)]
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == ["a"]
    assert prov.client.messages.create.await_count == 2  # primary + failover
    assert any(n["stage"] == "assembly" for n in drain_anomalies())


async def test_score_items_account_error_propagates_instead_of_unscored():
    """A transport blip leaves a group's items NEW for tomorrow's retry — an
    account rejection would fail every group identically, so the run aborts on
    the first one instead of producing a 0-item morning under a green ping."""
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import LLMAccountError

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(side_effect=_billing_400())

    items = [ScoreInput(item_id=str(i), title=f"t{i}", url=f"u{i}", summary="",
                        source_name="s") for i in range(30)]  # 3 groups
    with pytest.raises(LLMAccountError):
        await prov.score_items(items)
    prov.client.messages.create.assert_awaited_once()  # aborted on group 1
    drain_anomalies()


async def test_score_items_transport_error_still_leaves_items_unscored():
    """Contrast: the existing per-group degrade is untouched for a real
    transport failure."""
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=False)
    prov.client.messages.create = AsyncMock(side_effect=_api_error())

    items = [ScoreInput(item_id="a", title="t", url="u", summary="", source_name="s")]
    assert await prov.score_items(items) == []


async def test_score_items_batched_account_error_aborts_instead_of_all_none():
    """The PRODUCTION scoring transport is the batch, which never touches
    ``_create_checked``. Credit that runs out while the batch is in flight
    (2026-08-31 was mid-run; a batch blocks for minutes) comes back as
    errored entries, which used to degrade to None: ``score_items`` returned
    [] without raising, the sync fallback never fired, every item stayed
    NEW, and with no leftover candidates the run reached a 0-item preview
    under a green heartbeat. Now ``_run_batch`` raises ``LLMAccountError``
    (after draining the stream, so the ledger keeps the entries that did
    succeed) and ``score_items`` lets it through — no synchronous retry on
    the same dead account."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm import provider as provider_mod
    from ai_news.llm.provider import LLMAccountError

    drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    items = _many_inputs(provider_mod._SCORING_BATCH * 2)  # two groups: batches
    batches = prov.client.messages.batches
    batches.create = AsyncMock(return_value=NS(id="batch_abc"))
    batches.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    credit = "Your credit balance is too low to access the Anthropic API."
    batches.results = AsyncMock(return_value=_AsyncIter([
        _batch_entry("score-0", _SCORES_JSON),                      # got through
        _batch_errored("score-1", "invalid_request_error", credit),  # credit ran out
    ]))
    prov._complete = AsyncMock(side_effect=AssertionError("must not retry synchronously"))
    prov.client.messages.create = AsyncMock(side_effect=AssertionError("must not retry"))

    with pytest.raises(LLMAccountError, match="batch_abc entry score-1"):
        await prov.score_items(items)
    notes = drain_anomalies()
    assert [n["stage"] for n in notes] == ["llm-account"]
    assert "score-1" in notes[0]["message"] and credit not in notes[0]["message"]


async def test_score_items_batched_outage_entry_still_leaves_items_unscored(_batch_every_group):
    """Contrast: an entry that errored for any other reason (an overloaded
    model mid-batch) keeps the leave-NEW-and-retry-tomorrow degrade."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    batches = prov.client.messages.batches
    batches.create = AsyncMock(return_value=NS(id="batch_abc"))
    batches.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    batches.results = AsyncMock(return_value=_AsyncIter([
        _batch_errored("score-0", "overloaded_error", "Overloaded"),
    ]))
    prov._complete = AsyncMock(side_effect=AssertionError("must not go synchronous"))

    assert await prov.score_items(_two_inputs()) == []


async def test_complete_batched_account_error_skips_sync_fallback(_batch_every_group):
    """The single-request batch (assembly under ``ASSEMBLY_USE_BATCH``) has
    the same shape: a rejected entry must not be retried synchronously on
    the same dead account — it propagates so ``assemble`` aborts the run."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import LLMAccountError

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    batches = prov.client.messages.batches
    batches.create = AsyncMock(return_value=NS(id="batch_abc"))
    batches.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    batches.results = AsyncMock(return_value=_AsyncIter([
        _batch_errored("req-0", "billing_error", "There is an issue with your account billing."),
    ]))
    prov._create_checked = AsyncMock(side_effect=AssertionError("must not retry synchronously"))

    with pytest.raises(LLMAccountError):
        await prov._complete("claude-opus-4-8", "sys", "user", use_batch=True)
    drain_anomalies()


def test_parse_revise_quick_takes_excerpt_is_tristate():
    """Present only when the entry gave one: a string cuts, "" restores the
    whole post, absent keeps a re-listed card's current cut (retro
    2026-10-09) — and an entry without it parses exactly as before."""
    from ai_news.llm.provider import _parse_revise_quick_takes

    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[], feedback="f",
        quick_take_candidates=[{"item_id": i, "title": "t", "url": f"https://q/{i}"}
                               for i in ("1", "2", "3")],
    )
    out = _parse_revise_quick_takes(
        {"items": [{"item_id": "1", "excerpt": "First paragraph."},
                   {"item_id": "2", "excerpt": ""},
                   {"item_id": "3", "blurb": "b"}]},
        data,
    )
    assert out == {"items": [
        {"item_id": "1", "blurb": None, "excerpt": "First paragraph."},
        {"item_id": "2", "blurb": None, "excerpt": ""},
        {"item_id": "3", "blurb": "b"},
    ]}


def test_a_cards_picture_words_parse_like_its_excerpt():
    """``image_text`` is the words printed in the post's picture: at assembly
    a string or None; on revise present only when given ("" takes them off,
    absent keeps the card's). Whether the editor saw the picture is checked
    at attach, not here."""
    from ai_news.llm.provider import (
        AssembleCandidate,
        _parse_quick_takes,
        _parse_revise_quick_takes,
    )

    cands = [AssembleCandidate(str(i), "t", f"https://q/{i}", "s", "S") for i in (1, 2, 3)]
    out = _parse_quick_takes([{"item_id": "1", "image_text": "  Chart title\nAxis  "},
                              {"item_id": "2", "image_text": ""},
                              {"item_id": "3", "image_text": ["not", "text"]}], cands)
    assert [t.image_text for t in out] == ["Chart title\nAxis", None, None]
    data = ReviseInput(
        subject="s", current_items=[], candidates=[], recent=[], feedback="f",
        quick_take_candidates=[{"item_id": i, "title": "t", "url": f"https://q/{i}"}
                               for i in ("1", "2", "3")],
    )
    out = _parse_revise_quick_takes(
        {"items": [{"item_id": "1", "image_text": " Words "},
                   {"item_id": "2", "image_text": ""},
                   {"item_id": "3", "image_text": None}]}, data)
    assert out == {"items": [
        {"item_id": "1", "blurb": None, "image_text": "Words"},
        {"item_id": "2", "blurb": None, "image_text": ""},
        {"item_id": "3", "blurb": None},
    ]}


# --- Retry policy: the SDK retries nothing; each call site owns its policy ---
# (2026-11-07 audit, LLM-3 / LLM-5 / LLM-6)


def _status_error(status, headers=None):
    import httpx
    from anthropic import APIStatusError

    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return APIStatusError(f"Error code: {status}", body=None,
                          response=httpx.Response(status, request=req, headers=headers or {}))


def _connection_error():
    import httpx
    from anthropic import APIConnectionError

    return APIConnectionError(
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))


@pytest.mark.parametrize("make, retried", [
    (lambda: _status_error(429), True),
    (lambda: _status_error(500), True),
    (lambda: _status_error(503), True),
    (lambda: _status_error(529), True),
    (_connection_error, True),
    (_api_error, False),                 # a timeout: the wait already ran out
    (lambda: _status_error(504), False),  # a gateway timeout, likewise
    (lambda: _status_error(400), False),
    (lambda: _status_error(401), False),
    (lambda: _status_error(403), False),
])
def test_is_fast_transient(make, retried):
    from ai_news.llm.provider import _is_fast_transient

    assert _is_fast_transient(make()) is retried


def test_client_has_sdk_retries_off():
    """The SDK's default (2) retried a timed-out 1800 s call and re-POSTed
    batches.create; the provider retries for itself (LLM-3)."""
    assert ClaudeProvider(api_key="sk-ant-test").client.max_retries == 0


async def test_create_checked_timeout_runs_once_per_model(monkeypatch):
    """Through the real SDK: a timed-out call is sent ONCE per model — the
    primary, then the single failover — not three times each (one 1800 s
    editorial timeout x 3 attempts x 2 models was ~3 h; LLM-3)."""
    import json

    # httpx2 is the SDK's own HTTP library (anthropic 1.x), not one of our
    # requirements: it tracks the anthropic pin, and the mock must be built
    # from whichever library the pinned SDK sends through.
    import httpx2
    from anthropic import APITimeoutError

    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    sent = []

    def _timeout(request):
        sent.append(json.loads(request.content)["model"])
        raise httpx2.ReadTimeout("timed out", request=request)

    prov.client._client = httpx2.AsyncClient(transport=httpx2.MockTransport(_timeout))
    with pytest.raises(APITimeoutError):
        await prov._create_checked(
            model="claude-opus-5-5", messages=[{"role": "user", "content": "hi"}])
    assert sent == ["claude-opus-5-5", "claude-opus-4-8"]


async def test_create_checked_retries_fast_transients_on_the_same_model(monkeypatch):
    """A 429 / 5xx / dropped connection is retried on the SAME model, honouring
    a sane retry-after, before any failover — the resilience the SDK's own
    retries gave, minus the timeouts."""
    import asyncio
    from unittest.mock import AsyncMock

    from ai_news.anomalies import drain_anomalies

    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg("fine")
    prov.client.messages.create = AsyncMock(side_effect=[
        _status_error(429, {"retry-after": "7"}), _connection_error(), ok])

    resp = await prov._create_checked(
        model="claude-opus-5-5", messages=[{"role": "user", "content": "hi"}])
    assert resp is ok
    assert [c.kwargs["model"] for c in prov.client.messages.create.call_args_list] \
        == ["claude-opus-5-5"] * 3
    assert [c.args[0] for c in sleep.await_args_list] == [7.0, 2.0]
    assert drain_anomalies() == []  # no failover note


async def test_a_slow_transient_failure_is_not_resent_on_the_same_model(monkeypatch):
    """A 529 or dropped connection that arrives after a long generation was
    likely billed: it goes straight to the failover rather than re-running
    the whole call twice more on the same model."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_FAST_FAIL_S", -1.0)  # every failure is "slow"
    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg("fine")
    prov.client.messages.create = AsyncMock(side_effect=[_status_error(529), ok])

    resp = await prov._create_checked(
        model="claude-opus-5-5", messages=[{"role": "user", "content": "hi"}])
    assert resp is ok
    assert [c.kwargs["model"] for c in prov.client.messages.create.call_args_list] \
        == ["claude-opus-5-5", "claude-opus-4-8"]


async def test_create_checked_transient_retries_are_bounded_then_fail_over(monkeypatch):
    """At most three attempts per model; then the single failover."""
    from unittest.mock import AsyncMock

    from ai_news import config
    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_TRANSIENT_BACKOFF_S", 0.0)
    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    ok = _sync_msg("fine")
    prov.client.messages.create = AsyncMock(side_effect=[_status_error(529)] * 3 + [ok])

    resp = await prov._create_checked(
        model="claude-opus-5-5", messages=[{"role": "user", "content": "hi"}])
    assert resp is ok
    assert [c.kwargs["model"] for c in prov.client.messages.create.call_args_list] \
        == ["claude-opus-5-5"] * 3 + ["claude-opus-4-8"]


async def test_batch_submit_is_not_re_posted_after_a_server_error(_batch_every_group):
    """Through the real SDK: a 500 on batches.create may have created the
    batch, and there is no idempotency key — a re-POST could leave an orphan
    batch that runs and bills unledgered. One POST, then the sync fallback
    (LLM-6)."""
    from unittest.mock import AsyncMock

    # The SDK's own HTTP library; tracks the anthropic pin (see
    # test_create_checked_timeout_runs_once_per_model).
    import httpx2

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    posts = []

    def _boom(request):
        posts.append(request.url.path)
        return httpx2.Response(500, json={"type": "error", "error": {
            "type": "api_error", "message": "boom"}})

    prov.client._client = httpx2.AsyncClient(transport=httpx2.MockTransport(_boom))
    prov._complete = AsyncMock(return_value=_SCORES_JSON)

    results = {r.item_id: r for r in await prov.score_items(_two_inputs())}
    assert results["1"].relevance_score == 80
    assert posts == ["/v1/messages/batches"]
    prov._complete.assert_awaited_once()  # the synchronous fallback ran


async def test_batch_submit_retries_a_rejection_that_created_nothing(
        monkeypatch, _batch_every_group):
    """A 429 / 529 rejects before any batch exists, so it is safe to retry."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_TRANSIENT_BACKOFF_S", 0.0)
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = prov.client.messages.batches
    b.create = AsyncMock(side_effect=[_status_error(429), NS(id="batch_ok")])
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(return_value=_AsyncIter([_batch_entry("score-0", _SCORES_JSON)]))

    results = {r.item_id: r for r in await prov.score_items(_two_inputs())}
    assert results["1"].relevance_score == 80
    assert b.create.await_count == 2


def _poll_quickly(prov, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from ai_news import config

    monkeypatch.setattr(config, "BATCH_POLL_INTERVAL_S", 1)
    monkeypatch.setattr(config, "BATCH_MAX_WAIT_S", 10_000)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    return prov.client.messages.batches


async def test_await_batch_polls_through_transient_errors(monkeypatch):
    """A failed retrieve is not a failed batch: it used to abandon (and
    cancel) a healthy batch and re-score everything at full price (LLM-5)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = _poll_quickly(prov, monkeypatch)
    b.retrieve = AsyncMock(side_effect=[
        _status_error(500), _connection_error(), NS(processing_status="in_progress"),
        _status_error(529), NS(processing_status="ended"),
    ])
    await prov._await_batch("batch_1")
    assert b.retrieve.await_count == 5


async def test_await_batch_polls_through_a_504_and_a_timeout(monkeypatch):
    """A poll is an idempotent GET: a gateway 504 or a timed-out retrieve is
    polled through like any other blip (review of LLM-5), not treated as
    the messages call's "the wait already ran out"."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = _poll_quickly(prov, monkeypatch)
    b.retrieve = AsyncMock(side_effect=[
        _status_error(504), _api_error(), NS(processing_status="ended"),
    ])
    await prov._await_batch("batch_1")
    assert b.retrieve.await_count == 3


async def test_await_batch_gives_up_after_consecutive_poll_errors(monkeypatch):
    from anthropic import APIStatusError
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import _BATCH_POLL_ERRORS_MAX

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = _poll_quickly(prov, monkeypatch)
    b.retrieve = AsyncMock(side_effect=_status_error(503))
    with pytest.raises(APIStatusError):
        await prov._await_batch("batch_1")
    assert b.retrieve.await_count == _BATCH_POLL_ERRORS_MAX + 1


async def test_await_batch_non_transient_poll_error_raises_at_once(monkeypatch):
    from anthropic import APIStatusError
    from unittest.mock import AsyncMock

    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = _poll_quickly(prov, monkeypatch)
    b.retrieve = AsyncMock(side_effect=_status_error(404))
    with pytest.raises(APIStatusError):
        await prov._await_batch("batch_1")
    b.retrieve.assert_awaited_once()


class _DroppingIter(_AsyncIter):
    """batches.results() whose stream drops after its items."""

    def __init__(self, items, exc):
        super().__init__(items)
        self._exc = exc

    async def __anext__(self):
        if not self._items:
            raise self._exc
        return self._items.pop(0)


def _billed_entry(custom_id, text):
    from types import SimpleNamespace as NS

    entry = _batch_entry(custom_id, text)
    entry.result.message.usage = NS(input_tokens=100, output_tokens=10)
    return entry


async def test_run_batch_streams_the_results_again_after_a_drop(monkeypatch):
    """A completed batch is not thrown away for one dropped download: the
    stream is read again once, and an entry seen on both reads is noted in
    the cost ledger once (LLM-5)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    import httpx

    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_TRANSIENT_BACKOFF_S", 0.0)
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_1"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(side_effect=[
        _DroppingIter([_billed_entry("score-0", "A")], httpx.ReadError("dropped")),
        _AsyncIter([_billed_entry("score-0", "A"), _billed_entry("score-1", "B")]),
    ])
    requests = [ClaudeProvider._batch_request(f"score-{i}", "claude-sonnet-5-6", "s", "u")
                for i in range(2)]

    assert await prov._run_batch(requests) == {"score-0": "A", "score-1": "B"}
    assert len(prov.drain_usage()) == 2


async def test_run_batch_second_stream_failure_raises_but_keeps_the_billed_entries(
        monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    import httpx

    from ai_news.llm import provider as provider_mod

    monkeypatch.setattr(provider_mod, "_TRANSIENT_BACKOFF_S", 0.0)
    prov = ClaudeProvider(api_key="sk-ant-test", use_batch=True)
    b = prov.client.messages.batches
    b.create = AsyncMock(return_value=NS(id="batch_1"))
    b.retrieve = AsyncMock(return_value=NS(processing_status="ended"))
    b.results = AsyncMock(side_effect=[
        _DroppingIter([_billed_entry("score-0", "A")], httpx.ReadError("dropped")),
        _DroppingIter([], httpx.ReadError("dropped again")),
    ])
    requests = [ClaudeProvider._batch_request(f"score-{i}", "claude-sonnet-5-6", "s", "u")
                for i in range(2)]

    with pytest.raises(httpx.ReadError):
        await prov._run_batch(requests)
    assert len(prov.drain_usage()) == 1  # score-0 was billed: still ledgered
