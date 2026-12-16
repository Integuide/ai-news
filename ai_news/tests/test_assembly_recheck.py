"""The assembly editor's one-shot completeness question.

2026-10-08: the editor returned three stories, no Quick Takes from a pool of
100+ quotable posts, and no Notable AI Releases line on the day Claude Haiku
5.5 launched (its posts scored 88-91). The answer was a valid object, so no
parser or repair path fired and the preview was simply thin until the
maintainer replied. Now the tool loop asks once whether that was deliberate,
and a section still missing afterwards lands in OPERATIONAL NOTES.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from ai_news import anomalies, config
from ai_news.llm.provider import (
    _QT_RECHECK_MIN_QUOTABLE,
    AssembleCandidate,
    ClaudeProvider,
    _assembly_completeness_problem,
    _assembly_recheck_prompt,
)


def _msg(text, stop="end_turn"):
    return NS(content=[NS(type="text", text=text)], stop_reason=stop)


def _cards(n: int, *, quotable: bool = True) -> list[AssembleCandidate]:
    return [AssembleCandidate(f"q{i}", f"take {i}", f"https://x.com/a/status/{i}",
                              quotable=quotable) for i in range(n)]


def _answer(**fields) -> str:
    base = {"subject": "Digest: s", "items": [{"item_id": "a", "blurb": "b"}],
            "quick_takes": [], "releases": []}
    base.update(fields)
    return json.dumps(base)


async def _loop(prov, recheck, **kw):
    return await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "go"}], max_turns=4,
        expect_json_object=True, recheck=recheck, **kw)


# --- the trigger -------------------------------------------------------------


def test_no_cards_from_a_quotable_pool_is_a_problem():
    problem = _assembly_completeness_problem(json.loads(_answer()), _cards(12))
    assert problem == ('"quick_takes" is empty although the QUICK-TAKE '
                       'CANDIDATES list holds 12 quotable posts')
    # A missing field reads the same as an empty one.
    no_field = json.loads(_answer())
    del no_field["quick_takes"]
    assert _assembly_completeness_problem(no_field, _cards(12)) == problem


def test_a_thin_or_unquotable_pool_is_not_a_problem():
    answer = json.loads(_answer())
    small = _cards(_QT_RECHECK_MIN_QUOTABLE - 1)
    assert _assembly_completeness_problem(answer, small) is None
    # Unquotable candidates can't become cards, so they don't count.
    assert _assembly_completeness_problem(answer, _cards(20, quotable=False)) is None
    assert _assembly_completeness_problem(answer, None) is None
    # Cards present → nothing to ask.
    picked = json.loads(_answer(quick_takes=[{"item_id": "q1", "blurb": ""}]))
    assert _assembly_completeness_problem(picked, _cards(12)) is None


def test_releases_alone_never_trigger_the_question():
    """An empty register is a normal day, so it can't be a trigger — the
    card-triggered question asks the editor to re-check releases instead."""
    answer = json.loads(_answer(quick_takes=[{"item_id": "q1"}]))
    del answer["releases"]
    assert _assembly_completeness_problem(answer, _cards(12)) is None
    prompt = _assembly_recheck_prompt(json.loads(_answer()), _cards(12))
    assert "Notable AI Releases" in prompt and "releases that are missing" in prompt


def test_switched_off_cards_are_never_a_problem(monkeypatch):
    monkeypatch.setattr(config, "QUICK_TAKES_MAX", 0)
    assert _assembly_completeness_problem({"items": []}, _cards(50)) is None


def test_recheck_prompt_names_the_problem_and_allows_deliberate():
    prompt = _assembly_recheck_prompt(json.loads(_answer()), _cards(7))
    assert "holds 7 quotable posts" in prompt
    assert "send it again unchanged" in prompt
    assert "COMPLETE JSON object" in prompt and "do not use any more tools" in prompt
    assert _assembly_recheck_prompt(
        json.loads(_answer(quick_takes=[{"item_id": "q1"}])), _cards(7)) is None


# --- the tool loop -----------------------------------------------------------


async def test_tool_loop_asks_once_and_takes_the_fuller_answer():
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin, full = _answer(), _answer(quick_takes=[{"item_id": "q1", "blurb": "x"}])
    prov.client.messages.create = AsyncMock(side_effect=[_msg(thin), _msg(full)])
    resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == full
    calls = prov.client.messages.create.call_args_list
    assert len(calls) == 2
    second = calls[1].kwargs
    assert second["tool_choice"] == {"type": "none"}
    msgs = second["messages"]
    assert msgs[-2]["role"] == "assistant"  # the thin answer, replayed
    assert msgs[-1]["role"] == "user" and "holds 5 quotable posts" in msgs[-1]["content"]


async def test_tool_loop_skips_the_question_when_nothing_is_missing():
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(
        return_value=_msg(_answer(quick_takes=[{"item_id": "q1"}])))
    await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert prov.client.messages.create.await_count == 1


async def test_tool_loop_accepts_a_deliberate_unchanged_answer():
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin = _answer()
    prov.client.messages.create = AsyncMock(side_effect=[_msg(thin), _msg(thin)])
    resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == thin
    assert prov.client.messages.create.await_count == 2  # asked once, never twice


async def test_tool_loop_keeps_the_original_when_the_reply_is_partial(caplog):
    """A reply that answers only the question (a lone "quick_takes" patch)
    would lose the stories — keep the original instead."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin = _answer()
    patch = json.dumps({"quick_takes": [{"item_id": "q1"}]})
    prov.client.messages.create = AsyncMock(side_effect=[_msg(thin), _msg(patch)])
    with caplog.at_level("WARNING"):
        resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == thin
    assert "keeping the original answer" in caplog.text and "lost" in caplog.text


async def test_tool_loop_keeps_the_original_when_the_reply_empties_the_stories(caplog):
    """Every key kept but "items" emptied (a model over-correcting "move a
    story to the cards") would send assembly to the stub — keep the original."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin = _answer()
    emptied = _answer(items=[], quick_takes=[{"item_id": "q1"}])
    prov.client.messages.create = AsyncMock(side_effect=[_msg(thin), _msg(emptied)])
    with caplog.at_level("WARNING"):
        resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == thin
    assert "lost ['items']" in caplog.text


async def test_tool_loop_accepts_a_story_moved_to_the_cards():
    """Fewer stories is a legitimate re-check outcome — only EMPTY is refused."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin = _answer(items=[{"item_id": "a", "blurb": "b"}, {"item_id": "c", "blurb": "d"}])
    moved = _answer(quick_takes=[{"item_id": "c"}])
    prov.client.messages.create = AsyncMock(side_effect=[_msg(thin), _msg(moved)])
    resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == moved


async def test_tool_loop_accepts_a_reply_that_only_adds_a_release():
    """The question's other half: zero cards kept on purpose, but the missing
    release line added — every key kept, nothing emptied, so it stands (#761
    review)."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin = _answer()
    released = _answer(releases=[{"item_id": "a", "name": "Claude Haiku 5.5",
                                  "note": "cheapest Claude tier"}])
    prov.client.messages.create = AsyncMock(side_effect=[_msg(thin), _msg(released)])
    resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == released
    assert prov.client.messages.create.await_count == 2


async def test_tool_loop_keeps_the_original_when_the_reply_is_prose(caplog):
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin = _answer()
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(thin), _msg("Yes, that was deliberate.")])
    with caplog.at_level("WARNING"):
        resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == thin
    assert "keeping the original answer" in caplog.text


async def test_tool_loop_keeps_the_original_when_the_recheck_reply_is_cut_off(caplog):
    """A re-check reply that stopped at max_tokens is not the complete object,
    whatever parses: here it is a full, fuller answer, and the original still
    stands (reviewer finding, #935)."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin = _answer()
    fuller = _msg(_answer(quick_takes=[{"item_id": "q1"}]))
    fuller.stop_reason = "max_tokens"
    prov.client.messages.create = AsyncMock(side_effect=[_msg(thin), fuller])
    with caplog.at_level("WARNING"):
        resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == thin
    assert "keeping the original answer" in caplog.text


async def test_tool_loop_tightens_the_rechecked_answer():
    """Format repair → re-check → length repair, each continuing the same
    conversation: an over-length card note added on the re-check still goes
    back to the writer."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin = _answer()
    long_note = " ".join(f"word{i}" for i in range(200))
    fuller = _answer(quick_takes=[{"item_id": "q1", "blurb": long_note}])
    tight = _answer(quick_takes=[{"item_id": "q1", "blurb": "short"}])
    prov.client.messages.create = AsyncMock(side_effect=[
        _msg("Thinking aloud, no JSON."), _msg(thin), _msg(fuller), _msg(tight)])
    from ai_news.llm.provider import _ASSEMBLY_LENGTH_SPECS, _length_complaints
    resp = await _loop(
        prov, lambda p: _assembly_recheck_prompt(p, _cards(5)),
        length_check=lambda p: _length_complaints(p, _ASSEMBLY_LENGTH_SPECS))
    assert resp.content[0].text == tight
    msgs = prov.client.messages.create.call_args_list[3].kwargs["messages"]
    assert [m["role"] for m in msgs] == [
        "user", "assistant", "user", "assistant", "user", "assistant", "user"]


# --- assemble(): wiring + the OPERATIONAL NOTES line --------------------------


async def test_assemble_wires_the_recheck_and_notes_a_section_still_missing(monkeypatch):
    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    anomalies.drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test")
    seen: dict = {}

    async def fake_loop(**kwargs):
        seen.update(kwargs)
        return _msg(_answer())

    prov._run_tool_loop = fake_loop
    cands = [AssembleCandidate("a", "T", "https://u", "s", "S", relevance_score=90)]
    result = await prov.assemble(cands, recent=[], target=3,
                                 quick_take_candidates=_cards(9))
    assert result.items and result.quick_takes == []
    assert "holds 9 quotable posts" in seen["recheck"](json.loads(_answer()))
    notes = anomalies.drain_anomalies()
    assert len(notes) == 1 and notes[0]["stage"] == "assembly"
    assert notes[0]["message"].startswith(
        "no Quick Takes today (the editor was asked once to re-check): ")
    assert notes[0]["message"].endswith("reply with cards if you want them")
    assert "holds 9 quotable posts" in notes[0]["message"]


async def test_assemble_takes_the_rechecked_cards_end_to_end(monkeypatch):
    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    anomalies.drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(side_effect=[
        _msg(_answer()),
        _msg(_answer(quick_takes=[{"item_id": "q2", "blurb": "why"}])),
    ])
    cands = [AssembleCandidate("a", "T", "https://u", "s", "S", relevance_score=90)]
    result = await prov.assemble(cands, recent=[], target=3,
                                 quick_take_candidates=_cards(6))
    assert [q.item_id for q in result.quick_takes] == ["q2"]
    assert prov.client.messages.create.await_count == 2
    assert anomalies.drain_anomalies() == []


async def test_batch_path_cannot_ask_but_still_notes_it(monkeypatch):
    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", False)
    anomalies.drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._complete = AsyncMock(return_value=_answer())
    cands = [AssembleCandidate("a", "T", "https://u", "s", "S", relevance_score=90)]
    await prov.assemble(cands, recent=[], target=3, quick_take_candidates=_cards(9))
    notes = anomalies.drain_anomalies()
    assert len(notes) == 1 and "re-check" not in notes[0]["message"]
    assert notes[0]["message"].startswith("no Quick Takes today: ")


async def test_a_failover_inside_the_format_repair_sticks_for_the_recheck(monkeypatch):
    """LLM-1 (2026-11-07 audit): the corrective continuations closed over the
    turn-start ``model``, so after the format repair failed over to the
    fallback the recheck went back to the primary — a second failover in one
    loop, handed the fallback's content. They now read the model
    ``_create_checked`` last reported."""
    monkeypatch.setattr(config, "ASSEMBLY_FALLBACK_MODEL", "claude-opus-4-8")
    prov = ClaudeProvider(api_key="sk-ant-test")
    thin, full = _answer(), _answer(quick_takes=[{"item_id": "q1", "blurb": "x"}])
    refusal = NS(content=[], stop_reason="refusal", stop_details=None)
    prov.client.messages.create = AsyncMock(side_effect=[
        _msg("Here is my answer in prose."),  # primary: not a JSON object
        refusal,                              # primary refuses the re-emit…
        _msg(thin),                           # …the fallback answers it
        _msg(full),                           # the recheck
    ])
    resp = await _loop(prov, lambda p: _assembly_recheck_prompt(p, _cards(5)))
    assert resp.content[0].text == full
    models = [c.kwargs["model"] for c in prov.client.messages.create.call_args_list]
    assert models == ["claude-fable-5", "claude-fable-5", "claude-opus-4-8", "claude-opus-4-8"]
