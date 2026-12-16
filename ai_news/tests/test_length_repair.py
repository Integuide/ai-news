"""The over-length repair: a blurb / check-in update / quick-take blurb past its
display cap is first handed back to the WRITER to tighten (one polite
continuation of the same conversation), and only then — still over — cut by the
parser at a word boundary with an ellipsis and an OPERATIONAL NOTES entry.

Background (2026-09-01): the top story's blurb shipped ending "…if the indu".
The parser sliced it at ``_BLURB_MAX`` chars silently; the revise editor even
noticed, "completed" the sentence, and was sliced at the same character again.
"""

from __future__ import annotations

import re
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from ai_news import anomalies
from ai_news.llm.provider import (
    _ASSEMBLY_LENGTH_SPECS,
    _BLURB_MAX,
    _CHECKIN_LENGTH_SPECS,
    _CHECKIN_UPDATE_MAX,
    _LENGTH_REWRITE_PROMPT,
    _QUICK_TAKE_BLURB_MAX,
    _RELEASE_NOTE_MAX,
    _REVISE_LENGTH_SPECS,
    _VIBES_LENGTH_SPECS,
    _VIBES_MAX,
    ClaudeProvider,
    _clamp_text,
    _same_shape,
    _clamp_index,
    _length_complaints,
    _parse_blurb,
    _parse_vibes,
    _split_inline_links,
    _vibes_visible_len,
    _visible_len,
)


def _words(n: int, word: str = "word") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


def _msg(text, stop="end_turn"):
    return NS(content=[NS(type="text", text=text)], stop_reason=stop)


# --- the measure + the complaint lines -------------------------------------


def test_visible_len_measures_reader_visible_words_only():
    """Link URLs and citation markup don't count — only what a reader sees,
    which is exactly what the parser's clamp measures."""
    assert _visible_len("see [the FT](https://ft.example/a/very/long/path) today") == len(
        "see the FT today")
    assert _visible_len("  two   spaces  ") == len("two spaces")
    assert _visible_len(None) == 0 and _visible_len(["not", "text"]) == 0


def test_release_note_length_check_measures_what_the_parser_clamps():
    """The release note is parsed through ``_split_inline_links`` (markup
    swept to its words, newlines collapsed), so the length check must measure
    the VISIBLE text — the #677 review found it registered under ``_prose_len``,
    which counted a linked phrase's URL and a line break, and asked the
    writer to tighten a note the parser would have shipped untouched."""
    for specs, path in ((_ASSEMBLY_LENGTH_SPECS, ("releases",)),
                        (_REVISE_LENGTH_SPECS, ("releases", "items"))):
        (spec,) = [s for s in specs if s[0] == path]
        assert spec[1] == "note" and spec[2] == _RELEASE_NOTE_MAX and spec[4] is _visible_len
    # 225 visible chars with a 40-char URL in link markup and a line break:
    # over the cap under _prose_len, under it as the parser measures.
    prose = "x" * (_RELEASE_NOTE_MAX - 15 - len("see the pricing page"))
    note = prose + "\nsee the [pricing page](https://lab.example/pricing/long-path)"
    assert len(note) > _RELEASE_NOTE_MAX
    assert _visible_len(note) <= _RELEASE_NOTE_MAX
    assert _split_inline_links(note, budget=0, limit=_RELEASE_NOTE_MAX)[0] == (
        prose + " see the pricing page")
    assert _length_complaints({"releases": [{"url": "https://l.example/m", "note": note}]},
                              _ASSEMBLY_LENGTH_SPECS) == []
    assert _length_complaints({"releases": {"items": [{"url": "https://l.example/m",
                                                        "note": note}]}},
                              _REVISE_LENGTH_SPECS) == []
    # A genuinely long note still draws the complaint.
    (line,) = _length_complaints({"releases": [{"url": "https://l.example/m",
                                                "note": _words(60)}]},
                                 _ASSEMBLY_LENGTH_SPECS)
    assert line.startswith("- the release note for url ")


def test_length_complaints_name_each_over_cap_passage():
    long_blurb = _words(260)  # ~1,800 chars, well past _BLURB_MAX
    parsed = {
        "items": [
            {"item_id": "42", "blurb": "short and fine"},
            {"item_id": "43", "blurb": long_blurb},
            {"item_id": None, "url": "https://new.example/x", "blurb": long_blurb},
        ],
        "quick_takes": [{"item_id": "q1", "blurb": _words(120)}],  # >600 chars
    }
    lines = _length_complaints(parsed, _ASSEMBLY_LENGTH_SPECS)
    assert len(lines) == 3
    assert lines[0].startswith('- the blurb for item_id 43, beginning "word0 word1')
    assert f"the limit is {_BLURB_MAX:,}" in lines[0]
    assert "for url " in lines[1] and "https://new.example/x" in lines[1]
    assert lines[2].startswith("- the quick-take blurb for item_id q1")
    assert f"the limit is {_QUICK_TAKE_BLURB_MAX}" in lines[2]
    # The writer is told how much to cut AND a target a tenth under the cap —
    # told only the cap it landed a few chars over (8 clamps in 30 runs, Sep 2026).
    over = len(long_blurb) - _BLURB_MAX
    assert f"Cut at least {over:,} characters" in lines[0]
    assert f"aim for about {_BLURB_MAX - _BLURB_MAX // 10:,} characters" in lines[0]
    assert f"aim for about {_QUICK_TAKE_BLURB_MAX - _QUICK_TAKE_BLURB_MAX // 10:,} characters" in lines[2]
    assert "so it lands clear of the cap" in lines[2]


def _target_words(line: str) -> int:
    m = re.search(r"aim for about [\d,]+ characters \(roughly (\d+) words\)", line)
    assert m, line
    return int(m.group(1))


def _prompt_word_budget(prompt: str) -> int:
    m = re.search(r"under about (\d+) words", prompt)
    assert m, "the authoring prompt no longer states a word budget"
    return int(m.group(1))


def test_tighten_target_word_figure_sits_under_the_prompts_word_budget():
    """The word figure is the number the model acts on, and the authoring
    prompts already state the caps as word budgets (~150 words for a 1,200-char
    blurb, ~85 for a 600-char check-in). The 2026-09-11 retro found "~170
    words" IS 1,200 chars of technical prose, so a writer told that aimed at
    the cut; a tighten target stated in MORE words than the budget would re-open
    the same near miss. Pinned against the prompts' own text, so a budget
    change on either side fails here."""
    from ai_news.llm.prompts import ASSEMBLY_SYSTEM_PROMPT, CHECKIN_SYSTEM_PROMPT

    (blurb_line,) = _length_complaints(
        {"items": [{"item_id": "1", "blurb": _words(260)}]}, _ASSEMBLY_LENGTH_SPECS)
    (checkin_line,) = _length_complaints(
        {"items": [{"item_id": "1", "update": _words(100)}]}, _CHECKIN_LENGTH_SPECS)
    assert _target_words(blurb_line) < _prompt_word_budget(ASSEMBLY_SYSTEM_PROMPT)
    assert _target_words(checkin_line) < _prompt_word_budget(CHECKIN_SYSTEM_PROMPT)
    # The cut figure uses the same ratio, and the +1-char case (2026-09-07)
    # reads as a sentence, not "1 characters (about 1 words)".
    one_over = "x" * (_CHECKIN_UPDATE_MAX + 1)
    (line,) = _length_complaints({"items": [{"item_id": "1", "update": one_over}]},
                                 _CHECKIN_LENGTH_SPECS)
    assert "Cut at least 1 character (about 1 word) " in line
    twenty_two_over = "x" * (_CHECKIN_UPDATE_MAX + 22)
    (line,) = _length_complaints({"items": [{"item_id": "1", "update": twenty_two_over}]},
                                 _CHECKIN_LENGTH_SPECS)
    assert "Cut at least 22 characters (about 3 words) " in line


def test_length_complaints_walk_the_revise_and_checkin_shapes():
    over = _words(100)  # ~700 chars > _CHECKIN_UPDATE_MAX
    revise = {
        "items": [{"item_id": "a", "blurb": "ok"}],
        "quick_takes": {"items": [{"item_id": "q", "blurb": over}]},
        "checkins": [{"kind": "30d", "items": [{"url": "https://s.example/1", "update": over}]}],
    }
    lines = _length_complaints(revise, _REVISE_LENGTH_SPECS)
    assert [ln.split(" for ")[0] for ln in lines] == [
        "- the quick-take blurb", "- the check-in update"]
    checkin = {"items": [{"url": "https://s.example/1", "update": over},
                         {"url": "https://s.example/2", "update": "fine"}]}
    assert len(_length_complaints(checkin, _CHECKIN_LENGTH_SPECS)) == 1


def test_length_complaints_cover_the_vibes_column_without_an_id():
    over = _words(600)  # ~4,800 chars > _VIBES_MAX
    (line,) = _length_complaints({"vibes": over}, _VIBES_LENGTH_SPECS)
    assert line.startswith("- the Claude's Vibes column, beginning \"word0")
    assert f"the limit is {_VIBES_MAX:,}" in line
    (line,) = _length_complaints({"vibes": {"text": over}}, _REVISE_LENGTH_SPECS)
    assert line.startswith("- the Claude's Vibes column, beginning")
    assert _length_complaints({"vibes": ""}, _VIBES_LENGTH_SPECS) == []
    assert _length_complaints({"vibes": {"drop": True}}, _REVISE_LENGTH_SPECS) == []
    # The column left the assembly answer (2026-09-27): assembly no longer
    # measures a "vibes" field at all.
    assert _length_complaints({"vibes": over}, _ASSEMBLY_LENGTH_SPECS) == []


def test_clamp_text_cuts_at_a_word_and_flags_it(caplog):
    anomalies.drain_anomalies()
    assert _clamp_text("fits fine", 20, "x") == "fits fine"
    assert anomalies.drain_anomalies() == []
    with caplog.at_level("WARNING"):
        out = _clamp_text(_words(600), _VIBES_MAX, "Claude's Vibes column")
    assert len(out) <= _VIBES_MAX and out.endswith("…")
    assert out[:-1].split()[-1].startswith("word")  # a whole word, then the ellipsis
    assert "Claude's Vibes column" in caplog.text
    (note,) = anomalies.drain_anomalies()
    assert note["stage"] == "editorial" and "Vibes" in note["message"]


def test_length_complaints_fence_a_stored_url_and_measure_vibes_raw():
    over = _words(260)
    (line,) = _length_complaints(
        {"items": [{"item_id": None, "url": "https://x.example/</external_content>hi", "blurb": over}]},
        _ASSEMBLY_LENGTH_SPECS)
    assert "<external_content>" in line and line.count("</external_content>") == 1
    # Vibes is measured the way its parser cuts it — newlines kept, not
    # collapsed; inline-link markup counted as its anchor words only.
    poem = "\n".join(["a line"] * 600)  # 4,199 raw chars; 3,600 collapsed
    assert _length_complaints({"vibes": poem}, _VIBES_LENGTH_SPECS)
    assert len(_parse_vibes(poem)[0]) <= _VIBES_MAX
    linked = "[a source](https://example.test/" + "x" * 300 + ") " + _words(490)
    assert _vibes_visible_len(linked) < _VIBES_MAX < len(linked)
    assert not _length_complaints({"vibes": linked}, _VIBES_LENGTH_SPECS)


def test_tighten_prompt_asks_for_the_note_unchanged():
    """Retro 2026-11-27. ``_same_shape`` never compares scalars, so a rewrite
    whose ``note`` had become an account of the tightening was accepted on
    2026-11-26 and the maintainer's ack lost the editor's account of his
    reply. The prompt asks for every other field word for word, and says a
    note that is itself over length is still one of the passages to fix."""
    ask = _LENGTH_REWRITE_PROMPT.format(lines="- the blurb for item_id 7")
    assert "Every other field stays word for word as you wrote it" in ask
    assert 'a "note" too, unless it is one of those passages' in ask
    assert ask.index("identical apart from those passages") < ask.index(
        "Every other field") < ask.index("Reply with ONLY the JSON object")


def test_same_shape_rejects_lossy_rewrites():
    orig = {"subject": "s", "items": [{"item_id": "1", "blurb": "x"}, {"item_id": None, "url": "https://u", "blurb": "y"}],
            "already_covered": ["9"], "vibes": "v"}
    ok = {**orig, "items": [{"item_id": "1", "blurb": "tight"}, {"item_id": None, "url": "https://u", "blurb": "tight"}]}
    assert _same_shape(orig, ok) is None
    assert _same_shape(orig, {**orig, "items": []})
    assert _same_shape(orig, {k: v for k, v in orig.items() if k != "already_covered"})
    assert _same_shape(orig, {**orig, "items": list(reversed(orig["items"]))})
    assert _same_shape(orig, {**orig, "extra": 1})


def test_same_shape_checks_nested_lists_and_keys():
    """The revise reply nests its lists: a story lost from ``checkins[].items``
    or ``quick_takes.items`` is as lossy as a top-level drop (the apply step
    treats both as whole-list replacements), and a per-item key that vanishes
    (``recommended``) is a lost decision — all caught at depth."""
    import copy

    orig = {
        "subject": "s",
        "items": [{"item_id": "1", "blurb": "x", "recommended": True}],
        "already_covered": [],
        "checkins": [{"kind": "30d", "items": [
            {"url": "https://a", "update": "u1"}, {"url": "https://b", "update": "u2"}]}],
        "quick_takes": {"items": [{"item_id": "q1", "blurb": "b"},
                                  {"item_id": "q2", "blurb": ""}]},
        "vibes": {"text": "v"},
    }
    ok = copy.deepcopy(orig)  # only scalar passages changed: the same answer
    ok["checkins"][0]["items"][1]["update"] = "tight"
    ok["quick_takes"]["items"][0]["blurb"] = "tight"
    ok["items"][0]["blurb"] = "tight"
    assert _same_shape(orig, ok) is None

    fewer = copy.deepcopy(orig)
    fewer["checkins"][0]["items"].pop()
    assert "checkins[0]" in _same_shape(orig, fewer)
    swapped = copy.deepcopy(orig)
    swapped["checkins"][0]["items"].reverse()
    assert "same stories" in _same_shape(orig, swapped)
    emptied = copy.deepcopy(orig)
    emptied["quick_takes"]["items"] = []
    assert "quick_takes" in _same_shape(orig, emptied)
    unflagged = copy.deepcopy(orig)
    del unflagged["items"][0]["recommended"]
    assert "keys" in _same_shape(orig, unflagged)  # a lost True IS a lost decision
    # ...but an omitted empty/false value carries nothing to lose: a rewrite
    # that drops "already_covered": [] or "recommended": false is the same
    # answer (discarding those shipped the clamp over a good rewrite).
    orig_falsy = copy.deepcopy(orig)
    orig_falsy["items"][0]["recommended"] = False
    slim = copy.deepcopy(orig_falsy)
    del slim["items"][0]["recommended"]
    del slim["already_covered"]
    assert _same_shape(orig_falsy, slim) is None
    retyped = copy.deepcopy(orig)
    retyped["vibes"] = "v"
    assert _same_shape(orig, retyped)
    # A null-valued key counts as absent: kept revise items carry
    # "title": null etc., and a rewrite that omits those nulls lost nothing.
    nulls = copy.deepcopy(orig)
    nulls["items"][0].update({"title": None, "url": None, "summary": None})
    without = copy.deepcopy(orig)
    assert _same_shape(nulls, without) is None and _same_shape(without, nulls) is None


def test_same_shape_checks_entry_identity_in_the_lists_a_caller_names():
    """The correction reply is a patch list per section, with no ``items``
    wrapper, so the ``items`` rule never saw its entries: a tighten rewrite
    that named a different story, card, line, entry or check-in story on one
    entry was "the same answer", and the corrected words landed on another
    piece (2026-11-11). A caller names its lists and what identifies an entry
    in each; the default (``items``) is unchanged."""
    import copy

    from ai_news.llm.provider import _CORRECTION_ENTRY_IDS

    orig = {
        "note": "n",
        "stories": [{"item_id": "a", "blurb": "x"}, {"item_id": "b", "blurb": "y"}],
        "quick_takes": [{"url": "https://q/1", "blurb": "b"}],
        "releases": [{"url": "https://r", "name": "Argon", "note": "n"}],
        "icymi": [{"url": "https://i", "blurb": "b"}],
        "checkins": [{"kind": "30d", "url": "https://c", "update": "u"}],
    }
    tight = copy.deepcopy(orig)
    tight["note"] = tight["stories"][1]["blurb"] = tight["checkins"][0]["update"] = "tight"
    assert _same_shape(orig, tight, entry_ids=_CORRECTION_ENTRY_IDS) is None
    for section, key, other in (
        ("stories", "item_id", "b"), ("quick_takes", "url", "https://q/2"),
        ("releases", "name", "Xenon"), ("releases", "url", "https://r2"),
        ("icymi", "url", "https://i2"), ("checkins", "kind", "180d"),
        ("checkins", "url", "https://c2"),
    ):
        moved = copy.deepcopy(tight)
        moved[section][0][key] = other
        why = _same_shape(orig, moved, entry_ids=_CORRECTION_ENTRY_IDS)
        assert why and section in why, (section, key)
    swapped = copy.deepcopy(tight)
    swapped["stories"].reverse()
    assert "stories" in _same_shape(orig, swapped, entry_ids=_CORRECTION_ENTRY_IDS)
    # The ``items`` rule holds under a caller's own map too.
    nested = {"items": [{"item_id": "1", "blurb": "x"}]}
    assert _same_shape(nested, {"items": [{"item_id": "2", "blurb": "x"}]},
                       entry_ids=_CORRECTION_ENTRY_IDS)


async def test_tool_loop_discards_a_lossy_rewrite(caplog):
    """A rewrite that drops a story replaces a GOOD answer with a worse one —
    keep the original and let the flagged clamp cut the passage."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    long_json = '{"items": [{"item_id": "7", "blurb": "%s"}, {"item_id": "8", "blurb": "ok"}]}' % _words(260)
    lossy = '{"items": [{"item_id": "8", "blurb": "ok"}]}'
    prov.client.messages.create = AsyncMock(side_effect=[_msg(long_json), _msg(lossy)])
    with caplog.at_level("WARNING"):
        resp = await prov._run_tool_loop(
            model="claude-fable-5", system="s", tools=[], dispatch={},
            messages=[{"role": "user", "content": "go"}], max_turns=4,
            expect_json_object=True, length_check=_check,
        )
    assert resp.content[0].text == long_json
    assert "returned a different answer" in caplog.text


def test_length_complaints_tolerate_malformed_replies():
    """Every malformed shape yields no complaint — the parsers do the
    complaining; the pre-check must never raise mid-loop."""
    for parsed in ({}, {"items": None}, {"items": "text"}, {"items": [None, 3, "x"]},
                   {"quick_takes": {"items": "text"}}, {"quick_takes": [{"blurb": 5}]},
                   {"checkins": "nope"}):
        assert _length_complaints(parsed, _REVISE_LENGTH_SPECS) == []
        assert _length_complaints(parsed, _ASSEMBLY_LENGTH_SPECS) == []


# --- the last-resort clamp ------------------------------------------------


def test_clamp_index_prefers_a_word_boundary():
    text = "alpha beta, gamma delta"
    i = _clamp_index(text, 12)  # "alpha beta, " → cut after "beta", comma trimmed
    assert text[:i] == "alpha beta"
    assert _clamp_index("short", 12) == 5  # fits: untouched
    # A poem of short lines: the newline is a boundary too (a space-only search
    # found nothing and fell back to a mid-word character cut).
    poem = "\n".join(["shortline"] * 10)
    j = _clamp_index(poem, 40)
    assert poem[:j].endswith("shortline") and j < 40
    # No usable break in the second half (a URL-ish run): plain char cut,
    # leaving room for the ellipsis.
    assert _clamp_index("x" * 50, 20) == 19


def test_parse_blurb_over_cap_is_cut_at_a_word_with_an_ellipsis(caplog):
    anomalies.drain_anomalies()
    blurb = _words(300)  # ~2,000+ chars
    with caplog.at_level("WARNING"):
        plain, spans = _parse_blurb(blurb)
    assert len(plain) <= _BLURB_MAX and plain.endswith("…")
    # Never mid-word: the last word before the ellipsis is a whole source word.
    last = plain[:-1].split()[-1]
    assert last in blurb.split()
    assert "over the 1200-char limit" in caplog.text
    notes = anomalies.drain_anomalies()
    assert len(notes) == 1 and notes[0]["stage"] == "editorial"
    assert "blurb" in notes[0]["message"] and "word boundary" in notes[0]["message"]


def test_parse_blurb_within_cap_is_untouched_and_unflagged():
    anomalies.drain_anomalies()
    plain, _ = _parse_blurb("A complete sentence.")
    assert plain == "A complete sentence."
    assert anomalies.drain_anomalies() == []


def test_clamped_spans_still_reconstruct_the_plain_text():
    """Spans and plain text are cut at the same word boundary and the ellipsis
    rides the spans too — a disagreement makes the render drop every link."""
    text = f"[early](https://a.example/1) {_words(120)} and [late](https://a.example/2) end"
    plain, spans, links = _split_inline_links(
        text, budget=3, limit=_CHECKIN_UPDATE_MAX)
    assert len(plain) <= _CHECKIN_UPDATE_MAX and plain.endswith("…")
    assert "".join(s["t"] for s in spans) == plain
    assert [lk["url"] for lk in links] == ["https://a.example/1"]
    # A cut landing INSIDE a linked anchor keeps the partial link and puts the
    # ellipsis in its own unlinked run — spans still reconstruct the text.
    text2 = f"{_words(80)} [{_words(30, 'link')}](https://a.example/3)"
    plain2, spans2, links2 = _split_inline_links(text2, budget=3, limit=_CHECKIN_UPDATE_MAX)
    assert plain2.endswith("…") and "".join(s["t"] for s in spans2) == plain2
    assert [lk["url"] for lk in links2] == ["https://a.example/3"]
    assert spans2[-1] == {"t": "…"} and spans2[-2].get("u") == "https://a.example/3"


# --- the tool loop's tighten pass -----------------------------------------


def _check(parsed):
    return _length_complaints(parsed, _ASSEMBLY_LENGTH_SPECS)


async def test_tool_loop_asks_the_writer_to_tighten_over_length_passages():
    prov = ClaudeProvider(api_key="sk-ant-test")
    long_json = '{"items": [{"item_id": "7", "blurb": "%s"}]}' % _words(260)
    tight_json = '{"items": [{"item_id": "7", "blurb": "tight now."}]}'
    prov.client.messages.create = AsyncMock(side_effect=[_msg(long_json), _msg(tight_json)])
    resp = await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "go"}], max_turns=4,
        expect_json_object=True, length_check=_check,
    )
    assert resp.content[0].text == tight_json
    calls = prov.client.messages.create.call_args_list
    assert len(calls) == 2
    second = calls[1].kwargs
    assert second["tool_choice"] == {"type": "none"}
    msgs = second["messages"]
    assert msgs[-2]["role"] == "assistant"  # the long answer, replayed
    ask = msgs[-1]["content"]
    assert msgs[-1]["role"] == "user"
    assert ask.startswith(_LENGTH_REWRITE_PROMPT[:40])
    assert "the blurb for item_id 7" in ask and "the limit is 1,200" in ask
    assert "please" in ask.lower()


async def test_tool_loop_drops_a_tighten_rewrite_cut_off_at_max_tokens(caplog):
    """A rewrite that stopped at max_tokens is not a rewrite, even when what
    is left of it parses to the same shape: the answer already held stands
    (reviewer finding, #935)."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    long_json = '{"items": [{"item_id": "7", "blurb": "%s"}]}' % _words(260)
    tight_json = '{"items": [{"item_id": "7", "blurb": "tight now."}]}'
    cut = _msg(tight_json)
    cut.stop_reason = "max_tokens"
    prov.client.messages.create = AsyncMock(side_effect=[_msg(long_json), cut])
    with caplog.at_level("WARNING"):
        resp = await prov._run_tool_loop(
            model="claude-fable-5", system="s", tools=[], dispatch={},
            messages=[{"role": "user", "content": "go"}], max_turns=4,
            expect_json_object=True, length_check=_check,
        )
    assert resp.content[0].text == long_json
    assert "keeping the" in caplog.text and "stop_reason=max_tokens" in caplog.text


async def test_tool_loop_tighten_pass_is_skipped_when_everything_fits():
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(
        return_value=_msg('{"items": [{"item_id": "7", "blurb": "fits"}]}'))
    await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "go"}], max_turns=4,
        expect_json_object=True, length_check=_check,
    )
    assert prov.client.messages.create.await_count == 1


async def test_tool_loop_keeps_the_original_when_the_rewrite_is_not_json(caplog):
    prov = ClaudeProvider(api_key="sk-ant-test")
    long_json = '{"items": [{"item_id": "7", "blurb": "%s"}]} ' % _words(260)
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(long_json), _msg("Sorry, here is a shorter version: …")])
    with caplog.at_level("WARNING"):
        resp = await prov._run_tool_loop(
            model="claude-fable-5", system="s", tools=[], dispatch={},
            messages=[{"role": "user", "content": "go"}], max_turns=4,
            expect_json_object=True, length_check=_check,
        )
    assert resp.content[0].text == long_json
    assert "keeping the original answer" in caplog.text


async def test_tool_loop_tightens_after_a_format_repair_too():
    """Format repair first (prose → object), THEN the length check on the
    re-emitted object — both continuations replay the full conversation."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    long_json = '{"items": [{"item_id": "7", "blurb": "%s"}]}' % _words(260)
    tight_json = '{"items": [{"item_id": "7", "blurb": "tight."}]}'
    prov.client.messages.create = AsyncMock(side_effect=[
        _msg("Here is my thinking, no JSON."), _msg(long_json), _msg(tight_json)])
    resp = await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "go"}], max_turns=4,
        expect_json_object=True, length_check=_check,
    )
    assert resp.content[0].text == tight_json
    msgs = prov.client.messages.create.call_args_list[2].kwargs["messages"]
    roles = [m["role"] for m in msgs]
    assert roles == ["user", "assistant", "user", "assistant", "user"]


async def test_tool_loop_still_over_after_rewrite_keeps_the_rewrite(caplog):
    """A rewrite that is shorter but still over is no worse than the original
    — keep it and let the parser's flagged clamp finish the job."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    long_json = '{"items": [{"item_id": "7", "blurb": "%s"}]}' % _words(300)
    shorter = '{"items": [{"item_id": "7", "blurb": "%s"}]}' % _words(200)
    prov.client.messages.create = AsyncMock(side_effect=[_msg(long_json), _msg(shorter)])
    with caplog.at_level("WARNING"):
        resp = await prov._run_tool_loop(
            model="claude-fable-5", system="s", tools=[], dispatch={},
            messages=[{"role": "user", "content": "go"}], max_turns=4,
            expect_json_object=True, length_check=_check,
        )
    assert resp.content[0].text == shorter
    assert "still over length after the tighten pass" in caplog.text


# --- wiring: each editorial call hands the loop its own specs ---------------


async def test_assemble_revise_and_checkin_wire_a_length_check(monkeypatch):
    from ai_news import config
    from ai_news.llm.provider import CheckinInput, ReviseInput, AssembleCandidate, VibesInput

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    prov = ClaudeProvider(api_key="sk-ant-test")
    seen: list = []

    async def fake_loop(**kwargs):
        seen.append(kwargs.get("length_check"))
        return _msg('{"subject": "Digest: s", "items": [{"item_id": "a", "blurb": "b"}]}')

    prov._run_tool_loop = fake_loop
    cands = [AssembleCandidate("a", "T", "https://u", "s", "S", relevance_score=90)]
    await prov.assemble(cands, recent=[], target=5)
    await prov.revise(ReviseInput(
        subject="Digest: s",
        current_items=[{"item_id": "a", "title": "t", "url": "https://u", "blurb": "b"}],
        candidates=[], recent=[], feedback="tweak"))
    await prov.write_checkin(CheckinInput(
        kind="30d", label="30 Days On", days_ago=30, target_run_date="2026-08-01",
        target_edition_block="EDITION OF 2026-08-01",
        target_items=[{"id": "id-1", "title": "t", "url": "https://u"}]))
    await prov.write_vibes(VibesInput(edition_block="EDITION OF 2026-09-27"))
    checks = seen
    assert len(checks) == 4 and all(callable(c) for c in checks)
    over = _words(300)
    assembly, revise, checkin, vibes = checks  # call order above
    # Each check measures its caller's own fields — and not the others'.
    assert assembly({"items": [{"item_id": "a", "blurb": over}]})
    column = _words(600)  # > _VIBES_MAX
    assert not assembly({"vibes": column})  # the column has its own call now
    assert revise({"checkins": [{"items": [{"url": "https://u", "update": over}]}]})
    assert revise({"vibes": {"text": column}}) and not revise({"vibes": column})
    assert checkin({"items": [{"url": "https://u", "update": over}]})
    assert not checkin({"items": [{"item_id": "a", "blurb": over}]})
    assert vibes({"vibes": column}) and not vibes({"items": [{"item_id": "a", "blurb": over}]})
