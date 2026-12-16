"""The editorial tool loop's one-shot ID correction (``_IdCheck``).

2026-11-14: the revise editor swapped the Anthropic IPO story for the pool's
main-page item and gave it an id whose last four groups were another story's.
Six edits from that story's id, past the distance repair's four: the parser
dropped the story as an "unknown item id", and the editor's note (which
it writes before anything is validated) told the reviewer the story had run.
The parser cannot know which row was meant, so the loop now asks the writer.

The parser has since learned to read that id by its first group
(``_drifted_from``, check-logs 2026-11-13). That reading is a guess, so the
loop still asks first, and the repair is what places the story when the
editor cannot correct it.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from ai_news import anomalies, config
from ai_news.llm.provider import (
    _ASSEMBLY_ID_SPECS,
    AssembleCandidate,
    _REVISE_ID_SPECS,
    _REVISE_NOTE_MAX,
    ClaudeProvider,
    ReviseInput,
    _IdCheck,
    _near_ids,
    _revise_known,
    _revise_note,
)

# SPLICE and TYPO are the two ids the editor wrote that morning and DWARKESH
# the real id both borrowed from (all three from the journal). IPO stands in
# for the pool row it meant, on the reading that the first group was right:
# the journal does not show that row's id.
IPO = "9cee5f37-71a4-4e0b-9d3c-5f2a6b81c0de"
DWARKESH = "caba3f39-06d6-4cd2-b5ce-8a9d3dfd24ff"
ANVIL = "1f0e9d8c-7b6a-4f5e-8d4c-3b2a1f0e9d8c"
SPLICE = "9cee5f37-06d6-4cd2-b5ce-8a9d3dfd24ff"
TYPO = "caba3f39-06d6-4cd2-a5ce-8a9d3dfd24ff"   # one character off DWARKESH
# SPLICE with its first group mis-copied too: it opens like no listed row, so
# the parser's first-group repair cannot read it either.
STRANGER = "9cee5f73-06d6-4cd2-b5ce-8a9d3dfd24ff"


def _msg(text, stop="end_turn"):
    return NS(content=[NS(type="text", text=text)], stop_reason=stop)


def _data(**kw) -> ReviseInput:
    return ReviseInput(
        subject="Digest: s",
        current_items=[
            {"item_id": ANVIL, "title": "Anvil", "url": "https://a.example/anvil",
             "blurb": "Anvil blurb."},
            {"item_id": DWARKESH, "title": "RSI", "url": "https://d.example/rsi",
             "blurb": "Essay blurb."},
        ],
        candidates=[{"item_id": IPO, "title": "Anthropic IPO",
                     "url": "https://ipo.example/us/", "summary": "s"}],
        recent=[], feedback="run the IPO site as a story", **kw,
    )


def _answer(ipo_id=SPLICE, essay_id=TYPO, **fields) -> str:
    base = {
        "subject": "Digest: s",
        "items": [
            {"item_id": ANVIL, "blurb": "Anvil blurb."},
            {"item_id": ipo_id, "blurb": "Anthropic's IPO site lists the offer."},
            {"item_id": essay_id, "blurb": "Essay blurb."},
        ],
        "note": "IPO: swapped to the main-page item.",
    }
    base.update(fields)
    return json.dumps(base)


def _check(data=None) -> _IdCheck:
    return _IdCheck(_REVISE_ID_SPECS, *_revise_known(data or _data()))


@pytest.fixture
def _notes():
    anomalies.drain_anomalies()
    yield
    anomalies.drain_anomalies()


# --- what is asked about -------------------------------------------------------


def test_near_ids_finds_both_rows_a_spliced_id_was_copied_from():
    assert _near_ids(SPLICE, {IPO, DWARKESH, ANVIL}) == [DWARKESH, IPO]
    # An invented id resembles nothing we hold; short test ids never match.
    assert _near_ids("0" * 36, {IPO, DWARKESH, ANVIL}) == []
    assert _near_ids("a", {"a1", "b"}) == []


def test_the_spliced_id_is_asked_about_and_the_one_character_typo_is_not():
    """The typo is placed by the parser's own distance rule; asking about it
    would spend a turn on nothing."""
    (line,) = _check().complaints(json.loads(_answer()))
    assert line.startswith(f'- in "items", item_id {SPLICE}, the entry beginning '
                           '"Anthropic\'s IPO site lists the offer.')
    assert line.endswith(f"begin or end the same way: {DWARKESH}, {IPO}")


def test_an_unknown_id_the_parser_can_place_anyway_is_not_asked_about():
    check = _check()
    # Beside the row's own URL: matched by URL. Beside a real URL we don't
    # hold: kept as an addition by URL. No id at all: an ordinary addition.
    for entry in ({"item_id": SPLICE, "url": "https://ipo.example/us/"},
                  {"item_id": SPLICE, "url": "https://elsewhere.example/x"},
                  {"item_id": None, "url": "https://elsewhere.example/y"}):
        assert check.complaints({"items": [entry]}) == []
    # ...but a link that is not http(s) places nothing.
    assert len(check.complaints({"items": [{"item_id": SPLICE, "url": "see above"}]})) == 1


def test_cards_icymi_and_releases_are_checked_by_exact_id():
    """Those parsers drop any id they don't know, URL or not, with no distance
    repair: so a one-character typo is asked about there."""
    check = _check()
    patch = {"items": [{"item_id": TYPO, "blurb": "b", "url": "https://d.example/rsi"}]}
    for key in ("quick_takes", "icymi", "releases"):
        (line,) = check.complaints({key: patch})
        assert line.startswith(f'- in "{key}", item_id {TYPO}')
    # The assembly reply lists those sections bare, not as {"items": [...]}.
    assembly = _IdCheck(_ASSEMBLY_ID_SPECS, {IPO, DWARKESH}, {})
    (line,) = assembly.complaints({"quick_takes": [{"item_id": TYPO}]})
    assert '"quick_takes"' in line
    assert assembly.complaints({"quick_takes": [{"item_id": IPO}], "items": "junk"}) == []


# --- the tool loop -------------------------------------------------------------


async def _loop(prov, check):
    return await prov._run_tool_loop(
        model="claude-fable-5", system="s", tools=[], dispatch={},
        messages=[{"role": "user", "content": "go"}], max_turns=4,
        expect_json_object=True, id_check=check)


async def test_tool_loop_asks_once_and_takes_the_corrected_answer():
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _check()
    fixed = _answer(ipo_id=IPO)
    prov.client.messages.create = AsyncMock(side_effect=[_msg(_answer()), _msg(fixed)])
    resp = await _loop(prov, check)
    assert resp.content[0].text == fixed and check.corrected == 1
    calls = prov.client.messages.create.call_args_list
    assert len(calls) == 2
    second = calls[1].kwargs
    assert second["tool_choice"] == {"type": "none"}
    assert second["messages"][-2]["role"] == "assistant"   # the answer, replayed
    ask = second["messages"][-1]["content"]
    assert SPLICE in ask and IPO in ask and "COMPLETE JSON object" in ask


async def test_a_correction_that_also_tidies_the_typo_is_still_the_same_answer():
    """Asked to copy ids exactly, the editor re-copies its neighbours too. The
    typo already named that row as the parser reads it, so nothing changed."""
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _check()
    fixed = _answer(ipo_id=IPO, essay_id=DWARKESH)
    prov.client.messages.create = AsyncMock(side_effect=[_msg(_answer()), _msg(fixed)])
    resp = await _loop(prov, check)
    assert resp.content[0].text == fixed and check.corrected == 1


async def test_a_story_given_a_null_id_and_its_url_is_a_correction():
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _check()
    fixed = json.loads(_answer())
    fixed["items"][1].update(item_id=None, url="https://ipo.example/us/")
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(_answer()), _msg(json.dumps(fixed))])
    resp = await _loop(prov, check)
    assert json.loads(resp.content[0].text) == fixed and check.corrected == 1


async def test_a_card_that_comes_back_with_no_id_is_not_a_correction(caplog):
    """The card and check-in parsers skip an id-less entry without a note, so
    "the unknown id is gone" must not count as fixed: the original stands and
    the parser drops the card under its own anomaly."""
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _check()
    cards = {"items": [{"item_id": SPLICE, "blurb": "a card"}]}
    original = _answer(ipo_id=IPO, quick_takes=cards)
    nulled = _answer(ipo_id=IPO, quick_takes={"items": [
        {"item_id": None, "url": "https://x.com/a/status/1", "blurb": "a card"}]})
    prov.client.messages.create = AsyncMock(side_effect=[_msg(original), _msg(nulled)])
    with caplog.at_level("WARNING"):
        resp = await _loop(prov, check)
    assert resp.content[0].text == original and check.corrected == 0
    assert 'an entry of "quick_takes" came back with no id, and that list needs one' \
        in caplog.text


async def test_tool_loop_does_not_ask_when_every_id_can_be_placed():
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _check()
    prov.client.messages.create = AsyncMock(return_value=_msg(_answer(ipo_id=IPO)))
    await _loop(prov, check)
    assert prov.client.messages.create.await_count == 1 and check.corrected == 0


@pytest.mark.parametrize("reply, why", [
    # The entry simply left out: "no unknown ids left", and the story gone
    # with no note at all.
    (json.dumps({"subject": "Digest: s", "note": "n", "items": [
        {"item_id": ANVIL, "blurb": "b"}, {"item_id": TYPO, "blurb": "b"}]}),
     '"items" went from 3 to 2 entries'),
    # Another entry re-pointed while fixing the one asked about.
    (_answer(ipo_id=IPO, essay_id=ANVIL), "not asked about changed its id"),
    (_answer(), "no fewer unknown ids"),                      # sent again unchanged
    # "Corrected" to the id of the story it borrowed from, which is listed
    # too: two entries for one row, and the IPO story lost again.
    (_answer(ipo_id=DWARKESH), "was given the id of another entry"),
    (json.dumps({"items": [{"item_id": ANVIL}, {"item_id": IPO},
                           {"item_id": TYPO}]}), "lost ['note', 'subject']"),
    ("Sorry, I can't tell which one you mean.", "id correction was not usable"),
])
async def test_tool_loop_keeps_the_original_when_the_correction_is_not_usable(
    reply, why, caplog,
):
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _check()
    original = _answer()
    prov.client.messages.create = AsyncMock(side_effect=[_msg(original), _msg(reply)])
    with caplog.at_level("WARNING"):
        resp = await _loop(prov, check)
    assert resp.content[0].text == original and check.corrected == 0
    assert prov.client.messages.create.await_count == 2    # asked once, never twice
    assert why in caplog.text


# --- two release lines from one post (2026-12-10) ---------------------------------
#
# The assembly editor listed "Gemini Transcribe 1" and "Gemini Transcribe Live
# 1" under one id, SPLICED_RELEASE: the first group of one listed row on the
# last four of another (all three ids from the journal). Asked, it corrected
# both, and the check refused the correction ("an entry of "releases" was
# given the id of another entry"), so the parser dropped both lines and the 11
# Dec edition ran without them. The journal does not say which row the
# correction named; TRANSCRIBE_POST is the one whose first group the editor
# wrote on both mornings (it spliced the same row again on 11 Dec). Whichever
# it was, two release lines may share a row: a line is its post AND its model
# name (``assemble.release_line_keys``).
TRANSCRIBE_POST = "5534fc55-ddeb-43df-a512-fd9fce0c2d2f"
NEIGHBOUR = "7f29eb55-effe-47f8-9fd0-255df06c9c82"
SPLICED_RELEASE = "5534fc55-effe-47f8-9fd0-255df06c9c82"


def _releases_answer(first_id=SPLICED_RELEASE, second_id=SPLICED_RELEASE,
                     second_name="Gemini Transcribe Live 1") -> str:
    return json.dumps({
        "subject": "Digest: s",
        "items": [{"item_id": ANVIL, "blurb": "Anvil blurb."}],
        "releases": [
            {"item_id": NEIGHBOUR, "name": "FLUX 3.1 Video", "note": "A video model."},
            {"item_id": first_id, "name": "Gemini Transcribe 1",
             "note": "A speech-to-text model."},
            {"item_id": second_id, "name": second_name,
             "note": "Its streaming sibling."},
        ],
    })


def _release_check() -> _IdCheck:
    return _IdCheck(_ASSEMBLY_ID_SPECS, {ANVIL, TRANSCRIBE_POST, NEIGHBOUR}, {})


async def test_two_release_lines_corrected_to_their_one_post_are_a_correction():
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _release_check()
    fixed = _releases_answer(TRANSCRIBE_POST, TRANSCRIBE_POST)
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(_releases_answer()), _msg(fixed)])
    resp = await _loop(prov, check)
    assert resp.content[0].text == fixed and check.corrected == 2
    ask = prov.client.messages.create.call_args_list[1].kwargs["messages"][-1]["content"]
    assert 'the entry beginning "Gemini Transcribe 1…"' in ask
    assert 'the entry beginning "Gemini Transcribe Live 1…"' in ask


@pytest.mark.parametrize("reply", [
    # Both given the post AND one name (the parser folds case and punctuation):
    # one line twice, so one of the two releases is lost.
    _releases_answer(TRANSCRIBE_POST, TRANSCRIBE_POST, second_name="gemini-transcribe 1"),
    # One given the row and the name of a line that was never asked about.
    _releases_answer(TRANSCRIBE_POST, NEIGHBOUR, second_name="Flux 3.1 video"),
])
async def test_a_release_line_given_another_lines_post_and_name_is_not_a_correction(
    reply, caplog,
):
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _release_check()
    original = json.loads(reply)
    for entry in original["releases"][1:]:
        entry["item_id"] = SPLICED_RELEASE
    original = json.dumps(original)
    prov.client.messages.create = AsyncMock(side_effect=[_msg(original), _msg(reply)])
    with caplog.at_level("WARNING"):
        resp = await _loop(prov, check)
    assert resp.content[0].text == original and check.corrected == 0
    assert 'an entry of "releases" was given the id of another entry' in caplog.text


def test_only_the_release_register_lets_two_entries_share_a_row():
    """A story, a card or an ICYMI entry is its row, whatever "name" it
    carries: two of them under one id still collapse into one."""
    for specs in (_ASSEMBLY_ID_SPECS, _REVISE_ID_SPECS):
        shared = {name for _, name, _, _, by_name in specs if by_name}
        assert shared == {"releases"}
    check = _IdCheck(_ASSEMBLY_ID_SPECS, {ANVIL, TRANSCRIBE_POST}, {})
    for key in ("quick_takes", "icymi"):
        original = {key: [{"item_id": ANVIL, "name": "a"},
                          {"item_id": SPLICED_RELEASE, "name": "b"}]}
        again = {key: [{"item_id": ANVIL, "name": "a"},
                       {"item_id": ANVIL, "name": "b"}]}
        assert check.unrelated_change(original, again) == (
            f'an entry of "{key}" was given the id of another entry')


async def test_tool_loop_keeps_the_original_when_the_correction_is_cut_off():
    prov, check = ClaudeProvider(api_key="sk-ant-test"), _check()
    original = _answer()
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(original), _msg(_answer(ipo_id=IPO), stop="max_tokens")])
    resp = await _loop(prov, check)
    assert resp.content[0].text == original and check.corrected == 0


# --- end to end: the morning itself ----------------------------------------------


@pytest.fixture
def _editor_env(monkeypatch):
    monkeypatch.setattr(config, "ASSEMBLY_WEB_FETCH_MAX_USES", 0)


async def test_revise_places_the_story_whose_id_the_editor_mis_copied(_editor_env, _notes):
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(_answer()), _msg(_answer(ipo_id=IPO))])
    res = await prov.revise(_data())
    assert not res.failed
    assert [it.item_id for it in res.items] == [ANVIL, IPO, DWARKESH]
    notes = {(n["stage"], n["message"]) for n in anomalies.drain_anomalies()}
    assert ("revise-ids", "1 entry named an item id we never gave; the editor "
                          "corrected it when asked") in notes
    assert not any("dropped" in message for _, message in notes)


async def test_revise_places_it_by_its_first_group_when_the_editor_cannot_correct_it(
    _editor_env, _notes,
):
    """Asked and not corrected, the parser's own repair is the fallback: the
    spliced id opens with exactly one listed row's first group
    (``_drifted_from``), so the story runs and the ledger says how it was
    read. The editor is asked FIRST because that reading is a guess."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(_answer()), _msg(_answer())])
    res = await prov.revise(_data())
    assert not res.failed
    assert prov.client.messages.create.await_count == 2  # it was asked
    assert [it.item_id for it in res.items] == [ANVIL, IPO, DWARKESH]
    messages = [n["message"] for n in anomalies.drain_anomalies()]
    assert ("editor-listed story kept despite an unknown item id: "
            "read as a mis-typed copy of one story's id") in messages
    assert not any("dropped" in m or "corrected" in m for m in messages)


async def test_revise_still_drops_and_notes_an_id_nothing_can_place(_editor_env, _notes):
    """The pre-2026-11-14 outcome is the floor, never a hold: an id that
    opens like no listed row and is not corrected ships without its story,
    and the ledger says so."""
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(_answer(ipo_id=STRANGER)), _msg(_answer(ipo_id=STRANGER))])
    res = await prov.revise(_data())
    assert not res.failed
    assert [it.item_id for it in res.items] == [ANVIL, DWARKESH]
    messages = [n["message"] for n in anomalies.drain_anomalies()]
    assert "editor-listed story dropped: unknown item id" in messages
    assert not any("corrected" in m for m in messages)


async def test_assembly_places_the_story_whose_id_the_editor_mis_copied(
    monkeypatch, _editor_env, _notes,
):
    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    prov = ClaudeProvider(api_key="sk-ant-test")
    cands = [AssembleCandidate(i, "T", f"https://u.example/{i}", "s", "S",
                               relevance_score=90) for i in (ANVIL, IPO, DWARKESH)]
    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(_answer()), _msg(_answer(ipo_id=IPO))])
    res = await prov.assemble(cands, recent=[], target=5)
    assert [i.item_id for i in res.items] == [ANVIL, IPO, DWARKESH]
    assert not res.lead_dropped
    notes = {(n["stage"], n["message"]) for n in anomalies.drain_anomalies()}
    assert ("assembly", "1 entry named an item id we never gave; the editor "
                        "corrected it when asked") in notes
    assert not any("dropped" in message for _, message in notes)


async def test_assembly_lists_both_releases_of_one_post_after_the_correction(
    monkeypatch, _editor_env, _notes,
):
    """The morning itself: both lines reach the register, and nothing is
    dropped."""
    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    prov = ClaudeProvider(api_key="sk-ant-test")
    cands = [AssembleCandidate(i, "T", f"https://u.example/{i}", "s", "S",
                               relevance_score=90)
             for i in (ANVIL, TRANSCRIBE_POST, NEIGHBOUR)]
    prov.client.messages.create = AsyncMock(side_effect=[
        _msg(_releases_answer()),
        _msg(_releases_answer(TRANSCRIBE_POST, TRANSCRIBE_POST))])
    res = await prov.assemble(cands, recent=[], target=5)
    assert [(r.name, r.item_id) for r in res.releases] == [
        ("FLUX 3.1 Video", NEIGHBOUR),
        ("Gemini Transcribe 1", TRANSCRIBE_POST),
        ("Gemini Transcribe Live 1", TRANSCRIBE_POST),
    ]
    notes = {(n["stage"], n["message"]) for n in anomalies.drain_anomalies()}
    assert ("assembly", "2 entries named an item id we never gave; the editor "
                        "corrected them when asked") in notes
    assert not any("dropped" in message for _, message in notes)


async def test_checkin_writer_is_asked_about_an_update_under_an_unknown_id(_notes):
    """The check-in parser matches ids exactly and drops the update: the story
    then runs with no "what happened since"."""
    from ai_news.llm.provider import CheckinInput

    prov = ClaudeProvider(api_key="sk-ant-test")

    def reply(story_id):
        return json.dumps({"items": [
            {"item_id": story_id, "update": "Tencent confirmed it.", "significant": True}]})

    prov.client.messages.create = AsyncMock(
        side_effect=[_msg(reply(TYPO)), _msg(reply(DWARKESH))])
    data = CheckinInput(
        kind="month", label="30 days on", days_ago=30, target_run_date="2026-10-15",
        target_edition_block="e", today_edition_block="t",
        target_items=[{"id": DWARKESH, "title": "Fleet", "url": "https://s.example/fleet"}],
    )
    res = await prov.write_checkin(data)
    assert [i["update"] for i in res.items] == ["Tencent confirmed it."]
    ask = prov.client.messages.create.call_args_list[1].kwargs["messages"][-1]["content"]
    assert TYPO in ask and DWARKESH in ask
    assert [(n["stage"], n["message"]) for n in anomalies.drain_anomalies()] == [
        ("checkin", "1 entry named an item id we never gave; the editor "
                    "corrected it when asked")]


# --- the ack ---------------------------------------------------------------------


@pytest.mark.parametrize("line, warns", [
    ("revise: editor-listed story dropped: unknown item id", True),
    # Nothing was lost on these mornings, so they are filed under stages of
    # their own: the ack reads any `revise:` line as a dropped story.
    ("revise-ids: 1 entry named an item id we never gave; the editor corrected "
     "it when asked", False),
    ("revise-note: the editor's note was over its length cap and was cut", False),
])
async def test_a_corrected_id_does_not_make_the_ack_say_a_story_was_dropped(
    monkeypatch, line, warns,
):
    from ai_news.pipeline import review

    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@x.com")
    sent: list[dict] = []

    class _Mail:
        async def send(self, to, subject, text, **kw):
            sent.append({"to": to, "text": text})
            return {"id": "fake"}

    issue = NS(run_date="2026-11-14", review_token="tok", subject="Digest: s")
    await review._send_revise_note(issue, "All applied.", warnings=[line], client=_Mail())
    (ack,) = sent
    assert line in ack["text"]
    assert ("is NOT in today's edition" in ack["text"]) is warns


# --- the note ------------------------------------------------------------------


def test_a_long_note_reaches_the_reviewer_whole(_notes):
    """The morning's six-point note was cut mid-sentence at 2,000 characters."""
    note = "1. " + "A point about one request. " * 120          # ~3,200 chars
    assert 2000 < len(note.strip()) < _REVISE_NOTE_MAX
    assert _revise_note(note) == note.strip()
    assert _revise_note(None) == "" and _revise_note({"not": "text"}) == ""
    assert anomalies.drain_anomalies() == []


def test_a_runaway_note_is_cut_at_a_word_and_says_so(_notes):
    out = _revise_note("word " * (_REVISE_NOTE_MAX // 5 + 50))
    assert out.endswith("word [note cut here: over the length cap]")
    assert len(out) < _REVISE_NOTE_MAX + 50
    (entry,) = anomalies.drain_anomalies()
    assert (entry["stage"], entry["message"]) == (
        "revise-note", "the editor's note was over its length cap and was cut")
