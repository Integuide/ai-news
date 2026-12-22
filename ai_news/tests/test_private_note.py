"""A tip's private note (``ai_news/private_note.py``) reaches the editor and
nobody else: each public place that shows a summary, with the note inside the
snippet's cut, across it and past it."""

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_news import config, db
from ai_news.llm import prompts
from ai_news.llm.provider import (
    AssembleCandidate,
    StubProvider,
    _deterministic_tip_extracts,
)
from ai_news.models import Item, ItemStatus
from ai_news.pipeline.assemble import _quote_text
from ai_news.pipeline.itemops import has_own_text, mark_verbatim_quote
from ai_news.private_note import (
    NOTE_MAX_CHARS,
    as_private_note,
    with_private_note,
    without_private_note,
)
from ai_news.raw_feed import render_raw_feed_html, render_raw_feed_text

NOTE = "Maintainer's note: zebra, an older paper I would like in the odd slot."
SHORT = "A lab published a study of evaluation awareness."
ACROSS = ("A lab published a study of evaluation awareness in nine models. " * 4)[:225].strip()
LONG = "A lab published a study of evaluation awareness in nine models. " * 6
SECRETS = ("zebra", "odd slot", "aintainer")

BODIES = pytest.mark.parametrize("body", [SHORT, ACROSS, LONG], ids=["short", "across", "long"])


def _tip(body: str, **kw) -> Item:
    now = datetime.now(timezone.utc)
    return Item(**{
        "url": "https://example.com/study", "title": "Nine models notice the test",
        "summary": f"{body.strip()} {NOTE}", "status": ItemStatus.SCORED,
        "relevance_score": 90, "categories": {}, "maintainer_pick": True,
        "fetched_at": now - timedelta(minutes=5), "raw_feed_sent_at": now, **kw})


def _clean(text: str) -> None:
    assert "A lab published a study" in text  # the summary itself is there
    for secret in SECRETS:
        assert secret not in text


# --- the function -------------------------------------------------------------


@pytest.mark.parametrize("label", [
    "Maintainer's note: ", "Maintainer’s note: ", "maintainer's note: ", "MAINTAINER’S NOTE: ",
    "Maintainer's Note — ", "Maintainers' note: ", "Maintainer note: ", "Maintainer`s note: ",
    "Maintainer's  note : ", "Maintainer's\nnote: ", "Maintainer's\u00a0note: ",
    "**Maintainer's note:** ", "_Maintainer's note_: ", "(Maintainer's note: ", "— Maintainer's note: ",
    "Maintainer's note - ", "Maintainer's note -", "Maintainer's note- ",
    "\n\nMaintainer's note: ", "Maintainer's note (private): ",
])
def test_the_note_goes_however_it_is_labelled(label):
    assert without_private_note(f"What the page says. {label}zebra.\nMore zebra.") \
        == "What the page says."


@pytest.mark.parametrize("text", [
    "", "What the page says.", "The maintainers note that the library is no longer safe.",
    "The project's maintainer notes: use version 3.", "A maintainer's notebook: ten lessons.",
    "Version 3 adds maintainer note-taking to pull requests.",
    'He called it "done"', "Ends in a dash —",
])
def test_a_summary_with_no_note_is_untouched(text):
    assert without_private_note(text) == text


def test_edges():
    assert without_private_note(None) == ""
    assert without_private_note(NOTE) == ""
    assert as_private_note("  \n") == ""
    assert without_private_note(as_private_note("zebra")) == ""


@pytest.mark.parametrize("note", [
    "zebra, for the odd slot", "Maintainer's note to the editor: zebra", "Note from the maintainer, zebra",
    "Maintainer's notes: zebra", "", None])
async def test_the_extractors_note_has_its_own_field_and_our_label(note):
    """However the model words the note, it is stored behind the label the
    function knows; the summary beside it stays whole."""
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import ClaudeProvider
    from tests.test_llm import _sync_msg

    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=_sync_msg(json.dumps([{
        "submission_id": "1", "url": "https://example.com/study", "title": "T", "summary": SHORT,
        "maintainer_note": note, "source_name": "Example"}])))
    [tip] = await prov.extract_tips([{"id": "1", "sender": "m@e.com", "subject": "", "body": "x"}])
    assert without_private_note(tip.summary) == SHORT
    assert tip.summary == (f"{SHORT} Maintainer's note: {note}" if note else SHORT)


def test_the_tips_prompt_keeps_the_note_out_of_the_summary():
    p = " ".join(prompts.TIPS_EXTRACT_SYSTEM_PROMPT.split())
    assert 'goes in "maintainer_note", never here' in p
    assert '"maintainer_note": "...", "source_name"' in p      # and the shape asks for it
    assert "Maintainer's note" not in p                        # the label is ours to write


# --- the public places --------------------------------------------------------


@BODIES
def test_the_raw_lists_email(body):
    items = [_tip(body)]
    _clean(render_raw_feed_text(items))
    _clean(render_raw_feed_html(items))


@BODIES
def test_the_raw_feed_on_the_web_and_as_json(client, body):
    import asyncio

    async def add():
        async with db.session_scope() as s:
            s.add(_tip(body))
    asyncio.run(add())

    page = client.get(f"/raw/{config.editorial_today():%Y-%m-%d}")
    assert page.status_code == 200
    _clean(page.text)
    feed = client.get("/api/raw?hours=24")
    assert feed.status_code == 200 and feed.json()["count"] == 1
    _clean(feed.text)


@BODIES
async def test_the_mcp_raw_feed(session, body):
    from server.mcp_tools import get_raw_feed

    session.add(_tip(body))
    await session.flush()
    result = await get_raw_feed(session, {"hours": 24})
    _clean(repr(result))


@BODIES
async def test_the_stub_edition(body):
    draft = await StubProvider().assemble(
        [AssembleCandidate(item_id="a", title="Nine models notice the test",
                           url="https://example.com/study", summary=f"{body.strip()} {NOTE}",
                           source_name="Example", relevance_score=90)], [], 1)
    _clean(repr(draft))


async def test_the_stub_edition_of_a_tip_that_is_only_a_note():
    draft = await StubProvider().assemble(
        [AssembleCandidate(item_id="a", title="Nine models notice the test",
                           url="https://example.com/study", summary=NOTE,
                           source_name="Example", relevance_score=90)], [], 1)
    assert "zebra" not in repr(draft)
    assert draft.items[0].blurb.startswith("Nine models notice the test")


@BODIES
def test_a_cards_quote(body):
    _clean(_quote_text(_tip(body)))


def test_a_note_alone_is_nothing_to_quote():
    assert has_own_text(_tip(SHORT)) and not has_own_text(_tip("", summary=NOTE))


def test_a_posts_own_words_are_quoted_whole():
    """A stamped summary was fetched from the post itself, so a post that
    says "Maintainer's note:" is quoted as its author wrote it."""
    post = _tip("", url="https://x.com/dev/status/1",
                summary="Maintainer's note: v3 drops Python 3.9.")
    mark_verbatim_quote(post)
    assert _quote_text(post) == "Maintainer's note: v3 drops Python 3.9."


@BODIES
def test_the_scorer_whose_reason_and_categories_are_published(body):
    _clean(prompts.format_scoring_user_prompt([
        {"item_id": "a", "title": "T", "url": "https://example.com/study",
         "summary": f"{body.strip()} {NOTE}", "source_name": "Example"}]))


@BODIES
async def test_the_archive_search_that_published_writers_use(session, body):
    from ai_news.archive_tools import archive_toolkit

    session.add(_tip(body))
    await session.flush()
    _clean(await archive_toolkit(session).dispatch["search_ingested"]({"query": "evaluation awareness"}))


# --- who keeps it, and what the fallback stores -------------------------------


def test_the_editor_still_reads_the_note():
    shown = prompts.format_assembly_user_prompt(
        [{"item_id": "a", "url": "https://example.com/study", "title": "T",
          "summary": f"{SHORT} {NOTE}", "relevance_score": 90}], [], 3)
    assert NOTE in shown


def test_a_note_too_long_for_the_editor_is_cut_aloud_and_not_quoted(caplog):
    with caplog.at_level(logging.WARNING, logger="ai_news.private_note"):
        assert with_private_note("A page.", "zebra " * 50).endswith("zebra")
        assert not caplog.records
        with_private_note("A page.", "zebra " * 90)
    assert f"from 539 to {NOTE_MAX_CHARS} characters" in caplog.text
    assert "zebra" not in caplog.text


def test_the_no_model_fallback_stores_the_mails_text_as_a_note():
    """It has nothing but the mail's own words, so a reader may see none of it."""
    [tip] = _deterministic_tip_extracts([{
        "id": "1", "subject": "Fwd: a study",
        "body": "zebra, for the odd slot\nhttps://example.com/nine-models-study"}])
    assert "zebra" in tip.summary
    assert without_private_note(tip.summary) == ""
    [bare] = _deterministic_tip_extracts([{
        "id": "1", "subject": "https://example.com/nine-models-study", "body": ""}])
    assert bare.summary == ""


# --- the next surface ---------------------------------------------------------


def test_no_reader_facing_module_reads_a_summary_itself():
    root = Path(__file__).resolve().parents[1]
    files = [root / "ai_news" / f for f in
             ("raw_feed.py", "digest.py", "archive_search.py", "mcp_events.py", "comment_mail.py")]
    files += (root / "ai_news" / "audio").glob("*.py")
    files += [p for p in (root / "server").glob("*.py") if p.name != "admin.py"]
    reads = [(p.name, line.strip()) for p in files
             for line in p.read_text(encoding="utf-8").splitlines()
             if re.search(r"\b\w+\.summary\b", line)]
    assert reads == [("raw_feed.py", '''s = _ARXIV_PREAMBLE_RE.sub("", " ".join(without_private_note(item.summary).split()))''')]
