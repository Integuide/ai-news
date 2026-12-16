"""Tests for Claude's Vibes — the closing column's own stage (2026-09-27).

Covers the column parser (paragraphs, stanzas, inline links, the column-wide
link budget and length clamp), rendering on every surface, the RECENT CLAUDE'S
VIBES block, the stage (the writer sees the whole finished edition — check-ins
included — and stores text + spans), its place in run_daily (after the
check-ins, failure-isolated), and the provider call's wiring + failure path.
"""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from ai_news import anomalies, config
from ai_news.archive_tools import render_recent_vibes_block
from ai_news.digest import (
    _vibes_paragraphs,
    vibes_html_paragraphs,
    vibes_markdown,
    vibes_text_paragraphs,
)
from ai_news.llm import prompts
from ai_news.llm.provider import (
    _VIBES_MAX,
    ClaudeProvider,
    StubProvider,
    VibesInput,
    VibesResult,
    _parse_vibes,
)
from ai_news.models import Issue, IssueStatus, Item, ItemStatus
from ai_news.pipeline.vibes import generate_vibes

TODAY = date(2026, 9, 27)


def _col(vibes, spans=None):
    return NS(vibes=vibes, vibes_spans=spans)


# --- the parser -------------------------------------------------------------------


def test_parse_vibes_keeps_paragraphs_stanzas_and_links():
    raw = (
        "In 1957 [the Comet inquiry](https://ex.example/comet) found a failure no "
        "test was built for.\n\n"
        "a short line\n  an indented line with [a link](https://ex.example/poem)\n"
        "a closing line\n\n"
        "Plain   last   paragraph."
    )
    plain, spans = _parse_vibes(raw)
    assert plain == (
        "In 1957 the Comet inquiry found a failure no test was built for.\n\n"
        "a short line\n  an indented line with a link\na closing line\n\n"
        "Plain last paragraph."
    )
    # One run list per paragraph, each reconstructing that paragraph exactly —
    # the renderer's alignment contract with _vibes_paragraphs.
    assert len(spans) == len(_vibes_paragraphs(plain)) == 3
    for runs, para in zip(spans, _vibes_paragraphs(plain)):
        assert "".join(r["t"] for r in runs) == para
    assert [r["u"] for runs in spans for r in runs if r.get("u")] == [
        "https://ex.example/comet", "https://ex.example/poem"]


def test_parse_vibes_spans_always_render_as_stored():
    """Round trip: for every paragraph the parser stores, the render path
    (_vibes_entries → _checkin_update_spans) must hand back the stored runs,
    never the plain-words fallback — sloppy anchor spacing at a line's edge
    once broke this for a whole stanza (#713 review)."""
    from ai_news.digest import _checkin_update_spans, _vibes_entries

    for raw in (
        "see [the paper ](https://x.example/p)\nnext line",
        "[ the paper](https://x.example/p) rest\n  indented [x ](https://y.example/)\nend",
        "a [one](https://a.example/1) b\n\n[two ](https://a.example/2)\n\nplain",
        "  lead [link](https://l.example/)  \n\t tabbed [t](https://t.example/) tail ",
        "[only](https://o.example/)\n[another](https://o.example/2)",
    ):
        plain, spans = _parse_vibes(raw)
        entries = _vibes_entries(_col(plain, spans))
        assert len(entries) == len(spans), raw
        for e, stored in zip(entries, spans):
            assert _checkin_update_spans(e) == stored, (raw, e["update"])


def test_parse_vibes_link_budget_is_column_wide_and_zero_sweeps():
    raw = "[one](https://a.example/1) x\n\n[two](https://a.example/2) y"
    plain, spans = _parse_vibes(raw, budget=1)
    assert plain == "one x\n\ntwo y"
    assert [r.get("u") for runs in spans for r in runs if r.get("u")] == [
        "https://a.example/1"]
    plain0, spans0 = _parse_vibes(raw, budget=0)
    assert plain0 == "one x\n\ntwo y" and spans0 is None


def test_parse_vibes_logs_the_columns_cap_not_what_was_left_of_it(caplog):
    """The column is split line by line, each line given what is LEFT of the
    column's budget. On 2026-11-17 a revised column's 7th link was logged as
    "over the 0-link cap", which reads as links being switched off."""
    raw = "\n\n".join(f"[s{i}](https://a.example/{i}) said so." for i in range(7))
    with caplog.at_level("WARNING"):
        _plain, spans = _parse_vibes(raw, budget=6)
    assert len([r for runs in spans for r in runs if r.get("u")]) == 6
    assert "over the 6-link cap" in caplog.text
    assert "0-link cap" not in caplog.text


def test_parse_vibes_sweeps_dead_markup_and_tracker_params():
    plain, spans = _parse_vibes(
        "Read [this](javascript:alert(1)) and [that](https://t.example/p?utm_source=x)."
    )
    assert "](" not in plain and "javascript" not in plain
    assert [r["u"] for runs in spans for r in runs if r.get("u")] == ["https://t.example/p"]


def test_parse_vibes_empty_or_junk_is_no_column():
    for junk in (None, "", "   ", 42, ["x"]):
        assert _parse_vibes(junk) == ("", None)


def test_vibes_measure_matches_the_parser_on_indented_stanzas():
    """The tighten request must see what the parser will keep: an indented
    poem measured with its indentation collapsed passed the length check and
    was then cut by the parser without the writer ever being asked."""
    from ai_news.llm.provider import _vibes_visible_len

    for raw in (
        "Para one [linked](https://a.example/).\n\n  stanza\n    deeper  line",
        "a  b\n\n\n c",
        "\n".join(f"{' ' * 12}line {i} of the [poem](https://p.example/{i})"
                  for i in range(40)),
    ):
        assert _vibes_visible_len(raw) == len(_parse_vibes(raw, budget=10_000)[0])
    poem = "\n".join(f"{' ' * 12}line {i} of the [poem](https://p.example/{i})"
                     for i in range(200))
    assert _vibes_visible_len(poem) > _VIBES_MAX  # sent back to the writer, not cut blind


def test_parse_vibes_clamps_once_and_keeps_surviving_links():
    anomalies.drain_anomalies()
    words = " ".join(f"word{i}" for i in range(700))  # ~5,500 chars
    plain, spans = _parse_vibes(f"Start [linked](https://c.example/1) here.\n\n{words}")
    assert len(plain) <= _VIBES_MAX and plain.endswith("…")
    assert spans[0][1] == {"t": "linked", "u": "https://c.example/1"}
    for runs, para in zip(spans, _vibes_paragraphs(plain)):
        assert "".join(r["t"] for r in runs) == para
    (note,) = anomalies.drain_anomalies()
    assert note["stage"] == "editorial" and "Vibes" in note["message"]


# --- rendering ---------------------------------------------------------------------


def test_vibes_links_render_on_every_surface():
    plain, spans = _parse_vibes(
        "See [the inquiry](https://ex.example/c).\n\nline one\nline <two>")
    col = _col(plain, spans)
    assert vibes_text_paragraphs(col) == [
        "See the inquiry (https://ex.example/c).", "line one\nline <two>"]
    html = vibes_html_paragraphs(col, link_attrs=' target="_blank"')
    assert html[0] == 'See <a href="https://ex.example/c" target="_blank">the inquiry</a>.'
    assert html[1] == "line one<br>line &lt;two&gt;"  # escaped, stanza kept
    assert vibes_markdown(col) == "See [the inquiry](https://ex.example/c).\n\nline one\nline <two>"

    from server.templates import _render_vibes
    page = _render_vibes(col)
    assert '<a href="https://ex.example/c" target="_blank" rel="noopener noreferrer">' in page


def test_vibes_render_falls_back_to_plain_words_on_bad_spans():
    # Spans that don't reconstruct the text (stale), a paragraph-count
    # mismatch, and a non-http url all render as the plain words.
    stale = _col("New text.", [[{"t": "Old text", "u": "https://o.example/"}]])
    assert vibes_html_paragraphs(stale) == ["New text."]
    mismatch = _col("A.\n\nB.", [[{"t": "A.", "u": "https://o.example/"}]])
    assert vibes_html_paragraphs(mismatch) == ["A.", "B."]
    evil = _col("Click.", [[{"t": "Click", "u": "javascript:alert(1)"}, {"t": "."}]])
    assert vibes_html_paragraphs(evil) == ["Click."]
    assert vibes_markdown(evil) == "Click."
    assert vibes_html_paragraphs(_col(None)) == []


# --- the RECENT CLAUDE'S VIBES block ------------------------------------------------


async def _issue(session, run_date, *, status=IssueStatus.SENT, vibes=None, n_items=1):
    issue = Issue(run_date=run_date, status=status, subject=f"Digest: {run_date}",
                  item_count=n_items, vibes=vibes)
    session.add(issue)
    await session.flush()
    for i in range(n_items):
        session.add(Item(url=f"http://v/{run_date}/{i}", title=f"Story {i}",
                         blurb=f"blurb {i}", status=ItemStatus.INCLUDED,
                         issue_id=issue.id, position=i, categories={}))
    await session.flush()
    return issue


async def test_recent_vibes_block_newest_first_sent_only_and_capped(session):
    for d in range(1, 5):
        await _issue(session, TODAY - timedelta(days=d), vibes=f"Column from {d} days ago.")
    await _issue(session, TODAY - timedelta(days=5), vibes=None)  # no column that day
    await _issue(session, TODAY - timedelta(days=6), status=IssueStatus.ASSEMBLED,
                 vibes="Never sent.")
    today = await _issue(session, TODAY, status=IssueStatus.SENT, vibes="Today's own.")

    block = await render_recent_vibes_block(
        session, before=TODAY + timedelta(days=1), editions=3, exclude_issue_ids={today.id})
    assert block.split("\n\n")[0] == f"--- {TODAY - timedelta(days=1)} ---\nColumn from 1 days ago."
    assert block.count("--- ") == 3
    assert "Column from 4 days ago" not in block  # past the limit
    assert "Never sent" not in block and "Today's own" not in block
    assert await render_recent_vibes_block(session, before=TODAY, editions=0) is None
    assert await render_recent_vibes_block(
        session, before=TODAY - timedelta(days=4), editions=3) is None


# --- the stage -------------------------------------------------------------------


class _Writer(StubProvider):
    def __init__(self, answer="Fresh [take](https://w.example/1).\n\nSecond."):
        super().__init__()
        self.answer = answer
        self.seen: VibesInput | None = None
        self.toolkit = None

    async def write_vibes(self, data, *, toolkit=None):
        self.seen = data
        self.toolkit = toolkit
        text, spans = _parse_vibes(self.answer)
        return VibesResult(text=text, spans=spans)


@pytest.fixture
def _vibes_on(monkeypatch):
    monkeypatch.setattr(config, "VIBES_ENABLED", True)
    monkeypatch.setattr(config, "VIBES_RECENT_EDITIONS", 7)


async def test_generate_vibes_sees_the_whole_edition_and_stores(session, _vibes_on):
    await _issue(session, TODAY - timedelta(days=1), vibes="Yesterday's column.")
    issue = await _issue(session, TODAY, status=IssueStatus.ASSEMBLED, n_items=2)
    long_quote = "q" * 900  # past the archive tools' 300-char quote cut
    issue.quick_takes = [{"quote": long_quote, "author": "A. Poster",
                          "url": "https://x.com/a/status/1"}]
    issue.icymi = [{"title": "An older paper", "url": "https://p.example/1",
                    "blurb": "why now"}]
    issue.releases = [{"name": "Model 9", "url": "https://r.example/9", "note": "frontier"}]
    issue.checkins = [{"kind": "30d", "label": "30 Days On", "target_run_date": "2026-08-28",
                       "items": [{"title": "Old story", "url": "https://o.example/",
                                  "update": "It was retracted."}]}]
    writer = _Writer()
    assert await generate_vibes(session, issue, writer) is True

    block = writer.seen.edition_block
    for piece in ("Story 0", "Story 1", "Model 9", long_quote, "An older paper",
                  "It was retracted."):
        assert piece in block, piece
    # Reader order: stories, releases, cards, ICYMI, check-ins.
    order = [block.index(p) for p in ("Story 1", "Model 9", long_quote,
                                      "An older paper", "It was retracted.")]
    assert order == sorted(order)
    assert "Yesterday's column." in writer.seen.recent_vibes_block
    assert writer.toolkit is not None  # archive tools attached
    assert issue.vibes == "Fresh take.\n\nSecond."
    assert issue.vibes_spans[0][1] == {"t": "take", "u": "https://w.example/1"}


async def test_generate_vibes_declined_or_off_or_empty(session, _vibes_on, monkeypatch):
    issue = await _issue(session, TODAY, status=IssueStatus.ASSEMBLED)
    issue.vibes, issue.vibes_spans = "stale", [[{"t": "stale", "u": "https://s.example/"}]]
    assert await generate_vibes(session, issue, _Writer(answer="")) is False
    assert issue.vibes is None and issue.vibes_spans is None  # a re-run clears it

    monkeypatch.setattr(config, "VIBES_ENABLED", False)
    writer = _Writer()
    assert await generate_vibes(session, issue, writer) is False and writer.seen is None
    monkeypatch.setattr(config, "VIBES_ENABLED", True)
    empty = await _issue(session, TODAY - timedelta(days=9), status=IssueStatus.ASSEMBLED,
                         n_items=0)
    assert await generate_vibes(session, empty, writer) is False and writer.seen is None


async def test_run_daily_writes_vibes_after_checkins_and_isolates_failure(session, monkeypatch):
    """The column is written AFTER the check-ins (so its writer can read them)
    and a crash in it never aborts the run — the digest ships without it."""
    from ai_news.models import Source
    from ai_news.pipeline.run import run_daily
    from ai_news.sources.base import RawItem, SourceAdapter, register_adapter
    from datetime import datetime, timezone

    class _FakeAdapter(SourceAdapter):
        type = "fake"

        async def fetch_new(self, source, since):
            return [RawItem(
                url="http://x/vibes-1", title="Frontier model safety evaluation results",
                summary="a dangerous-capability benchmark", source_key=source.key,
                published_at=datetime.now(timezone.utc),
            )]

    register_adapter(_FakeAdapter())

    async def _seed(s):
        session.add(Source(key="fake", name="Fake", type="fake", enabled=True))
        await s.flush()

    order: list[str] = []

    async def _checkins(s, issue, provider):
        order.append("checkins")
        issue.checkins = [{"kind": "30d", "label": "30 Days On", "items": []}]
        return 1

    async def _boom(s, issue, provider):
        order.append("vibes" if issue.checkins else "vibes-before-checkins")
        raise RuntimeError("vibes exploded")

    monkeypatch.setattr(config, "CHECKIN_ENABLED", True)
    monkeypatch.setattr(config, "VIBES_ENABLED", True)
    monkeypatch.setattr("ai_news.pipeline.run.ensure_sources_seeded", _seed)
    monkeypatch.setattr("ai_news.pipeline.checkin.generate_checkins", _checkins)
    monkeypatch.setattr("ai_news.pipeline.vibes.generate_vibes", _boom)
    summary = await run_daily(session)
    assert summary.issue_item_count >= 1
    assert order == ["checkins", "vibes"]
    issue = await session.get(Issue, __import__("uuid").UUID(summary.issue_id))
    assert issue.vibes is None
    assert any("Claude's Vibes step failed" in n["message"] for n in issue.ops_notes or [])


# --- the provider call ------------------------------------------------------------


def _end_msg(text):
    return NS(content=[NS(type="text", text=text)], stop_reason="end_turn")


async def test_write_vibes_wires_prompt_tools_and_parses(monkeypatch):
    monkeypatch.setattr(config, "VIBES_MAX_INLINE_LINKS", 6)
    monkeypatch.setattr(config, "EDITOR_RESEARCH_MAX_USES", 3)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.vibes_model = "claude-opus-5-5"
    prov._run_tool_loop = AsyncMock(return_value=_end_msg(
        '{"vibes": "Who saw it: [a 2019 forecast](https://f.example/q).\\n\\nNext."}'))
    toolkit = NS(tools=[{"name": "search_archive"}], dispatch={"search_archive": object()})
    res = await prov.write_vibes(
        VibesInput(edition_block="EDITION OF 2026-09-27", recent_vibes_block="--- d ---\nold"),
        toolkit=toolkit,
    )
    assert res.text == "Who saw it: a 2019 forecast.\n\nNext."
    assert res.spans[0][1] == {"t": "a 2019 forecast", "u": "https://f.example/q"}

    kw = prov._run_tool_loop.call_args.kwargs
    assert kw["model"] == "claude-opus-5-5"
    names = {t.get("name") or t.get("type") for t in kw["tools"]}
    assert {"search_archive", "delegate_research"} <= names
    assert any("web_search" in str(t) for t in kw["tools"])
    assert any("web_fetch" in str(t) for t in kw["tools"])
    system = kw["system"][0]["text"]
    assert "Who saw this coming" in system and "Up to 6 links" in system
    assert "delegate_research" in system  # the tools addendum rides along
    # ...in the column's own terms, not the assembly editor's (#717 review):
    # no candidates, pools or reviewer exist in this call.
    assert prompts.VIBES_TOOLS_PREAMBLE in system
    assert prompts.EDITOR_TOOLS_PREAMBLE not in system
    for editor_only in ("candidate", "reviewer", "before adding"):
        assert editor_only not in system.split("# Your archive + research tools")[1]
    user = kw["messages"][0]["content"]
    assert "TODAY'S EDITION" in user and "RECENT CLAUDE'S VIBES" in user
    assert kw["expect_json_object"] is True and callable(kw["length_check"])


async def test_write_vibes_failure_is_empty_with_an_anomaly():
    anomalies.drain_anomalies()
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov._run_tool_loop = AsyncMock(return_value=_end_msg("not json at all"))
    res = await prov.write_vibes(VibesInput(edition_block="E"))
    assert res.text == "" and res.spans is None
    (note,) = anomalies.drain_anomalies()
    assert note["stage"] == "vibes" and "ValueError" in note["message"]

    # A deliberate empty column is a valid answer — no anomaly.
    prov._run_tool_loop = AsyncMock(return_value=_end_msg('{"vibes": ""}'))
    res = await prov.write_vibes(VibesInput(edition_block="E"))
    assert res.text == "" and anomalies.drain_anomalies() == []


# --- the prompt -------------------------------------------------------------------


def test_vibes_prompt_names_its_blocks_and_gates_links_on_the_cap():
    user = prompts.format_vibes_user_prompt(
        edition_block="EDITION OF 2026-09-27", recent_vibes_block="--- d ---\nold")
    intro = prompts.VIBES_SYSTEM_PROMPT.split("Hey Claude")[0]
    positions = []
    for header in ("TODAY'S EDITION", "RECENT CLAUDE'S VIBES"):
        assert header in user, header
        assert header in intro, f"system intro does not announce {header}"
        positions.append(intro.index(header))
    assert positions == sorted(positions)
    assert "RECENT CLAUDE'S VIBES" not in prompts.format_vibes_user_prompt(
        edition_block="E", recent_vibes_block=None)
    # The carve-out from the neutral reporting voice stays explicit.
    assert "you don't need to\nstick to the neutral reporting voice" in prompts.VIBES_SYSTEM_PROMPT
    assert prompts.READER_VOICE_GUARD in prompts.VIBES_SYSTEM_PROMPT
    linked = prompts.vibes_system_prompt(4)
    assert "Up to 4 links" in linked and "{" + "links_rule}" not in linked
    off = prompts.vibes_system_prompt(0)
    assert "no links" in off and "Up to" not in off
