"""Blurb inline links — the 2026-08-12 raw-markdown incident.

The revise editor wove reviewer-supplied X links into two item blurbs as
``[words](url)`` markdown, and every surface shipped it verbatim: blurbs had
no link machinery at all. They now ride the check-in note contract —
``provider._parse_blurb`` splits the markup once at parse (``Item.blurb``
canonical plain text, ``Item.blurb_spans`` the renderable runs), and the
renderers reuse the check-in span machinery. A reader must never see raw
``[…](…)`` again, whichever way the model formats.
"""

from datetime import date

import logging
import pytest

from ai_news import config, digest
from ai_news.llm.provider import (
    ReviseInput,
    ReviseResult,
    RevisedItem,
    StubProvider,
    _echo_revised_item,
    _parse_blurb,
    _parse_revise_result,
    _revise_blurb_budget,
)
from ai_news.models import Issue, IssueStatus, Item, ItemStatus, ReviewComment
from ai_news.pipeline import review
from server import templates

X_URL = "https://x.com/RyanGreenblatt/status/2087287398027968598"
MD_BLURB = (
    "Greenblatt has since posted a [year-by-year breakdown of his "
    f"timelines]({X_URL}) — median around late 2030."
)
PLAIN_BLURB = (
    "Greenblatt has since posted a year-by-year breakdown of his "
    "timelines — median around late 2030."
)


# --- Parse -------------------------------------------------------------------


def test_parse_blurb_splits_markdown_into_plain_and_spans():
    plain, spans = _parse_blurb(MD_BLURB)
    assert plain == PLAIN_BLURB
    assert "[" not in plain and "](" not in plain
    linked = [sp for sp in spans if sp.get("u")]
    assert len(linked) == 1
    assert linked[0]["u"] == X_URL
    assert linked[0]["t"] == "year-by-year breakdown of his timelines"
    # Spans reconstruct the canonical text exactly (the render-time check).
    assert "".join(sp["t"] for sp in spans) == plain


def test_parse_blurb_plain_prose_untouched():
    plain, spans = _parse_blurb("No links here, just prose (2024) [sic].")
    assert plain == "No links here, just prose (2024) [sic]."
    assert spans == []


def test_parse_blurb_sweeps_dead_markup():
    """A dead scheme can't become a link — but the reader keeps the words,
    never the raw markup."""
    plain, spans = _parse_blurb("see [the doc](javascript:alert(1)) today")
    assert plain == "see the doc today"
    assert not any(sp.get("u") for sp in spans)


def test_parse_blurb_enforces_link_budget(monkeypatch):
    monkeypatch.setattr(config, "BLURB_MAX_INLINE_LINKS", 1)
    plain, spans = _parse_blurb(
        "first [a](https://a.example/1) then [b](https://b.example/2) done"
    )
    assert plain == "first a then b done"
    assert [sp["t"] for sp in spans if sp.get("u")] == ["a"]


def test_parse_blurb_revise_budget_is_roomier():
    """The revise paths parse with BLURB_REVISE_MAX_INLINE_LINKS (default 4 >=
    the assembly cap of 2) — the 2026-08-27 merge request asked for four
    sources woven into one blurb and the old shared cap silently unlinked two
    of them while the revise note reported all four applied."""
    md = ("saw [a](https://a.example/1) [b](https://b.example/2) "
          "[c](https://c.example/3) [d](https://d.example/4) end")
    # Assembly-side default still sweeps links 3-4 to plain words…
    plain, spans = _parse_blurb(md)
    assert [sp["t"] for sp in spans if sp.get("u")] == ["a", "b"]
    # …the revise budget keeps all four.
    plain, spans = _parse_blurb(md, budget=_revise_blurb_budget())
    assert plain == "saw a b c d end"
    assert [sp["t"] for sp in spans if sp.get("u")] == ["a", "b", "c", "d"]


def test_revise_blurb_budget_respects_the_kill_switch(monkeypatch):
    """BLURB_MAX_INLINE_LINKS=0 is the documented plain-prose-only operator
    switch — the roomier revise headroom must not resurrect blurb links the
    moment a reviewer replies (the quick-takes revise cap's rule)."""
    monkeypatch.setattr(config, "BLURB_MAX_INLINE_LINKS", 0)
    assert _revise_blurb_budget() == 0
    md = "saw [a](https://a.example/1) [b](https://b.example/2) end"
    data = ReviseInput(subject="S", current_items=[{"item_id": "1"}],
                       candidates=[], recent=[], feedback="f")
    result = _parse_revise_result(
        {"subject": "S", "note": "", "items": [{"item_id": "1", "blurb": md}]},
        data)
    assert result.items[0].blurb == "saw a b end"
    assert not any(sp.get("u") for sp in (result.items[0].blurb_spans or []))
    echoed = _echo_revised_item({"item_id": "1", "blurb": md})
    assert echoed.blurb == "saw a b end"
    assert not any(sp.get("u") for sp in (echoed.blurb_spans or []))


def test_revise_result_keeps_four_reviewer_requested_links():
    """End to end through _parse_revise_result: a four-link revise blurb
    survives intact — and the echo path (base Provider.revise, the offline
    stub, the keep-issue-intact guard on a failed live revise) keeps a kept
    blurb's links too, since that's where a narrowing is least visible."""
    md = ("merged: [METR](https://m.example/1) [Ajeya](https://a.example/2) "
          "[Ryan](https://r.example/3) [LW](https://l.example/4)")
    data = ReviseInput(subject="S", current_items=[{"item_id": "1"}],
                       candidates=[], recent=[], feedback="combine them")
    parsed = {"subject": "S", "note": "",
              "items": [{"item_id": "1", "blurb": md}]}
    result = _parse_revise_result(parsed, data)
    assert len([sp for sp in result.items[0].blurb_spans if sp.get("u")]) == 4
    echoed = _echo_revised_item({"item_id": "1", "blurb": md})
    assert echoed.blurb == "merged: METR Ajeya Ryan LW"
    assert len([sp for sp in echoed.blurb_spans if sp.get("u")]) == 4


async def test_claude_revise_prompt_advertises_the_daily_cap(monkeypatch):
    """The revise prompt's {blurb_links} fill is the DAILY cap, never the
    parse-side revise headroom (the QUICK_TAKES_REVISE_MAX precedent: the
    model is held to the assembly-day link density — plus the prompt's
    explicit-reviewer-list exception — while the parser declines to truncate
    an explicit reviewer list)."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from ai_news.llm.provider import ClaudeProvider

    monkeypatch.setattr(config, "BLURB_MAX_INLINE_LINKS", 3)
    monkeypatch.setattr(config, "BLURB_REVISE_MAX_INLINE_LINKS", 9)
    prov = ClaudeProvider(api_key="sk-ant-test")
    prov.client.messages.create = AsyncMock(return_value=NS(content=[NS(
        type="text",
        text='{"subject": "R", "items": [{"item_id": "a", "blurb": "k"}],'
             ' "note": ""}')]))
    await prov.revise(ReviseInput(
        subject="Old",
        current_items=[{"item_id": "a", "title": "T", "url": "u", "blurb": "b",
                        "source_name": "S", "score": 90}],
        candidates=[], recent=[], feedback="tighten it",
    ))
    raw = prov.client.messages.create.call_args.kwargs["system"]
    system = raw if isinstance(raw, str) else "".join(b["text"] for b in raw)
    assert "up to 3" in system
    assert "{blurb_links}" not in system
    assert "up to 9" not in system


def test_parse_revise_result_carries_blurb_spans():
    data = ReviseInput(subject="S", current_items=[{"item_id": "1"}],
                       candidates=[], recent=[], feedback="f")
    parsed = {"subject": "S", "note": "",
              "items": [{"item_id": "1", "blurb": MD_BLURB}]}
    result = _parse_revise_result(parsed, data)
    assert result.items[0].blurb == PLAIN_BLURB
    assert any(sp.get("u") == X_URL for sp in result.items[0].blurb_spans)


async def test_stub_revise_reparses_markdown_blurbs():
    """The keep-everything paths see blurbs in markdown form (the revise
    prompt's display shape) and must split them back out, not echo them."""
    p = StubProvider()
    data = ReviseInput(subject="S",
                       current_items=[{"item_id": "a", "blurb": MD_BLURB}],
                       candidates=[], recent=[], feedback="fine as is")
    result = await p.revise(data)
    assert result.items[0].blurb == PLAIN_BLURB
    assert any(sp.get("u") == X_URL for sp in result.items[0].blurb_spans)


# --- Render ------------------------------------------------------------------


def _linked_item(**kw):
    plain, spans = _parse_blurb(MD_BLURB)
    return Item(url="https://e.com/1", title="Greenblatt on RSI", blurb=plain,
                blurb_spans=spans, relevance_score=92, categories={}, **kw)


def test_text_email_keeps_url_local_in_parens():
    issue = Issue(run_date=date(2026, 8, 12), status=IssueStatus.ASSEMBLED,
                  subject="Digest: test")
    text = digest.render_issue_text(issue, [_linked_item()], "https://u/unsub")
    assert f"year-by-year breakdown of his timelines ({X_URL})" in text
    assert "[year-by-year" not in text


def test_html_email_hyperlinks_blurb_spans():
    issue = Issue(run_date=date(2026, 8, 12), status=IssueStatus.ASSEMBLED,
                  subject="Digest: test")
    html = digest.render_issue_html(issue, [_linked_item()], "https://u/unsub")
    assert f'<a href="{X_URL}"' in html
    assert ">year-by-year breakdown of his timelines</a>" in html
    assert "[year-by-year" not in html


def test_archive_hyperlinks_blurb_spans_new_tab():
    issue = Issue(run_date=date(2026, 8, 12), status=IssueStatus.SENT,
                  subject="Digest: test")
    body = templates.render_issue_body(issue, [_linked_item()])
    assert f'<a href="{X_URL}" target="_blank" rel="noopener noreferrer">' in body
    assert "[year-by-year" not in body


def test_render_ignores_stale_spans():
    """Spans that no longer reconstruct the stored blurb are discarded in
    favour of the plain text (the check-in staleness rule)."""
    it = _linked_item()
    it.blurb = "A completely different blurb."
    issue = Issue(run_date=date(2026, 8, 12), status=IssueStatus.ASSEMBLED,
                  subject="Digest: test")
    html = digest.render_issue_html(issue, [it], "https://u/unsub")
    assert f'<a href="{X_URL}"' not in html
    assert "A completely different blurb." in html


def test_blurb_markdown_round_trip():
    it = _linked_item()
    assert digest.blurb_markdown(it) == MD_BLURB
    # And the round trip is lossless: parsing the markdown form back yields
    # the same plain text + spans (what the stub echo relies on).
    plain, spans = _parse_blurb(digest.blurb_markdown(it))
    assert plain == it.blurb
    assert spans == it.blurb_spans


# --- The revise loop end-to-end ------------------------------------------------


async def test_apply_feedback_round_trips_blurb_links(session):
    """A revise that keeps an item verbatim keeps its inline links: the prompt
    shows the markdown form, the echo re-parses it, apply stores both halves."""
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.IN_REVIEW,
                  subject="Digest: test", item_count=1)
    session.add(issue)
    await session.flush()
    it = _linked_item(status=ItemStatus.INCLUDED, issue_id=issue.id, position=0)
    session.add(it)
    c = ReviewComment(issue_id=issue.id, body="Looks good.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])
    assert it.blurb == PLAIN_BLURB
    assert any(sp.get("u") == X_URL for sp in it.blurb_spans)


async def test_apply_feedback_rewrite_drops_stale_spans(session):
    """Spans travel with the text: a replacement blurb without markup clears
    the stored links (rendering old links over new words would misattribute)."""
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.IN_REVIEW,
                  subject="Digest: test", item_count=1)
    session.add(issue)
    await session.flush()
    it = _linked_item(status=ItemStatus.INCLUDED, issue_id=issue.id, position=0)
    session.add(it)
    await session.flush()

    class _Rewrite(StubProvider):
        async def revise(self, data, *, toolkit=None):
            return ReviseResult(subject=data.subject, items=[
                RevisedItem(item_id=str(it.id), blurb="A fresh take entirely.")
            ])

    c = ReviewComment(issue_id=issue.id, body="Rewrite the blurb.")
    session.add(c)
    await session.flush()
    await review.apply_feedback(session, issue, _Rewrite(), [c])
    assert it.blurb == "A fresh take entirely."
    assert it.blurb_spans is None


def test_prompts_carry_and_substitute_blurb_links_token():
    """Both editorial prompts hold the {blurb_links} token, and the provider's
    .replace() fill leaves no bare token behind (the {min}/{target}/{max}
    guard's sibling — a call site that forgets the fill would otherwise send
    the model a literal '{blurb_links}')."""
    from ai_news.llm import prompts

    for raw in (prompts.ASSEMBLY_SYSTEM_PROMPT, prompts.REVISE_SYSTEM_PROMPT):
        assert "{blurb_links}" in raw
        filled = raw.replace("{blurb_links}", "2")
        assert "{blurb_links}" not in filled
        assert "up to 2" in filled


def test_parse_assembled_items_carries_blurb_spans():
    from ai_news.llm.provider import AssembleCandidate, ClaudeProvider

    p = ClaudeProvider.__new__(ClaudeProvider)  # parse helper needs no client
    cands = [AssembleCandidate(item_id="c1", title="T", url="https://e.com/1")]
    parsed = {"items": [{"item_id": "c1", "blurb": MD_BLURB}]}
    items = p._parse_assembled_items(parsed, cands)
    assert items[0].blurb == PLAIN_BLURB
    assert any(sp.get("u") == X_URL for sp in items[0].blurb_spans)


async def test_assemble_persists_spans_and_fallback_stores_none(session):
    """assemble_issue stores the editor's spans with its blurb; an item that
    falls back to relevance_reason (empty editor blurb) stores no spans —
    they'd be meaningless against a different text."""
    from ai_news.llm.provider import AssembledItem, AssembleResult, StubProvider
    from ai_news.pipeline.assemble import assemble_issue

    linked = Item(url="https://e.com/linked", title="Linked story",
                  status=ItemStatus.SCORED, relevance_score=90,
                  relevance_reason="reason A", categories={})
    plain = Item(url="https://e.com/plain", title="Plain story",
                 status=ItemStatus.SCORED, relevance_score=85,
                 relevance_reason="reason B", categories={})
    session.add_all([linked, plain])
    await session.flush()
    blurb, spans = _parse_blurb(MD_BLURB)

    class _Provider(StubProvider):
        async def assemble(self, candidates, recent, target, *a, **kw):
            by_url = {c.url: c.item_id for c in candidates}
            return AssembleResult(subject="Digest: test", items=[
                AssembledItem(item_id=by_url["https://e.com/linked"],
                              blurb=blurb, blurb_spans=spans),
                AssembledItem(item_id=by_url["https://e.com/plain"], blurb=""),
            ])

    await assemble_issue(session, provider=_Provider())
    assert linked.blurb == PLAIN_BLURB and linked.blurb_spans == spans
    assert plain.blurb == "reason B" and plain.blurb_spans is None


def test_quick_take_framing_notes_swept_to_plain():
    """Quote cards stay plain prose: a markdown link in the editor's framing
    note is swept to bare words, never rendered raw on the card."""
    from ai_news.llm.provider import AssembleCandidate, _parse_quick_takes

    cands = [AssembleCandidate(item_id="q1", title="T", url="https://e.com/q")]
    out = _parse_quick_takes(
        [{"item_id": "q1", "blurb": "context in [this thread](https://a.example/t)"}],
        cands,
    )
    assert out[0].blurb == "context in this thread"
    assert "](" not in out[0].blurb


def test_render_backstop_links_legacy_markdown_blurb():
    """A pre-0025 row (the 2026-08-12 incident edition: markdown in blurb,
    no spans) renders real links on every surface via the _blurb_entry
    backstop — while ordinary bracketed prose stays byte-identical."""
    legacy = Item(url="https://e.com/1", title="Greenblatt on RSI",
                  blurb=MD_BLURB, blurb_spans=None,
                  relevance_score=92, categories={})
    issue = Issue(run_date=date(2026, 8, 12), status=IssueStatus.SENT,
                  subject="Digest: test")
    body = templates.render_issue_body(issue, [legacy])
    assert f'<a href="{X_URL}"' in body
    assert "[year-by-year" not in body
    text = digest.render_issue_text(issue, [legacy], "https://u/unsub")
    assert "[year-by-year" not in text

    prose = Item(url="https://e.com/2", title="Plain",
                 blurb="the finding [sic] (2024) stands", blurb_spans=None,
                 relevance_score=50, categories={})
    assert digest._blurb_text(prose) == "the finding [sic] (2024) stands"


async def test_detach_clears_blurb_spans(session):
    """A dropped item goes back to the pool with no stale spans riding along."""
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.IN_REVIEW,
                  subject="Digest: test", item_count=2)
    session.add(issue)
    await session.flush()
    keep = Item(url="https://e.com/keep", title="Keeper", blurb="Stays.",
                relevance_score=95, categories={}, status=ItemStatus.INCLUDED,
                issue_id=issue.id, position=0)
    drop = _linked_item(status=ItemStatus.INCLUDED, issue_id=issue.id, position=1)
    session.add_all([keep, drop])
    c = ReviewComment(issue_id=issue.id, body="Please remove item 2.")
    session.add(c)
    await session.flush()

    await review.apply_feedback(session, issue, StubProvider(), [c])
    assert drop.issue_id is None
    assert drop.blurb is None and drop.blurb_spans is None


# --- 2026-08-28: the subject led with a story the parser had silently dropped

def _parser():
    from ai_news.llm.provider import ClaudeProvider
    return ClaudeProvider.__new__(ClaudeProvider)


def test_parse_assembled_items_resolves_idless_pool_url_to_candidate(monkeypatch):
    """An editor-found (item_id: null) entry whose URL is already a candidate's
    is the same story — keep it under that id instead of discarding it."""
    from ai_news.llm.provider import AssembleCandidate
    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    cands = [AssembleCandidate(item_id="c1", title="Double-blind evals",
                               url="https://deepmind.google/blog/x")]
    stats: dict = {}
    items = _parser()._parse_assembled_items(
        {"items": [{"item_id": None, "url": "https://deepmind.google/blog/x",
                    "title": "found", "blurb": "b"}]}, cands, stats=stats)
    assert [i.item_id for i in items] == ["c1"]
    assert stats["dropped"] == 0


def test_parse_assembled_items_counts_and_notes_every_drop(monkeypatch, caplog):
    """Nothing is discarded silently: an unknown id and an unsourced addition
    each log a WARNING, land an 'assembly' anomaly note, and count in stats."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.llm.provider import AssembleCandidate
    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    drain_anomalies()
    cands = [AssembleCandidate(item_id="c1", title="T", url="https://e.com/1")]
    stats: dict = {}
    with caplog.at_level(logging.WARNING, logger="ai_news.llm.provider"):
        items = _parser()._parse_assembled_items(
            {"items": [{"item_id": "c1", "blurb": "ok"},
                       {"item_id": "ghost", "blurb": "gone"},
                       {"item_id": None, "url": "not a url", "blurb": "gone"}]},
            cands, stats=stats)
    assert [i.item_id for i in items] == ["c1"]
    assert stats["dropped"] == 2
    assert stats["lead_dropped"] is True   # 'ghost' sat in slot 2
    assert sum("dropping an editor-listed story" in r.message for r in caplog.records) == 2
    notes = drain_anomalies()
    assert {n["stage"] for n in notes} == {"assembly"}
    assert sum(n.get("count", 1) for n in notes) == 2
    # The model-supplied id reaches the log only, never the unfenced ledger.
    assert any("'ghost'" in r.message for r in caplog.records)
    assert not any("ghost" in n["message"] for n in notes)


def test_parse_assembled_items_tail_drop_is_not_a_lead_drop(monkeypatch):
    from ai_news.llm.provider import AssembleCandidate
    from ai_news import config

    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", True)
    cands = [AssembleCandidate(item_id=f"c{i}", title="T", url=f"https://e.com/{i}")
             for i in range(2)]
    stats: dict = {}
    _parser()._parse_assembled_items(
        {"items": [{"item_id": "c0"}, {"item_id": "c1"}, {"item_id": "ghost"}]},
        cands, stats=stats)
    assert stats == {"dropped": 1, "lead_dropped": False}


def test_grounded_subject_is_built_from_placed_titles():
    from ai_news.llm.provider import grounded_subject

    assert grounded_subject(["Nvidia has reportedly agreed to acquire Hugging Face",
                             "Previewing the Model Hardware Standard", "third"]) == \
        "Digest: Nvidia has reportedly agreed to acquire Hugging Face, " \
        "Previewing the Model Hardware Standard"
    assert grounded_subject([]) == "Digest: today's AI developments"
    # An empty title is skipped BEFORE the top-two slice, not promoted into it.
    assert grounded_subject(["", "Lead", "Second", "Third"]) == "Digest: Lead, Second"


def test_revise_parser_carries_a_title_for_an_existing_id():
    """2026-09-06: an editor-supplied headline for a URL-titled reply link was
    dropped here; the apply step decides whether to honour it."""
    data = ReviseInput(subject="S", current_items=[{"item_id": "1"}],
                       candidates=[{"item_id": "2"}], recent=[], feedback="f")
    result = _parse_revise_result(
        {"subject": "S", "note": "", "items": [
            {"item_id": "1", "blurb": "b"},
            {"item_id": "2", "blurb": "b", "title": "  Real headline  "}]},
        data)
    assert result.items[0].title is None
    assert result.items[1].title == "Real headline"


def test_inline_and_checkin_links_shed_trackers():
    """A model-cited source link carries the click id it was found with;
    the digest links the page, not the click."""
    from ai_news.llm.provider import _parse_checkin_links, _split_inline_links

    _text, spans, links = _split_inline_links(
        "see [the FT](https://ft.example/a?utm_source=x&id=2) and "
        "[Reuters](https://r.example/b?fbclid=1)", budget=4, limit=2000)
    assert [lk["url"] for lk in links] == ["https://ft.example/a?id=2", "https://r.example/b"]
    assert [sp.get("u") for sp in spans if sp.get("u")] == \
        ["https://ft.example/a?id=2", "https://r.example/b"]
    out = _parse_checkin_links([{"title": "t", "url": "https://l.example/p?gclid=9&utm_medium=m"}])
    assert [lk["url"] for lk in out] == ["https://l.example/p"]
