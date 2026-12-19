"""Tests for digest rendering + sending."""

from datetime import date

import re

import pytest

from ai_news import config, digest
from ai_news.models import (
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    Source,
    SourceType,
    Subscriber,
    SubscriberEvent,
    SubscriberStatus,
)


def _issue_with_items():
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.ASSEMBLED,
                  subject="AI News — test", intro="The intro.")
    items = [
        Item(url="https://e.com/1", title="Scheming evals", blurb="Why it matters.", relevance_score=92, categories={}),
        Item(url="https://e.com/2", title="Control monitoring", blurb=None, relevance_score=80, categories={}),
    ]
    return issue, items


def _src(name="Alignment Forum"):
    return Source(key=name.lower().replace(" ", "-"), name=name,
                  type=SourceType.RSS, url="https://example.com/feed")


def test_unsubscribe_url(monkeypatch):
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example.com")
    assert digest.unsubscribe_url("tok123") == "https://news.example.com/unsubscribe?token=tok123"


def test_render_text():
    issue, items = _issue_with_items()
    subject, text, _ = digest.render_issue(issue, items, "https://u/unsub?token=t")
    assert subject == "AI News — test"
    assert "Scheming evals" in text
    assert "https://e.com/1" in text
    assert "Why it matters." in text
    assert "Unsubscribe: https://u/unsub?token=t" in text
    # The disclaimer in the maintainer's words (2026-11-24), without the old
    # "please verify" clause.
    assert "Integuide AI News is assembled and edited by AI." in text
    assert "Summaries are AI-generated" not in text and "please verify" not in text
    assert "Need to reach the editor? Just reply to this email — we read every reply." in text


def test_render_text_links_the_archive(monkeypatch):
    """The email mustn't be a dead end — past editions live at /archive. The
    label promises only what that page shows (no trends cards for now)."""
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example.com")
    issue, items = _issue_with_items()
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Past editions: https://news.example.com/archive" in text
    assert "trends" not in text


def test_render_text_top_story_then_other_news():
    """The lead item is set apart under TOP STORY; the rest are a numbered list."""
    issue, items = _issue_with_items()
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "TOP STORY" in text
    assert "OTHER NEWS" in text
    # The first item is the headline (above OTHER NEWS); the second is below it.
    assert text.index("Scheming evals") < text.index("OTHER NEWS") < text.index("Control monitoring")
    # Other News is numbered; the headline itself is not.
    assert "1. Control monitoring" in text
    assert "1. Scheming evals" not in text


def test_render_text_single_item_has_no_other_news():
    issue, items = _issue_with_items()
    _, text, _ = digest.render_issue(issue, items[:1], "https://u/unsub")
    assert "TOP STORY" in text
    assert "OTHER NEWS" not in text  # nothing left to list


def test_render_text_no_items():
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.ASSEMBLED, subject="empty")
    _, text, _ = digest.render_issue(issue, [], "https://u/unsub")
    assert "No sufficiently relevant items" in text
    assert "TOP STORY" not in text


def test_render_text_headline_carries_source_no_relevance():
    """'Headline — Source' on one line; the relevance score (internal scoring
    machinery) never reaches the reader."""
    issue, items = _issue_with_items()
    items[0].url = "https://www.alignmentforum.org/posts/abc"
    items[0].source = _src("Alignment Forum")
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — Alignment Forum" in text
    # A sourceless item is credited to the site its link actually goes to.
    assert "Control monitoring — e.com" in text
    assert "relevance" not in text.lower()
    assert "[" not in text  # the old bottom "[source · relevance N]" tag is gone


def test_render_text_source_suffix_skipped_when_title_names_it():
    """A Manifold swing title already ends '... on Manifold Markets' — a
    '— Manifold Markets' suffix would be redundant noise."""
    issue, items = _issue_with_items()
    items[0].title = "“AGI by 2030?” reaches 35% on Manifold Markets"
    items[0].source = _src("Manifold Markets")
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert text.count("Manifold Markets") == 1


def test_render_text_source_suffix_match_is_word_bounded():
    """'Sequent' inside 'subsequent' is NOT the source being named — the
    suffix must stay."""
    issue, items = _issue_with_items()
    items[0].title = "The subsequent release of GPT-6 surprised evaluators"
    items[0].url = "https://sequent.ai/gpt6"
    items[0].source = _src("Sequent")
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "surprised evaluators — Sequent" in text


def test_source_label_overrides_grouped_source_name():
    """An item's source_label (the individual lab a grouped web-search scout
    found) is credited as the affiliation, never the scout's umbrella name —
    over the site the link actually goes to."""
    issue, items = _issue_with_items()
    items[0].url = "https://qwenlm.github.io/blog/qwen-next"
    items[0].source = _src("Chinese AI labs (Qwen · Kimi · Z.ai · Seed)")
    items[0].source_label = "Alibaba Qwen"
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — Alibaba Qwen via qwenlm.github.io" in text
    assert "Alibaba Qwen" in html
    assert "Chinese AI labs" not in text  # the grouped name is gone


def test_source_label_credits_model_added_item_publisher():
    """A model-added item has no Source row but carries the publisher the model
    named in source_label — shown instead of the 'web' fallback."""
    issue, items = _issue_with_items()
    items[0].source = None
    items[0].source_label = "TechCrunch"
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — TechCrunch" in text
    assert "— web" not in text.split("OTHER NEWS")[0]


def test_forum_byline_credits_the_poster():
    """A LessWrong/Alignment Forum post is credited 'Poster via Feed' — the
    platform isn't the author."""
    issue, items = _issue_with_items()
    items[0].url = "https://www.lesswrong.com/posts/abc"
    items[0].source = Source(key="lesswrong", name="LessWrong",
                             type=SourceType.RSS, url="https://lw/feed")
    items[0].author = "Eliezer Yudkowsky"
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — Eliezer Yudkowsky via LessWrong" in text
    assert "Eliezer Yudkowsky via LessWrong" in html


def test_forum_byline_collapses_coauthor_list():
    """A multi-author post shows 'First Author et al.', never the whole roster
    (a long author list once crashed ingest)."""
    issue, items = _issue_with_items()
    items[0].url = "https://www.alignmentforum.org/posts/abc"
    items[0].source = Source(key="alignmentforum", name="Alignment Forum",
                             type=SourceType.RSS, url="https://af/feed")
    items[0].author = "Buck Shlegeris, Ryan Greenblatt, Fabien Roger"
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "— Buck Shlegeris et al. via Alignment Forum" in text
    assert "Ryan Greenblatt" not in text


def test_any_source_shows_author_when_present():
    """The byline is no longer forum-only: any item with an author is credited
    'Author via Site' — a lab blog's researcher byline included."""
    issue, items = _issue_with_items()
    items[0].url = "https://www.anthropic.com/research/scheming-evals"
    items[0].source = _src("Anthropic")
    items[0].author = "Some Researcher"
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — Some Researcher via Anthropic" in text


def test_author_and_affiliation_combine_over_linked_site():
    """Author + affiliation stack in front of the linked site:
    'Author, Affiliation via Site' — nothing overrides anything away."""
    issue, items = _issue_with_items()
    items[0].url = "https://www.lesswrong.com/posts/abc"
    items[0].source = Source(key="lesswrong", name="LessWrong",
                             type=SourceType.RSS, url="https://lw/feed")
    items[0].author = "Eliezer Yudkowsky"
    items[0].source_label = "MIRI"
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — Eliezer Yudkowsky, MIRI via LessWrong" in text


def test_scorer_affiliation_beats_source_label_and_dedupes_site():
    """author_affiliation (scorer-extracted) is the preferred affiliation, and
    an affiliation that just repeats the linked site is deduped away."""
    issue, items = _issue_with_items()
    items[0].url = "https://arxiv.org/abs/2607.01234"
    items[0].source = _src("arXiv cs.AI")
    items[0].author = "Grace Doe, John Doe, Jane Roe"
    items[0].author_affiliation = "UK AISI"
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — Grace Doe et al., UK AISI via arXiv" in text
    # An affiliation that IS the site never renders twice ("Reuters via Reuters").
    items[0].author = None
    items[0].author_affiliation = None
    items[0].url = "https://www.reuters.com/technology/x"
    items[0].source = None
    items[0].source_label = "Reuters"
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — Reuters" in text
    assert "Reuters via Reuters" not in text


def test_x_item_credits_handle_via_x():
    """A tweet is credited '@handle via X' — the mapped site name, not the
    feed-row name of whatever non-X source carried it. (An account whose
    display name we hold reads 'Name (@handle) via X':
    tests/test_x_attribution_names.py.)"""
    issue, items = _issue_with_items()
    items[0].url = "https://x.com/samb/status/123"
    items[0].source = _src("Sam Bltman")
    items[0].author = "@samb"
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — @samb via X" in text


def test_short_site_name_never_swallows_affiliation():
    """Regression: the mapped site "X" normalises to one char — an ungated
    containment dedup dropped any affiliation containing that letter ("xAI",
    "Vox") from every tweet's attribution."""
    issue, items = _issue_with_items()
    items[0].url = "https://x.com/xai/status/1"
    items[0].source = _src("xAI account")
    items[0].author = "Grace Doe"
    items[0].author_affiliation = "xAI"
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — Grace Doe, xAI via X" in text


def test_multi_part_public_suffix_uses_registrable_label():
    """bbc.co.uk must match on "bbc", not the public-suffix label "co" (which
    would spuriously containment-match many names)."""
    issue, items = _issue_with_items()
    items[0].url = "https://www.bbc.co.uk/news/technology-1"
    items[0].source = _src("BBC News")
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Scheming evals — BBC News" in text


def test_lighter_side_snapshot_carries_author_attribution():
    """The Lighter-Side snapshot's author/affiliation feed the same attribution
    line as a news item."""
    issue, items = _issue_with_items()
    issue.lighter_side = {
        "title": "Robot dog learns to fetch", "url": "https://x.com/ai/status/9",
        "blurb": "a delight", "source_name": None, "author": "@aivillage",
        "affiliation": None,
    }
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Robot dog learns to fetch — @aivillage via X" in text


def test_render_text_has_subscribe_cta(monkeypatch):
    """A forwarded reader gets a one-line path to subscribe (bare host shown)."""
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.integuide.com")
    issue, items = _issue_with_items()
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Forwarded this email? Subscribe at news.integuide.com" in text


def test_render_html_subscribe_cta_is_a_real_link(monkeypatch):
    """The HTML CTA is a hyperlink to the site root, host as anchor text."""
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.integuide.com")
    issue, items = _issue_with_items()
    _, _, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "Forwarded this email?" in html
    assert '<a href="https://news.integuide.com"' in html
    assert ">Subscribe at news.integuide.com</a>" in html


def test_email_footer_links_the_open_source_copy_once():
    """The maintainer's sentence (2026-12-17) sits under the AI caveat, once in
    each part: a link in the HTML, the bare URL in the text. The unsubscribe
    link stays where it was, the footer's last line."""
    issue, items = _issue_with_items()
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    line = ("Integuide AI News is open source, view the repo on GitHub: "
            "https://github.com/Integuide/ai-news")
    lines = text.splitlines()
    assert lines.count(line) == 1
    assert lines[lines.index(digest.AI_CAVEAT) + 1] == line
    assert lines[-1] == "Unsubscribe: https://u/unsub"
    assert html.count(
        'Integuide AI News is open source, <a href="https://github.com/Integuide/ai-news" '
        'style="color:#0b57a4;white-space:nowrap">view the repo on GitHub</a>.'
    ) == 1
    assert html.count("github.com/Integuide/ai-news") == 1
    assert html.index(digest.AI_CAVEAT) < html.index("open source") < html.index(">Unsubscribe</a>")


def test_text_without_the_email_footer_has_no_open_source_line():
    """The JSON API and the MCP tools take the text without the email footer
    (it ends at the AI caveat), so the line is the email's alone."""
    issue, items = _issue_with_items()
    text = digest.render_issue_text(issue, items, email_footer=False)
    assert "github.com/Integuide/ai-news" not in text
    assert text.rstrip().endswith(digest.AI_CAVEAT)


def test_render_text_invites_replies():
    issue, items = _issue_with_items()
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "reply to this email" in text


def test_render_html_hyperlinks_headlines_no_bare_urls():
    """The HTML part links the headline text — the visible body never shows a
    raw URL (they live only inside href attributes)."""
    issue, items = _issue_with_items()
    items[0].source = _src("Alignment Forum")
    _, _, html = digest.render_issue(issue, items, "https://u/unsub?token=t")
    assert '<a href="https://e.com/1"' in html
    assert ">Scheming evals</a>" in html
    # The linked site is what gets credited (the feed name doesn't match e.com).
    assert "— e.com" in html
    assert "Why it matters." in html
    # URLs appear only as attributes, never as visible text.
    assert ">https://e.com/1<" not in html
    # Footer links are anchor text too.
    assert ">Unsubscribe</a>" in html
    assert ">Past editions</a>" in html
    assert "trends" not in html
    assert "Need to reach the editor? Just reply to this email — we read every reply." in html
    assert "Integuide AI News is assembled and edited by AI." in html
    assert "Summaries are AI-generated" not in html and "please verify" not in html


def test_render_html_escapes_third_party_text():
    issue, items = _issue_with_items()
    items[0].title = 'Lead <b>bold</b> & "co"'
    items[0].blurb = "<script>alert(1)</script>"
    _, _, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "<b>bold</b>" not in html
    assert "&lt;b&gt;bold&lt;/b&gt;" in html
    assert "<script>" not in html


def test_render_html_refuses_non_http_hrefs():
    """A stored URL is third-party bytes — javascript:/data: schemes must not
    become anchors; the headline falls back to plain text."""
    issue, items = _issue_with_items()
    items[0].url = "javascript:alert(1)"
    _, _, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "javascript:" not in html
    assert "Scheming evals" in html  # headline still shown, unlinked


def test_render_html_no_items():
    issue = Issue(run_date=date(2026, 5, 31), status=IssueStatus.ASSEMBLED, subject="empty")
    html = digest.render_issue_html(issue, [], "https://u/unsub")
    assert "No sufficiently relevant items" in html


class _FakeMailgun:
    def __init__(self):
        self.sent = []

    async def send(self, to, subject, text, html=None, reply_to=None, headers=None):
        self.sent.append({"to": to, "subject": subject, "text": text, "html": html,
                          "reply_to": reply_to, "headers": headers})
        return {"id": "fake"}


async def test_send_issue_is_multipart(session):
    """Subscriber sends carry both parts: hyperlinked HTML + plain-text fallback."""
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        session.add(it)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()

    fake = _FakeMailgun()
    await digest.send_issue(session, issue, client=fake)
    msg = fake.sent[0]
    assert '<a href="https://e.com/1"' in msg["html"]
    assert "https://e.com/1" in msg["text"]  # the text part keeps the bare URL


async def _carded_issue(session):
    """An issue whose email carries a card and an ICYMI entry, plus the SCORED
    pool rows behind them (one X post spelled differently from its card) and
    an unrelated pool row."""
    from datetime import datetime, timezone
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        session.add(it)
    issue.quick_takes = [
        {"title": "A take", "url": "https://x.com/someone/status/4242?s=20",
         "quote": "q", "blurb": None, "source_name": None, "author": None,
         "affiliation": None},
        {"title": "Forum take", "url": "https://lw/post?commentId=abc",
         "quote": "q", "blurb": None, "source_name": None, "author": None,
         "affiliation": None},
    ]
    issue.icymi = [{"title": "Older paper", "url": "https://arxiv.org/abs/2501.00001",
                    "blurb": "why now", "blurb_spans": None, "source_name": None,
                    "author": None, "affiliation": None, "published": None}]
    now = datetime.now(timezone.utc)
    rows = {
        # The card's own row, under another spelling of the same tweet.
        "tweet": Item(url="https://twitter.com/someone/status/4242", title="A take",
                      status=ItemStatus.SCORED, relevance_score=90, quick_take=True,
                      maintainer_pick=True, fetched_at=now, categories={}),
        "forum": Item(url="https://lw/post?commentId=abc", title="Forum take",
                      status=ItemStatus.SCORED, relevance_score=20, quick_take=True,
                      fetched_at=now, categories={}),
        # The ICYMI entry's row, ingested as the pdf/version variant: ICYMI
        # keys by coverage_key, which folds it onto the entry's /abs/ URL.
        "paper": Item(url="https://arxiv.org/pdf/2501.00001v2", title="Older paper",
                      status=ItemStatus.SCORED, relevance_score=70, fetched_at=now,
                      categories={}),
        "other": Item(url="https://e.com/unrelated", title="Unrelated candidate",
                      status=ItemStatus.SCORED, relevance_score=80, fetched_at=now,
                      categories={}),
    }
    session.add_all(rows.values())
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()
    return issue, rows


async def test_send_issue_marks_card_and_icymi_rows_included(session):
    """The rows behind a sent edition's cards + ICYMI entries leave the pools
    (INCLUDED, no issue_id) — before 2026-09-17 they stayed SCORED and were
    re-listed as candidates in every pool for the rest of the window. X
    statuses match on tweet id, and an unrelated pool row is untouched."""
    issue, rows = await _carded_issue(session)
    await digest.send_issue(session, issue, client=_FakeMailgun())
    assert issue.status == IssueStatus.SENT
    for key in ("tweet", "forum", "paper"):
        assert rows[key].status == ItemStatus.INCLUDED, key
        assert rows[key].issue_id is None, key  # a card is not an issue item
    assert rows["other"].status == ItemStatus.SCORED
    # The trends contract still counts only the issue's own items.
    from sqlalchemy import select
    linked = (await session.execute(
        select(Item).where(Item.issue_id == issue.id))).scalars().all()
    assert {it.url for it in linked} == {"https://e.com/1", "https://e.com/2"}


async def test_send_issue_marking_failure_never_unsends(session, monkeypatch):
    """The pool bookkeeping runs AFTER delivery: a failure there is logged
    and noted, and the issue is SENT regardless — an exception propagating
    out would roll the stamp back and the next finalize tick would
    re-broadcast to everyone who already has the digest."""
    from ai_news.anomalies import drain_anomalies
    from ai_news.pipeline import assemble

    async def _boom(session, issue):
        raise RuntimeError("db hiccup")

    monkeypatch.setattr(assemble, "mark_carded_items_included", _boom)
    issue, rows = await _carded_issue(session)
    sent = await digest.send_issue(session, issue, client=_FakeMailgun())
    assert sent == 1
    assert issue.status == IssueStatus.SENT
    assert issue.sent_at is not None
    assert rows["tweet"].status == ItemStatus.SCORED  # the sweep didn't happen
    assert any(n["stage"] == "send" and "could not be retired" in n["message"]
               for n in drain_anomalies())


async def test_send_issue_dry_run_leaves_card_rows_in_pool(session):
    """A dry run / unmarked test send never touches the pools."""
    issue, rows = await _carded_issue(session)
    await digest.send_issue(session, issue, client=_FakeMailgun(), dry_run=True)
    assert issue.status != IssueStatus.SENT
    assert all(r.status == ItemStatus.SCORED for r in rows.values())
    await digest.send_issue(session, issue, client=_FakeMailgun(), mark_sent=False)
    assert all(r.status == ItemStatus.SCORED for r in rows.values())


async def test_send_issue_only_active(session):
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        session.add(it)
    session.add(Subscriber(email="active@x.com", email_normalized="active@x.com", status=SubscriberStatus.ACTIVE))
    session.add(Subscriber(email="gone@x.com", email_normalized="gone@x.com", status=SubscriberStatus.UNSUBSCRIBED))
    await session.flush()

    fake = _FakeMailgun()
    sent = await digest.send_issue(session, issue, client=fake)
    assert sent == 1
    assert fake.sent[0]["to"] == "active@x.com"
    assert issue.status == IssueStatus.SENT
    assert issue.recipient_count == 1
    assert issue.sent_at is not None


async def test_send_issue_sets_one_click_unsubscribe_headers(session, monkeypatch):
    """Subscriber sends carry the RFC 8058 headers (Gmail/Yahoo bulk-sender
    requirement + the mail client's native Unsubscribe button)."""
    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example.com")
    issue, _ = _issue_with_items()
    session.add(issue)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE, unsubscribe_token="tok42"))
    await session.flush()

    fake = _FakeMailgun()
    await digest.send_issue(session, issue, client=fake)
    headers = fake.sent[0]["headers"]
    assert headers["List-Unsubscribe"] == "<https://news.example.com/unsubscribe?token=tok42>"
    assert headers["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click"


async def test_send_issue_preview_token_gets_no_unsubscribe_headers(session):
    """A maintainer test send with no matching subscriber uses the synthetic
    'preview' token — a one-click POST on it would be a no-op, so skip it."""
    issue, _ = _issue_with_items()
    session.add(issue)
    await session.flush()

    fake = _FakeMailgun()
    await digest.send_issue(
        session, issue, client=fake,
        recipient_override="maintainer@x.com", mark_sent=False,
    )
    assert fake.sent[0]["headers"] is None


async def test_send_issue_sets_reply_to(session, monkeypatch):
    monkeypatch.setattr(config, "DIGEST_REPLY_TO", "admin@integuide.com")
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        session.add(it)
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()

    fake = _FakeMailgun()
    await digest.send_issue(session, issue, client=fake)
    assert fake.sent[0]["reply_to"] == "admin@integuide.com"


async def test_send_issue_no_reply_to_by_default(session):
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com",
                           status=SubscriberStatus.ACTIVE))
    await session.flush()
    fake = _FakeMailgun()
    await digest.send_issue(session, issue, client=fake)
    assert fake.sent[0]["reply_to"] is None  # config.DIGEST_REPLY_TO default ""


async def test_send_issue_dry_run(session):
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    session.add(Subscriber(email="a@x.com", email_normalized="a@x.com"))
    await session.flush()

    fake = _FakeMailgun()
    sent = await digest.send_issue(session, issue, client=fake, dry_run=True)
    assert sent == 1
    assert fake.sent == []  # nothing actually sent
    assert issue.status != IssueStatus.SENT  # dry run doesn't mark sent


async def _issue_and_subscribers(session, emails):
    issue, items = _issue_with_items()
    session.add(issue)
    await session.flush()
    for it in items:
        it.issue_id = issue.id
        it.status = ItemStatus.INCLUDED
        session.add(it)
    for e in emails:
        session.add(Subscriber(email=e, email_normalized=e, status=SubscriberStatus.ACTIVE))
    await session.flush()
    return issue


class _RaisingMailgun:
    async def send(self, *a, **kw):
        raise RuntimeError("mailgun down")


class _ApiErrorMailgun:
    """Configured client whose sends fail at the API level (returns None)."""

    is_configured = True

    async def send(self, *a, **kw):
        return None


class _UnconfiguredMailgun:
    """The dev log-only fallback: not configured, returns None."""

    is_configured = False

    async def send(self, *a, **kw):
        return None


async def test_send_issue_total_failure_raises_and_stays_unsent(session):
    issue = await _issue_and_subscribers(session, ["a@x.com", "b@x.com"])
    with pytest.raises(digest.DigestDeliveryError):
        await digest.send_issue(session, issue, client=_RaisingMailgun())
    assert issue.status == IssueStatus.ASSEMBLED  # retryable, not falsely SENT
    assert issue.sent_at is None


async def test_send_issue_api_error_counts_as_failure(session):
    """MailgunClient returns None (no raise) on a non-200 — that's a non-delivery."""
    issue = await _issue_and_subscribers(session, ["a@x.com"])
    with pytest.raises(digest.DigestDeliveryError):
        await digest.send_issue(session, issue, client=_ApiErrorMailgun())
    assert issue.status == IssueStatus.ASSEMBLED


async def test_send_issue_unconfigured_client_still_dev_sends(session):
    """None from an *unconfigured* client is the dev fallback, not a failure."""
    issue = await _issue_and_subscribers(session, ["a@x.com"])
    sent = await digest.send_issue(session, issue, client=_UnconfiguredMailgun())
    assert sent == 1
    assert issue.status == IssueStatus.SENT


async def test_send_issue_zero_subscribers_does_not_raise(session):
    """An empty recipient list is a legitimate early-life state, not a
    delivery failure — the cron must not page the maintainer over it."""
    issue, _ = _issue_with_items()
    session.add(issue)
    await session.flush()

    sent = await digest.send_issue(session, issue, client=_RaisingMailgun())
    assert sent == 0
    assert issue.status == IssueStatus.SENT
    assert issue.recipient_count == 0


async def test_send_issue_override_total_failure_does_not_raise(session):
    """A failed maintainer test send (recipient_override, mark_sent=False)
    reports 0 — it must not raise or touch the issue's broadcast state."""
    issue, _ = _issue_with_items()
    session.add(issue)
    await session.flush()

    sent = await digest.send_issue(
        session, issue, client=_RaisingMailgun(),
        recipient_override="me@x.com", mark_sent=False,
    )
    assert sent == 0
    assert issue.status == IssueStatus.ASSEMBLED
    assert issue.sent_at is None


async def test_send_failure_for_invalid_address_suppresses_subscriber(session):
    """A syntactically invalid stored address 400s at Mailgun on EVERY send,
    and — because the message is never accepted — no bounce event ever fires
    to suppress it via the webhook. The failed send itself must suppress it
    (seen live: one `..` address failed four consecutive daily broadcasts).
    The valid Gmail sibling that shares its dot-stripped normalized form must
    NOT be caught in the sweep."""
    from sqlalchemy import select

    class _RejectsInvalid:
        is_configured = True

        async def send(self, to, *a, **kw):
            return None if ".." in to else {"id": "ok"}

    issue = await _issue_and_subscribers(
        session, ["bad..dots@gmail.com", "bad.dots@gmail.com"]
    )
    sent = await digest.send_issue(session, issue, client=_RejectsInvalid())
    assert sent == 1
    assert issue.status == IssueStatus.SENT

    bad = (await session.execute(
        select(Subscriber).where(Subscriber.email == "bad..dots@gmail.com")
    )).scalar_one()
    assert bad.status == SubscriberStatus.UNSUBSCRIBED
    assert bad.unsubscribed_at is not None
    sibling = (await session.execute(
        select(Subscriber).where(Subscriber.email == "bad.dots@gmail.com")
    )).scalar_one()
    assert sibling.status == SubscriberStatus.ACTIVE

    events = (await session.execute(select(SubscriberEvent))).scalars().all()
    assert [(e.event, e.source) for e in events] == [("bounced", "send-invalid-address")]
    assert events[0].meta["email"] == "bad..dots@gmail.com"


async def test_override_send_failure_never_suppresses(session):
    """An ops-panel test send (recipient_override) that fails must not
    suppress a matching subscriber row — the override path is a manual
    check, not a broadcast, and (e.g.) a deliberately-typo'd deliverability
    probe must never unsubscribe a real reader. Pins the
    `if not recipient_override` guard in send_issue's failure branches."""
    from sqlalchemy import select

    class _RejectsInvalid:
        is_configured = True

        async def send(self, to, *a, **kw):
            return None if ".." in to else {"id": "ok"}

    issue = await _issue_and_subscribers(session, ["bad..dots@gmail.com"])
    sent = await digest.send_issue(
        session, issue, client=_RejectsInvalid(),
        recipient_override="bad..dots@gmail.com", mark_sent=False,
    )
    assert sent == 0
    sub = (await session.execute(
        select(Subscriber).where(Subscriber.email == "bad..dots@gmail.com")
    )).scalar_one()
    assert sub.status == SubscriberStatus.ACTIVE
    assert (await session.execute(select(SubscriberEvent))).scalars().all() == []


async def test_send_failure_for_valid_address_is_not_suppressed(session):
    """A valid-format address that failed is plausibly transient (Mailgun
    hiccup) — leave it alone; permanent failures arrive as webhook bounces."""
    from sqlalchemy import select

    issue = await _issue_and_subscribers(session, ["fine@x.com"])
    with pytest.raises(digest.DigestDeliveryError):
        await digest.send_issue(session, issue, client=_ApiErrorMailgun())
    sub = (await session.execute(
        select(Subscriber).where(Subscriber.email == "fine@x.com")
    )).scalar_one()
    assert sub.status == SubscriberStatus.ACTIVE
    assert (await session.execute(select(SubscriberEvent))).scalars().all() == []


async def test_send_issue_partial_failure_marks_sent_with_honest_count(session):
    """One failed recipient doesn't fail the run (a retry would double-send the
    rest) — but recipient_count must reflect actual deliveries."""

    class _FlakyMailgun:
        is_configured = True

        def __init__(self):
            self.calls = 0

        async def send(self, *a, **kw):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient")
            return {"id": "ok"}

    issue = await _issue_and_subscribers(session, ["a@x.com", "b@x.com"])
    sent = await digest.send_issue(session, issue, client=_FlakyMailgun())
    assert sent == 1
    assert issue.status == IssueStatus.SENT
    assert issue.recipient_count == 1


# --- Closing sections: Claude's Vibes + the Lighter Side ---------------------


def _issue_with_closers(**kw):
    issue, items = _issue_with_items()
    for k, v in kw.items():
        setattr(issue, k, v)
    return issue, items


def test_vibes_renders_after_news_before_lighter_side():
    """Order per the editorial decision: news → Claude's Vibes → Lighter Side."""
    issue, items = _issue_with_closers(
        vibes="First paragraph.\n\nSecond paragraph with a candid take.",
        lighter_side={"title": "Agents threw a party", "url": "https://v.example/village",
                      "source_name": "AI Village", "blurb": "Wholesome chaos."},
    )
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    # Both sections present, in the right order, after the news.
    assert text.index("OTHER NEWS") < text.index("CLAUDE'S VIBES") < text.index("LIGHTER SIDE")
    assert "First paragraph." in text and "Second paragraph with a candid take." in text
    assert "Agents threw a party — AI Village" in text
    assert "https://v.example/village" in text
    assert html.index("Claude") < html.index("Lighter side")
    assert '<a href="https://v.example/village"' in html


def test_closers_absent_when_unset():
    """A plain issue (no vibes / lighter_side) carries neither section."""
    issue, items = _issue_with_items()
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    for out in (text.upper(), html.upper()):
        assert "VIBES" not in out and "LIGHTER" not in out


def test_vibes_only_renders_without_lighter_side():
    issue, items = _issue_with_closers(vibes="Just the column today.")
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "CLAUDE'S VIBES" in text and "LIGHTER SIDE" not in text


def test_lighter_side_blank_vibes_is_omitted():
    """Whitespace-only vibes must not emit an empty heading."""
    issue, items = _issue_with_closers(vibes="   \n\n  ")
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "CLAUDE'S VIBES" not in text and "Claude" not in html


def test_vibes_poem_line_breaks_survive_both_parts():
    """The column may be a poem: stanza-internal newlines must reach the reader
    (verbatim in text, <br> in HTML), never collapse to run-on prose."""
    poem = "The benchmarks climb,\nthe labs release.\n\nAnd we, <watchful>, keep the score."
    issue, items = _issue_with_closers(vibes=poem)
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "The benchmarks climb,\nthe labs release." in text
    assert "The benchmarks climb,<br>the labs release." in html
    # Escaping still applies around the breaks.
    assert "&lt;watchful&gt;" in html and "<watchful>" not in html


def test_lighter_side_unsafe_url_is_neutralised():
    """A javascript: lighter-side URL never becomes an href (scheme allowlist)."""
    issue, items = _issue_with_closers(
        lighter_side={"title": "x", "url": "javascript:alert(1)",
                      "source_name": "y", "blurb": "z"},
    )
    _, _, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "javascript:alert" not in html  # rendered as an unlinked <span>


def test_lighter_side_missing_url_is_dropped():
    """No real link → no Lighter Side section (defends the _has_lighter_side gate)."""
    issue, items = _issue_with_closers(
        lighter_side={"title": "x", "url": "", "source_name": "y", "blurb": "z"},
    )
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "LIGHTER SIDE" not in text and "Lighter side" not in html


# --- Recommended-reading flag (bold = "read the full piece, not our summary") -


def test_recommended_item_is_bold_in_html():
    """A recommended item's headline is bold (font-weight:600); others are not."""
    issue, items = _issue_with_items()
    items[1].recommended = True  # an "Other news" item
    _, _, html = digest.render_issue(issue, items, "https://u/unsub")
    # The recommended headline link carries the bold weight...
    assert '<a href="https://e.com/2" style="font-weight:600;' in html
    # ...the non-recommended top story does not.
    assert '<a href="https://e.com/1" style="font-weight:600;' not in html
    assert '<a href="https://e.com/1" style="color:' in html


def test_recommended_item_labelled_in_text():
    """Plain text can't bold — a recommended item carries a [Recommended] label
    (after the headline, before the source), others don't."""
    issue, items = _issue_with_items()
    items[1].recommended = True
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert "Control monitoring [Recommended]" in text
    assert "Scheming evals [Recommended]" not in text  # the top story isn't flagged


def test_top_story_not_bold_or_enlarged_by_default():
    """Bold now means 'recommended', not 'lead'. A non-recommended top story is
    set apart only by the Top story heading — neither bold nor a larger font."""
    issue, items = _issue_with_items()  # nothing recommended
    _, _, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "font-weight:600" not in html  # no headline is bold
    assert "font-size:16px" not in html   # the old top-story enlargement is gone


def test_recommended_top_story_is_bold():
    """The two signals are orthogonal: a top story that is ALSO recommended bolds
    (and labels in text)."""
    issue, items = _issue_with_items()
    items[0].recommended = True
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert '<a href="https://e.com/1" style="font-weight:600;' in html
    assert "Scheming evals [Recommended]" in text


def test_no_recommended_items_means_no_bold_or_label():
    """The common case (zero recommended) leaves the digest unmarked."""
    issue, items = _issue_with_items()
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "[Recommended]" not in text
    assert "font-weight:600" not in html


# --- Quick Takes (the shortform quote cards) -----------------------------------


def _qt(url="https://x.com/researcher/status/9", quote="Evals are saturating fast.",
        **kw):
    d = {"title": quote, "url": url, "quote": quote, "blurb": None,
         "source_name": "@researcher (X)", "author": "@researcher",
         "affiliation": None}
    d.update(kw)
    return d


def test_quick_takes_render_between_news_and_closers():
    issue, items = _issue_with_closers(
        vibes="The column.",
        quick_takes=[
            _qt(),
            _qt(url="https://x.com/lab/status/10", quote="Second take.",
                blurb="Why this matters.", author="@lab"),
        ],
    )
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    # Text: after the news, before the closers; quote + attribution + URL + note.
    assert text.index("OTHER NEWS") < text.index("QUICK TAKES") < text.index("CLAUDE'S VIBES")
    assert '"Evals are saturating fast."' in text
    assert "— @researcher via X" in text
    assert "https://x.com/researcher/status/9" in text
    assert "Why this matters." in text
    # HTML: a blockquote card per take, hrefs gated + escaped. The section
    # heading, not the inbox preview line above it ("Quick takes from @lab").
    assert html.index("Other news") < html.index(">Quick takes</h2>") < html.index("Claude")
    assert html.count("<blockquote") == 2
    assert "“Evals are saturating fast.”" in html
    assert '<a href="https://x.com/researcher/status/9"' in html
    assert "View post" in html


def test_quick_take_multiline_quote_keeps_its_line_breaks():
    """2026-09-21: a card quotes a post as its author laid it out. The text
    part indents every line under the opening quote mark; the HTML part
    renders a single break as ``<br>`` and a blank-line run as a new, tight
    paragraph (2026-09-22 — ``<br><br>`` gave a paragraph the same gap as the
    next card) — escaped first, so markup in a post stays text."""
    issue, items = _issue_with_closers(
        quick_takes=[_qt(quote="First line <b>bold</b>\nsecond line\n\nnew para")],
    )
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert '1. "First line <b>bold</b>\n   second line\n\n   new para"' in text
    assert ('<p style="margin:0 0 8px">“First line &lt;b&gt;bold&lt;/b&gt;<br>second line</p>'
            '<p style="margin:0">new para”</p>') in html
    assert "<br><br>" not in html
    assert "<b>bold</b>" not in html


def test_a_cards_picture_words_show_under_the_post_on_every_surface():
    """2026-12-19: a card may quote the words printed in its post's picture
    (``image_text``): labelled, under the post's own words, set off like a
    passage the author quotes, escaped like the quote; a card without them
    draws as before."""
    from server.templates import _render_quick_takes

    words = "Table 1 <b>scores</b>\nModel A: 91%"
    issue, items = _issue_with_closers(
        quick_takes=[_qt(image_text=words), _qt(url="https://x.com/l/status/2")])
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert ('1. "Evals are saturating fast."\n   Text in the image:\n'
            '   "Table 1 <b>scores</b>\n   Model A: 91%"\n   — @researcher via X') in text
    assert text.count("Text in the image:") == 1
    assert (f"“Evals are saturating fast.”</p><p style=\"font-size:13px;{digest._MUTED};"
            f"margin:10px 0 4px\">Text in the image:</p>"
            f"<p{digest._QT_NESTED_LAST_STYLE}>“Table 1 &lt;b&gt;scores&lt;/b&gt;<br>"
            "Model A: 91%”</p>") in html
    assert "<b>scores</b>" not in html and html.count("Text in the image:") == 1
    web = _render_quick_takes(issue)
    assert ('“Evals are saturating fast.”</p><p class="img-label">Text in the image:</p>'
            '<p class="nested">“Table 1 &lt;b&gt;scores&lt;/b&gt;<br>Model A: 91%”</p>') in web
    assert web.count("Text in the image:") == 1 and "<b>scores</b>" not in web


def test_quick_takes_text_part_numbers_each_take():
    """2026-09-22: a multi-paragraph post carries blank lines of its own, so
    the blank line between takes no longer marked a boundary in the text
    part — takes are numbered like OTHER NEWS, continuation lines indented
    under the opening quote mark."""
    issue, items = _issue_with_closers(
        quick_takes=[_qt(quote="Para one.\n\nPara two."),
                     _qt(url="https://x.com/lab/status/10", quote="Second take.",
                         blurb="Framing.")],
    )
    _, text, _ = digest.render_issue(issue, items, "https://u/unsub")
    assert '1. "Para one.\n\n   Para two."\n   — @researcher via X\n' in text
    assert ('2. "Second take."\n   — @researcher via X\n   https://x.com/lab/status/10\n'
            '   Framing.\n') in text


def test_quick_take_email_card_is_boxed_per_take():
    """2026-09-22: each take is its own boxed card (border all round, tint),
    not a left rule — readers couldn't tell where one take ended."""
    issue, items = _issue_with_closers(quick_takes=[_qt(), _qt(url="https://x.com/l/status/2")])
    _, _, html = digest.render_issue(issue, items, "https://u/unsub")
    assert html.count(f'<blockquote style="{digest._QT_CARD_STYLE}">') == 2
    # The box itself, not just a constant compared against itself: a border
    # on every side, a tint and rounded corners (#677 review).
    assert re.search(r"(^|;)border:1px solid #[0-9a-f]{6}(;|$)", digest._QT_CARD_STYLE)
    assert "border-left" not in digest._QT_CARD_STYLE
    assert "border-radius:" in digest._QT_CARD_STYLE and "background:#" in digest._QT_CARD_STYLE


def test_quote_html_nests_chevron_lines_and_keeps_comparisons():
    """A ">"-led line is the author quoting someone (the email/markdown
    convention): rendered as a nested ``<p>`` with the chevron dropped, a
    run of consecutive nested lines (across paragraph breaks) as ONE block
    with ``<br>`` between them — never a display:block span, which
    Outlook's Word engine ignores (#676 review). A chevron before a
    digit/symbol is a comparison and stays literal; before a quote mark or
    an @handle it is still quoting. The curly quotes sit inside the first
    and last line, nested or not."""
    html = digest.quote_html(
        "Read this -\n\n> Matt: Literal faxes.\n\n>Ezra: Really?\nr > 1\n> 50% agree",
        p_attr=' class="p"', nested_attr=' class="n"')
    assert html == (
        '<p class="p">“Read this -</p>'
        '<p class="n">Matt: Literal faxes.<br>Ezra: Really?</p>'
        '<p class="p">r &gt; 1<br>&gt; 50% agree”</p>'
    )
    assert "<span" not in html and "display:block" not in html
    assert digest.quote_html('> "No. Not close."\n> @ezra pushed back', nested_attr=' class="n"') == (
        '<p class="n">“&quot;No. Not close.&quot;<br>@ezra pushed back”</p>'
    )
    # Quote marks land inside a nested first/last line; empty quote → "".
    assert digest.quote_html("> Only nested") == "<p>“Only nested”</p>"
    assert digest.quote_html("  \n ") == ""
    # The email card wires the nested style; the text part keeps the chevron.
    # A nested block that CLOSES the quote gets the zero-bottom-margin
    # variant, like a plain closing paragraph — the archive's p:last-child
    # rule already did this, the inline email styles didn't (#677 review).
    issue, items = _issue_with_closers(quick_takes=[_qt(quote="Intro\n> Matt: Literal faxes.")])
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert f"<p{digest._QT_NESTED_LAST_STYLE}>Matt: Literal faxes.”</p>" in html
    assert digest._QT_NESTED_LAST_STYLE.startswith(' style="margin:4px 0 0;')
    assert digest._QT_NESTED_STYLE not in html
    assert '1. "Intro\n   > Matt: Literal faxes."' in text
    issue, items = _issue_with_closers(quick_takes=[_qt(quote="Intro\n> Matt: Faxes.\n\nMine.")])
    _, _, html = digest.render_issue(issue, items, "https://u/unsub")
    assert f"<p{digest._QT_NESTED_STYLE}>Matt: Faxes.</p><p{digest._QT_P_LAST_STYLE}>Mine.”</p>" in html


def test_quote_indent_survives_on_every_surface():
    """A nested list's sub-item (indented by ``assemble._clean_lines``) keeps
    its indent: one &nbsp; per space in HTML — the only indent every mail
    client honours — and the line as stored, under the text part's own
    3-space margin (2026-10-29: a LessWrong take's list ran together)."""
    quote = "The problem:\n\n1. In some experiments\n   1. You might\n2. Claude"
    assert digest.quote_html(quote) == (
        "<p>“The problem:</p>"
        "<p>1. In some experiments<br>&nbsp;&nbsp;&nbsp;1. You might<br>2. Claude”</p>"
    )
    issue, items = _issue_with_closers(quick_takes=[_qt(quote=quote)])
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "<br>&nbsp;&nbsp;&nbsp;1. You might<br>" in html
    assert "\n   1. In some experiments\n      1. You might\n   2. Claude" in text


def test_quick_takes_absent_when_unset():
    issue, items = _issue_with_items()
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "QUICK TAKES" not in text and "Quick takes" not in html


def test_quick_take_unsafe_url_never_links():
    issue, items = _issue_with_closers(
        quick_takes=[_qt(url="javascript:alert(1)"),  # renders, but never as an href
                     _qt(url="https://ok.example/p", quote="Kept take.")],
    )
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    # The javascript: URL never becomes an href (scheme allowlist)...
    assert "javascript:alert" not in html
    # ...while the http(s) one renders normally.
    assert "Kept take." in text and "Kept take." in html


def test_quick_take_quote_falls_back_to_title():
    issue, items = _issue_with_closers(
        quick_takes=[{"title": "Title only take", "url": "https://e.com/t",
                      "quote": "", "blurb": None, "source_name": None,
                      "author": None, "affiliation": None}],
    )
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert '"Title only take"' in text and "Title only take" in html


async def test_send_claim_refused_by_the_live_edition_index_sends_nothing(session):
    """ISSUE-9: an ASSEMBLED issue whose day already has a live edition can't
    become SENT (ux_issues_live_run_date). The check before the claim
    (refuse_if_day_is_live) raises a DuplicateEditionError naming the live
    row, before any email, with the row unsent and the session still usable."""
    day = date(2026, 10, 1)  # on/after the index's 2026-06-14 floor
    live = Issue(run_date=day, status=IssueStatus.IN_REVIEW, subject="live", item_count=1)
    session.add(live)
    issue = await _issue_and_subscribers(session, ["a@x.com", "b@x.com"])
    issue.run_date = day
    await session.flush()

    fake = _FakeMailgun()
    with pytest.raises(digest.DuplicateEditionError) as exc:
        await digest.send_issue(session, issue, client=fake)
    assert "already live" in str(exc.value) and str(live.id) in str(exc.value)
    assert fake.sent == []
    assert issue.status == IssueStatus.ASSEMBLED and issue.sent_at is None
    # Only the claim rolled back: the session still reads and writes.
    live.subject = "still writable"
    await session.flush()
    assert (await session.get(Issue, issue.id)).status == IssueStatus.ASSEMBLED


async def test_send_claim_on_the_live_row_itself_is_not_a_duplicate(session):
    """IN_REVIEW → SENT keeps the row live: the index only refuses a SECOND
    live row for the day, never the review's own send."""
    issue = await _issue_and_subscribers(session, ["a@x.com"])
    issue.run_date = date(2026, 10, 1)
    issue.status = IssueStatus.IN_REVIEW
    await session.flush()
    fake = _FakeMailgun()
    assert await digest.send_issue(session, issue, client=fake) == 1
    assert issue.status == IssueStatus.SENT


async def test_send_claim_race_past_the_check_meets_the_index(session, monkeypatch):
    """The index is the backstop for a writer that made the day live after
    the check: its IntegrityError comes back as the same DuplicateEditionError,
    still before any email."""
    async def _no_check(*a, **kw):
        return None

    monkeypatch.setattr(digest, "refuse_if_day_is_live", _no_check)
    day = date(2026, 10, 1)
    session.add(Issue(run_date=day, status=IssueStatus.SENT, subject="live", item_count=1))
    issue = await _issue_and_subscribers(session, ["a@x.com"])
    issue.run_date = day
    await session.flush()
    fake = _FakeMailgun()
    with pytest.raises(digest.DuplicateEditionError, match="already live"):
        await digest.send_issue(session, issue, client=fake)
    assert fake.sent == []
