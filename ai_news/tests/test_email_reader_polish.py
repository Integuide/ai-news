"""The email as a reader meets it: attribution lines, the inbox preview line,
the footer, and the raw-feed email's size and unsubscribe link."""

from datetime import date

import pytest

from ai_news import config, digest
from ai_news.models import Issue, IssueStatus, Item


# --- attribution: the X seed names ------------------------------------------
#
# Every X source is seeded as "<Name> (X)" (sources/x_seed._specs), and the
# card snapshot stores that as source_name — so the affiliation half of the
# attribution carried the site's own marker in front of "via X".

def _card(author, source_name, url="https://x.com/someone/status/1"):
    return {"title": "A take", "url": url, "quote": "A take",
            "source_name": source_name, "author": author}


@pytest.mark.parametrize("author,source_name,expected", [
    # A person whose handle is not their name: the name stays, the marker goes.
    ("@unseeded_person", "Jane Roe (X)", "— @unseeded_person, Jane Roe via X"),
    # An account we seeded is credited name first, handle in brackets, and the
    # card's source_name no longer repeats the name (tests/
    # test_x_attribution_names.py holds the rule).
    ("@robertwiblin", "Rob Wiblin (X)", "— Rob Wiblin (@robertwiblin) via X"),
    ("@tszzl", "roon (X)", "— roon (@tszzl) via X"),
    # A seed name that ends in its own bracket keeps it.
    ("@allTheYud", "Eliezer Yudkowsky (alt) (X)",
     "— Eliezer Yudkowsky (alt) (@allTheYud) via X"),
    # The scouts' spelling of the same marker; the name then repeats the handle.
    ("@ExampleLabResearch", "Example Lab on X", "— @ExampleLabResearch via X"),
    # The same label on an account we seed (Epoch, since the 2026-11-20
    # retro): the seeded name leads, as for any followed account.
    ("@EpochAIResearch", "Epoch AI on X", "— Epoch AI (@EpochAIResearch) via X"),
    # An affiliation that is only the linked site's hostname says nothing.
    ("@OcanaSantero", "twitter.com", "— @OcanaSantero via X"),
    ("@OcanaSantero", "x.com", "— @OcanaSantero via X"),
    # Handle and name already deduped before this change: an unseeded
    # account is unchanged, a seeded (here retired) one gains its name.
    ("@samb", "Sam Bltman (X)", "— @samb via X"),
    ("@sama", "Sam Altman (X)", "— Sam Altman (@sama) via X"),
    ("@researcher", "@researcher (X)", "— @researcher via X"),
])
def test_x_attribution_drops_the_site_marker(author, source_name, expected):
    assert digest._quick_take_attribution(_card(author, source_name)) == expected


def test_site_marker_is_only_stripped_for_the_linked_site():
    """ "(X)" on an affiliation is a site marker only when the link goes to X;
    an organisation whose name merely ends that way is left alone, and so is
    one that contains the site's letter ("xAI")."""
    it = Item(url="https://example.org/post", title="Post", author="Jane Doe",
              source_label="Project (X)", source=None)
    assert digest._fmt_source(it) == "Jane Doe, Project (X) via example.org"
    it = Item(url="https://x.com/xai/status/1", title="Post", author="Grace Doe",
              author_affiliation="xAI", source=None)
    assert digest._fmt_source(it) == "Grace Doe, xAI via X"


def test_marker_strip_covers_any_mapped_site():
    it = Item(url="https://www.lesswrong.com/posts/abc/x", title="Post",
              author="Zvi", source_label="Don't Worry About the Vase on LessWrong",
              source=None)
    assert digest._fmt_source(it) == "Zvi, Don't Worry About the Vase via LessWrong"


# --- the inbox preview line ---------------------------------------------------
#
# A mail client builds the preview from the HTML part's first visible text,
# which was the subject again (the <h1>) and then the lead headline. The
# subject names the top two stories, so the preview starts at the third.

_TITLES = ["The lead story", "Second story", "Third story", "Fourth story"]


def _edition(n_items=3, **issue_kw):
    issue_kw.setdefault("subject", "Digest: The lead story, Second story")
    issue = Issue(run_date=date(2026, 11, 11), status=IssueStatus.ASSEMBLED, **issue_kw)
    items = [
        Item(url=f"https://e.com/{i}", title=_TITLES[i], blurb="Why.", categories={})
        for i in range(n_items)
    ]
    return issue, items


def _preheader(html):
    """The hidden preview block's text, or None when the email has none."""
    import re
    m = re.search(r'<body[^>]*><div style="display:none[^"]*">(.*?)</div>', html, re.S)
    if not m:
        return None
    return re.sub(r"(?:&#847;|&zwnj;|&nbsp;)+$", "", m.group(1))


def test_preheader_names_the_stories_the_subject_does_not():
    issue, items = _edition(4)
    html = digest.render_issue_html(issue, items, "https://u/unsub")
    assert _preheader(html) == "Also: Third story · Fourth story"
    # First thing in the body, ahead of the subject <h1>; hidden; and padded
    # so the client doesn't pull the <h1> in after it.
    assert html.index("Also: Third story") < html.index("<h1")
    assert "mso-hide:all" in html
    assert "&#847;&zwnj;&nbsp;" in html
    # The top two are the subject's job, never the preview's.
    assert "The lead story" not in _preheader(html)
    assert "Second story" not in _preheader(html)


def test_preheader_never_repeats_a_subject_story_2026_11_24():
    """The 24 November 2026 edition as it went out: the subject names the top
    two stories, and the inbox line led with the second of them."""
    titles = [
        "Microsoft AI reports its base model's score on OpenAI's perplexity test",
        "Jensen Huang Reinstated as Nvidia CEO",
        "Superintelligence is Arriving",
        "Human empowerment in a few fake graphs",
    ]
    issue = Issue(
        run_date=date(2026, 11, 24), status=IssueStatus.SENT,
        subject="Digest: Microsoft's perplexity score, Huang reinstated at Nvidia",
        releases=[{"name": "GLM-5.4", "url": "https://z.example/glm", "note": "n"}],
    )
    items = [Item(url=f"https://e.com/{i}", title=t, blurb="Why.", categories={})
             for i, t in enumerate(titles)]
    text = _preheader(digest.render_issue_html(issue, items, "https://u/unsub"))
    assert text == (
        "Also: Superintelligence is Arriving · Human empowerment in a few fake "
        "graphs · GLM-5.4"
    )
    assert "Huang" not in text and "perplexity" not in text


def _x_card(name, handle, n=1):
    return {"title": "t", "url": f"https://x.com/{handle}/status/{n}", "quote": "q",
            "author": f"@{handle}", "author_name": name}


def test_preheader_names_what_the_sections_hold_never_counts_2026_12_14():
    """The 14 December 2026 edition as it went out: one story, named by the
    subject, so the line was counts alone ("Also: 1 release · 6 quick takes ·
    30 Days On · Six Months On"). The maintainer asked for "other stories
    headings or quick takes ... not a list of the number of items"."""
    issue = Issue(
        run_date=date(2026, 12, 14), status=IssueStatus.SENT,
        subject="Digest: Eli Tyre on why human values would splinter even without AI",
        releases=[{"name": "MiniMax Internal Model (MIM)",
                   "url": "https://www.minimax.cn/news/mim", "note": "n"}],
        funding=[
            {"name": "AIM Safety Fellowship", "url": "https://aim.example/apply", "why": "new"},
            {"name": "MATS Summer 2027", "url": "https://mats.example/apply", "why": "new"},
        ],
        quick_takes=[
            _x_card("Charles Foster", "CFGeek", 1), _x_card("Oz Amram", "OzAmram", 2),
            _x_card("Daniel Kokotajlo", "DKokotajlo", 3),
            _x_card("Charbel-Raphaël Segerie", "CRSegerie", 4),
            _x_card("Elliot Glazer", "ElliotGlazer", 5),
            _x_card("Eliezer Yudkowsky (alt)", "allTheYud", 6),
        ],
        checkins=[{"label": label, "items": [
            {"title": "Old story", "url": "https://e.com/old", "update": "Since then."}]}
            for label in ("30 Days On", "Six Months On")],
    )
    items = [Item(url="https://www.lesswrong.com/posts/x", blurb="Why.", categories={},
                  title="The fragility of value is a problem of all transhumanism, "
                        "not just a problem of aligning a superintelligence")]
    text = _preheader(digest.render_issue_html(issue, items, "https://u/unsub"))
    assert text == (
        "Also: Quick takes from Charles Foster, Oz Amram, Daniel Kokotajlo and more · "
        "MiniMax Internal Model (MIM) · AIM Safety Fellowship"
    )
    assert len(text) <= digest.PREHEADER_MAX_CHARS
    assert not any(ch.isdigit() for ch in text.replace("2027", ""))


def test_preheader_order_stories_takes_releases_icymi_funding_checkins():
    issue, items = _edition(
        3,
        releases=[{"name": "Model A", "url": "https://lab.example/a", "note": "n"}],
        quick_takes=[_x_card("Jane Roe", "janeroe")],
        icymi=[{"title": "An older piece", "url": "https://old.example/p", "blurb": "b"}],
        funding=[{"name": "A Fellowship", "url": "https://f.example/", "why": "new"}],
        checkins=[{"label": "30 Days On", "items": [
            {"title": "Old story", "url": "https://e.com/old", "update": "Since then."}]}],
    )
    html = digest.render_issue_html(issue, items, "https://u/unsub")
    assert _preheader(html) == (
        "Also: Third story · Quick take from Jane Roe · Model A · An older piece"
        " · A Fellowship · 30 Days On"
    )


@pytest.mark.parametrize("cards,expected", [
    # One card: singular.
    ([("Jane Roe", "janeroe", 1)], "Quick take from Jane Roe"),
    # Two authors, both named: "A and B".
    ([("Jane Roe", "janeroe", 1), ("Sam Poe", "sampoe", 2)],
     "Quick takes from Jane Roe and Sam Poe"),
    # Two cards from one author name them once.
    ([("Jane Roe", "janeroe", 1), ("Jane Roe", "janeroe", 2)], "Quick takes from Jane Roe"),
    # More authors than PREHEADER_QUICK_TAKE_NAMES: the first three, "and more".
    ([(f"Person {c}", f"p{c}", i) for i, c in enumerate("ABCD")],
     "Quick takes from Person A, Person B, Person C and more"),
])
def test_preheader_names_who_wrote_the_quick_takes(cards, expected):
    issue, items = _edition(2, quick_takes=[_x_card(*c) for c in cards])
    assert _preheader(digest.render_issue_html(issue, items)) == f"Also: {expected}"


def test_preheader_quick_takes_handle_when_no_name_and_more_for_a_nameless_card():
    issue, items = _edition(2, quick_takes=[
        {"title": "t", "url": "https://x.com/someone/status/1", "quote": "q",
         "author": "@someone"},
        {"title": "t", "url": "https://example.org/post", "quote": "q"},
    ])
    assert _preheader(digest.render_issue_html(issue, items)) == (
        "Also: Quick takes from @someone and more"
    )


def test_preheader_skips_a_release_that_is_a_story_or_in_the_subject():
    """A release shares the day with its own story (the 13 Dec Inkling 2 Mini
    Base line linked the story's page), and the subject can name it (12 Dec,
    "GPT-6.3 Astra ships"): either way the preview would say it twice."""
    issue, items = _edition(
        2,
        subject="Digest: The lead story, GPT-6.3 Astra ships",
        releases=[
            {"name": "Inkling 2 Mini Base", "url": "https://www.e.com/1/", "note": "n"},
            {"name": "GPT-6.3 Astra", "url": "https://openai.example/astra", "note": "n"},
            {"name": "Gemini Transcribe 1", "url": "https://g.example/t", "note": "n"},
            # Two posts announcing one model: two lines, one name.
            {"name": "Gemini Transcribe 1", "url": "https://x.com/g/status/5", "note": "n"},
        ],
    )
    assert _preheader(digest.render_issue_html(issue, items)) == "Also: Gemini Transcribe 1"


@pytest.mark.parametrize("n_items", [1, 2])
def test_no_preheader_when_there_is_nothing_to_add(n_items):
    issue, items = _edition(n_items)
    html = digest.render_issue_html(issue, items, "https://u/unsub")
    assert _preheader(html) is None
    assert "display:none" not in html and "&#847;" not in html
    assert _preheader(digest.render_issue_html(issue, [], "https://u/unsub")) is None


def test_preheader_stops_at_a_whole_entry():
    """Every entry is taken whole or not at all; one that doesn't fit gives
    way to a later one that does."""
    issue, items = _edition(4, quick_takes=[_x_card("Jane Roe", "janeroe")])
    items.append(Item(url="https://e.com/4", title="Fifth story", blurb="Why.",
                      categories={}))
    for n, it in enumerate(items[2:], 3):
        it.title = f"A fairly long headline about one more development in AI policy, part {n}"
    text = _preheader(digest.render_issue_html(issue, items))
    # Story 3 fits; stories 4 and 5 don't, so the quick takes take the room.
    assert text == f"Also: {items[2].title} · Quick take from Jane Roe"
    assert len(text) <= digest.PREHEADER_MAX_CHARS
    assert not text.endswith("…")


def test_preheader_cuts_at_a_word_only_when_nothing_fits_whole():
    issue, items = _edition(3)
    items[2].title = " ".join(["headline"] * 30)
    text = _preheader(digest.render_issue_html(issue, items))
    assert len(text) <= digest.PREHEADER_MAX_CHARS
    assert text.endswith("…")
    kept = text[:-1]
    full = "Also: " + items[2].title
    assert full.startswith(kept) and full[len(kept)] == " "


def test_preheader_is_escaped_and_skips_url_headlines():
    issue, items = _edition(4)
    items[2].title = 'Labs <script>alert("x")</script> & regulators\nmeet'
    items[3].title = "https://e.com/3"  # an unreadable page titled by its URL
    html = digest.render_issue_html(issue, items)
    assert "<script>" not in html
    assert _preheader(html) == (
        "Also: Labs &lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; regulators meet"
    )


def test_preheader_is_email_html_only():
    """Not the text part (it would print), and not the web renderer."""
    from server import templates

    issue, items = _edition(3)
    text = digest.render_issue_text(issue, items, "https://u/unsub")
    assert "Also:" not in text
    assert "Also:" not in templates.render_issue_body(issue, items)


# --- the footer's link to this edition on the web -------------------------------
#
# A reader who wanted to share today's edition could only forward the mail,
# which carries their own unsubscribe link.

def test_subscriber_email_links_its_own_edition_first(monkeypatch):
    import uuid

    monkeypatch.setattr(config, "APP_BASE_URL", "https://news.example.com")
    issue, items = _edition(2)
    issue.id = uuid.UUID("11111111-2222-3333-4444-555555555555")
    permalink = "https://news.example.com/archive/11111111-2222-3333-4444-555555555555"
    _, text, html = digest.render_issue(issue, items, "https://u/unsub?token=t")
    assert f"Read on the web \u2192 {permalink}" in text
    assert f'<a href="{permalink}"' in html
    assert ">Read on the web \u2192</a>" in html
    # Once, on its own line above the footer, in both parts (the footer's
    # second copy went on 2026-11-24).
    assert text.count("Read on the web") == 1 and html.count(">Read on the web") == 1
    assert (text.index("Read on the web") < text.index("\u2014" * 3)
            < text.index("Past editions:") < text.index("Unsubscribe:"))
    assert (html.index(">Read on the web") < html.index("<hr")
            < html.index(">Past editions<") < html.index(">Unsubscribe<"))


def test_no_edition_link_without_a_subscriber(monkeypatch):
    """The review preview (no unsubscribe URL) is of an edition that is not
    public yet, and the MCP / api texts are already on the web."""
    import uuid

    issue, items = _edition(2)
    issue.id = uuid.uuid4()
    for text in (
        digest.render_issue_text(issue, items),
        digest.render_issue_text(issue, items, banner="REVIEW PREVIEW"),
        digest.render_issue_text(issue, items, email_footer=False),
        digest.render_issue_html(issue, items),
    ):
        assert "Read on the web" not in text
        assert f"/archive/{issue.id}" not in text
    # ...and an edition with no id yet (never flushed) has no page to link.
    issue.id = None
    _, text, html = digest.render_issue(issue, items, "https://u/unsub")
    assert "Read or share" not in text and "Read or share" not in html
    assert "/archive/None" not in text and "/archive/None" not in html


# --- the raw-feed email -----------------------------------------------------------
#
# ~250 KB a day: Gmail clips an HTML part at about 102 KB, which hid the only
# unsubscribe link in the body.

from ai_news.raw_feed import render_raw_feed_html, render_raw_feed_text  # noqa: E402


def _raw(url, title, summary, author=None):
    return Item(url=url, title=title, summary=summary, author=author,
                relevance_score=50, categories={})


def test_raw_feed_unsubscribe_link_is_above_the_list_and_below_it():
    items = [_raw("https://e/1", "First story", "Alpha beta.")]
    unsub = "https://u/unsub?token=t"
    text = render_raw_feed_text(items, unsub)
    line = f"Unsubscribe from the raw feed: {unsub}"
    assert text.count(line) == 2
    assert text.index(line) < text.index("1. First story") < text.rindex(line)
    html = render_raw_feed_html(items, unsub)
    link = f'<a href="{unsub}"'
    assert html.count(link) == 2
    assert html.index(link) < html.index("<ol") < html.rindex(link)
    assert html.count("Unsubscribe from the raw feed</a>") == 2


def test_raw_feed_without_a_recipient_has_no_unsubscribe_line():
    items = [_raw("https://e/1", "First story", "Alpha beta.")]
    assert "Unsubscribe" not in render_raw_feed_text(items)
    assert "Unsubscribe" not in render_raw_feed_html(items)


# An X post's title IS its opening text (the adapter cuts it at 200 chars) and
# its summary is the whole post, so 226 of a day's 234 posts printed twice.

def _x_post(text, n=1):
    """An X row as the adapter stores it: the title is the post's one-line
    text cut at 200 chars on a word, the summary is the whole post."""
    title = " ".join(text.split())
    if len(title) > 200:
        title = title[:200].rsplit(" ", 1)[0] + "…"
    return _raw(f"https://x.com/someone/status/{n}", title, text, author="@someone")


def test_raw_feed_prints_a_short_x_post_once():
    post = "Evals are not ready for this.\nhttps://t.co/AbC123"
    item = _x_post(post)
    text = render_raw_feed_text([item])
    assert text.count("Evals are not ready for this.") == 1
    html = render_raw_feed_html([item])
    assert html.count("Evals are not ready for this.") == 1
    assert "<br>" not in html


def test_raw_feed_prints_a_long_x_post_once():
    """Over 200 chars the title is cut and the snippet runs ~40 chars further
    before its own cut: still the same text twice."""
    post = " ".join(f"word{i:02d}" for i in range(60))  # 419 chars
    item = _x_post(post)
    assert item.title.endswith("…") and len(item.summary) > 240
    text = render_raw_feed_text([item])
    assert text.count("word00 word01") == 1
    assert render_raw_feed_html([item]).count("word00 word01") == 1


def test_raw_feed_keeps_a_snippet_that_says_more_than_its_title():
    items = [
        # An ordinary article: the summary is different text.
        _raw("https://e/1", "Lab ships a model", "The model tops two benchmarks."),
        # A LessWrong take: the title is a ~100-char excerpt, and the snippet
        # carries well over a line of the take beyond it.
        _raw("https://www.lesswrong.com/posts/a/b?commentId=c",
             "I am worried that large agent swarms with open weight models may make…",
             "I am worried that large agent swarms with open weight models may make "
             "undisclosed lab deployments look small, and that nobody is tracking "
             "how much compute the largest of them use today."),
        # A real headline the summary happens to open with, then goes on.
        _raw("https://e/3", "Gemini 4 is here",
             "Gemini 4 is here. It is our most capable model yet, with a longer "
             "context window and lower prices across every tier."),
    ]
    text = render_raw_feed_text(items)
    html = render_raw_feed_html(items)
    for needle in ("The model tops two benchmarks.", "how much compute",
                   "our most capable model yet"):
        assert needle in text and needle in html


def test_raw_feed_never_hides_the_end_of_a_post_that_runs_past_its_title():
    """The first rule dropped a snippet that ran on from a cut title by under
    60 characters, so a 201-240 character post lost its ending (review of
    2026-11-11). The continuation prints instead, once."""
    post = ("On the public split the probe recovers the planted behaviour nearly "
            "every time, which is what the paper headlines, but on the held-out "
            "safety-relevant set the authors only describe in an appendix the "
            "recovery rate drops from 91% to 34%.")
    assert 200 < len(post) <= 240
    item = _x_post(post)
    assert item.title.endswith("…")
    for out in (render_raw_feed_text([item]), render_raw_feed_html([item])):
        assert "drops from 91% to 34%" in out
        assert out.count("On the public split") == 1
    # A summary that opens with its own headline keeps the facts it adds.
    news = _raw("https://e/9", "OpenAI releases GPT-6 mini",
                "OpenAI releases GPT-6 mini at $0.10 per MTok, open weights on Friday")
    text = render_raw_feed_text([news])
    assert "… at $0.10 per MTok, open weights on Friday" in text
    assert text.count("OpenAI releases GPT-6 mini") == 1
