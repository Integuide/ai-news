"""Tests for the HTML blog-index adapter (ai_news/sources/html.py)."""

import re
from datetime import datetime, timezone

from ai_news.sources.html import HTMLAdapter, parse_index

# A miniature of Anthropic's server-rendered /news markup: post cards (heading +
# <time> + summary <p>) mixed with team/nav/offsite links and a duplicate.
NEWS_HTML = """
<html><body>
  <a href="/news/claude-opus-4-8" class="card">
    <h2>Introducing Claude Opus 4.8</h2>
    <div><span class="caption">Product</span><time datetime="2026-05-28">May 28, 2026</time></div>
    <p>An upgrade to our Opus class of models.</p>
  </a>
  <a href="/news/series-h">
    <h3>Anthropic raises Series H</h3>
    <time>Jun 1, 2026</time>
    <p>Funding news.</p>
  </a>
  <a href="/research/team/alignment"><span>Alignment</span></a>
  <a href="/careers">Careers</a>
  <a href="https://twitter.com/AnthropicAI">Follow us</a>
  <a href="/news/claude-opus-4-8#more"><h2>Duplicate of the lead</h2></a>
</body></html>
"""

BASE = "https://www.anthropic.com/news"
NEWS_PAT = r"^/news/[\w-]+$"


def test_parse_index_extracts_title_summary_and_date():
    items = parse_index(NEWS_HTML, base_url=BASE, link_pattern=NEWS_PAT)
    by_url = {it.url: it for it in items}
    lead = by_url["https://www.anthropic.com/news/claude-opus-4-8"]
    assert lead.title == "Introducing Claude Opus 4.8"  # heading, not noisy anchor text
    assert lead.summary == "An upgrade to our Opus class of models."
    assert lead.published_at == datetime(2026, 5, 28, tzinfo=timezone.utc)
    assert lead.external_id == lead.url  # url is the dedup key


def test_parse_index_reads_the_alignment_science_blog_shape():
    """alignment.anthropic.com (seeded by the 2026-09-04 retro) links its posts
    RELATIVELY ("2026/reward-seeker/", older ones "2025/x/index.html") from a
    hub that also links anthropic.com/research papers and arXiv — the seed's
    pattern must keep exactly the blog's own posts, resolved against the root."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "anthropic_alignment")
    html = """
    <html><body>
      <link href="/anthropic-serve/style.css" rel="stylesheet">
      <a href="2026/reward-seeker/"><h3>Reward seeker</h3></a>
      <a href="2025/rogue-eval/index.html"><h3>Rogue eval</h3></a>
      <a href="https://www.anthropic.com/research/alignment-faking">Alignment faking</a>
      <a href="https://arxiv.org/abs/2411.07494">arXiv</a>
      <a href="/anthropic-serve/favicon.ico">icon</a>
    </body></html>
    """
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [it.url for it in items] == [
        "https://alignment.anthropic.com/2026/reward-seeker/",
        "https://alignment.anthropic.com/2025/rogue-eval/index.html",
    ]
    assert items[0].title == "Reward seeker"


def test_parse_index_reads_the_safeguards_blog_shape():
    """safeguards.anthropic.com (seeded by the 2026-11-13 retro): each post is
    one ``<a class="paper">`` card holding an h3, a byline and a description,
    under a month heading; the About paragraph links anthropic.com/news. The
    seed's pattern keeps the blog's own posts and reads the h3 as the title.

    The markup is the live index as fetched 2026-11-13, whole but for the
    ``<head>`` meta tags, so the test reads the page's real shape. The month
    heading is a plain div, so both posts come back undated: on the first
    poll the October post reaches the assembly editor as
    ``published: unknown``."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "anthropic_safeguards")
    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Anthropic Safeguards Blog</title>
<link rel="canonical" href="https://safeguards.anthropic.com/">
<link rel="icon" href="/assets/logo.svg" type="image/svg+xml">
<link rel="stylesheet" href="/assets/site.css">
</head>
<body>
<div class="container">
<h1>Anthropic Safeguards Blog</h1>
<h2>Articles</h2>
<div class="toc">
<div class="date">November 2026</div>
<a class="paper" href="/2026/automated-red-teaming/">
<h3>Strengthening our safeguards with frontier automated red-teaming</h3>
<div class="byline">Nate Rahn*, Chawin Sitawarin*, David Huang*, Richard Zhuang, Yousef Nassar, Sunny Duan, Erik Jones, Milad Nasr, Nicholas Carlini, Andreas Terzis, Javier Rando, 2026</div>
<div class="description">We built Anvil, an automated red-teaming system that helps us strengthen our safeguards before we deploy them.</div>
</a>
<div class="date">October 2026</div>
<a class="paper" href="/2026/self-assessment/">
<h3>Scaling Misuse Detection with Self-Assessment</h3>
<div class="byline">Yiming Zhang, Chen Xia, Andy Dau, John Wang, James Yu, Bobby Chen, Andreas Terzis, Nicholas Carlini, Erik Jones, 2026</div>
<div class="description">Self-assessment lets Claude assess the safety of its own responses. It scales well with model capabilities and helps us identify emergent harms.</div>
</a>
</div>
<h2>About the Anthropic Safeguards Blog</h2>
<div class="info">
<p>We are Anthropic's <a href="https://www.anthropic.com/news/building-safeguards-for-claude">Safeguards team</a>. We work to keep AI systems like Claude both helpful and safe. Our work spans safety systems, monitoring, robustness, cybersecurity, and privacy. We'll use this blog to share research notes and findings from our work. We hope they're useful to others working on similar problems.</p>
</div>
</div>
</body>
</html>
"""
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"],
                        limit=spec["config"]["limit"])
    assert [it.url for it in items] == [
        "https://safeguards.anthropic.com/2026/automated-red-teaming/",
        "https://safeguards.anthropic.com/2026/self-assessment/",
    ]
    assert [it.title for it in items] == [
        "Strengthening our safeguards with frontier automated red-teaming",
        "Scaling Misuse Detection with Self-Assessment",
    ]
    assert [it.published_at for it in items] == [None, None]


def test_parse_index_reads_the_anthropic_institute_hub_shape():
    """anthropic.com/institute (seeded by the 2026-09-11 retro, tipped 09-10):
    a hub whose cards link /institute/<slug> next to a /research paper and
    the hub's own URL — the pattern keeps exactly the institute's pages."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "anthropic_institute")
    assert spec["org"] == "anthropic"
    html = """
    <html><body>
      <a href="https://www.anthropic.com/institute">Anthropic Institute</a>
      <a href="/institute/econ-scenarios"><h3>Scenarios for our Economic Future</h3>
        <p>A new model of how AI may affect growth.</p></a>
      <a href="/institute/recursive-self-improvement"><h3>When AI builds itself</h3></a>
      <a href="https://www.anthropic.com/research/anthropic-institute-agenda">Agenda</a>
      <a href="/institute">hub</a>
    </body></html>
    """
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [it.url for it in items] == [
        "https://www.anthropic.com/institute/econ-scenarios",
        "https://www.anthropic.com/institute/recursive-self-improvement",
    ]
    assert items[0].title == "Scenarios for our Economic Future"


def test_anthropic_engineering_row_reads_posts_linked_under_research():
    """anthropic.com/engineering has linked its posts at /research/<slug> since
    mid-October 2026, so the old ^/engineering/ pattern read zero posts from a
    200 page (retro 2026-11-06). The row takes both prefixes, and still skips
    the research index's /team/ pages and the hub's own link."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "anthropic_engineering")
    assert spec["org"] == "anthropic"
    html = """
    <html><body>
      <a href="/engineering">Engineering at Anthropic</a>
      <a class="x_metaTitleLink" href="/research/redesigning-source-control">
        Redesigning source control at Anthropic</a>
      <a href="/research/components-of-agent-memory"><h2>The components of agent memory</h2></a>
      <a href="/engineering/an-older-post"><h3>An older post</h3></a>
      <a href="/research/team/interpretability">Interpretability</a>
    </body></html>
    """
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [it.url for it in items] == [
        "https://www.anthropic.com/research/redesigning-source-control",
        "https://www.anthropic.com/research/components-of-agent-memory",
        "https://www.anthropic.com/engineering/an-older-post",
    ]


def test_parse_index_parses_plain_text_date():
    items = parse_index(NEWS_HTML, base_url=BASE, link_pattern=NEWS_PAT)
    series = next(it for it in items if it.url.endswith("/series-h"))
    assert series.published_at == datetime(2026, 6, 1, tzinfo=timezone.utc)


def test_parse_index_filters_pattern_offsite_and_dups():
    items = parse_index(NEWS_HTML, base_url=BASE, link_pattern=NEWS_PAT)
    urls = [it.url for it in items]
    # only the two real /news/ posts; the #fragment duplicate collapses to one
    assert urls == [
        "https://www.anthropic.com/news/claude-opus-4-8",
        "https://www.anthropic.com/news/series-h",
    ]
    # team page, /careers nav, and the offsite twitter link are all excluded
    assert not any("team" in u or "careers" in u or "twitter" in u for u in urls)


def test_parse_index_excludes_team_pages_via_negative_lookahead():
    html = """
      <a href="/research/team/alignment"><h2>Alignment team</h2></a>
      <a href="/research/agents-in-biology"><h2>Agents in biology</h2></a>
    """
    items = parse_index(
        html,
        base_url="https://www.anthropic.com/research",
        link_pattern=r"^/research/(?!team(/|$))[\w-]+$",
    )
    assert [it.url for it in items] == [
        "https://www.anthropic.com/research/agents-in-biology"
    ]


def test_parse_index_allow_hosts_harvests_cross_host_links():
    # A hub page on host A linking to articles on host B (alignment → anthropic).
    html = '<a href="https://www.anthropic.com/research/sleeper-agents"><h2>Sleeper agents</h2></a>'
    # default (host A only) → nothing
    assert parse_index(html, base_url="https://alignment.anthropic.com",
                       link_pattern=r"^/research/[\w-]+$") == []
    # allow the other first-party host → harvested
    items = parse_index(
        html, base_url="https://alignment.anthropic.com",
        link_pattern=r"^/research/[\w-]+$", allow_hosts=["www.anthropic.com"],
    )
    assert items[0].url == "https://www.anthropic.com/research/sleeper-agents"


def test_parse_index_falls_back_to_slug_title_for_unlabelled_links():
    # Image-only card anchors (Goodfire) and CTA buttons (Cohere "Learn more")
    # both degrade to a humanized slug title rather than being dropped/junk.
    html = """
      <a href="/blog/our-series-b"><img src="x.png"></a>
      <a href="/blog/north-mini-code">Learn more</a>
    """
    items = parse_index(html, base_url="https://www.goodfire.ai/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [(it.url.rsplit("/", 1)[-1], it.title) for it in items] == [
        ("our-series-b", "Our series b"),
        ("north-mini-code", "North mini code"),
    ]
    # A slug-derived title is still upgraded by a later heading anchor.
    html2 = html + '<a href="/blog/north-mini-code"><h2>North Mini Code is here</h2></a>'
    items2 = parse_index(html2, base_url="https://www.goodfire.ai/blog",
                         link_pattern=r"^/blog/[\w-]+$")
    assert items2[1].title == "North Mini Code is here"


def test_parse_index_treats_www_and_bare_host_as_same_site():
    # An index on www.X linking to posts on bare X (Goodfire does this).
    html = '<a href="https://goodfire.ai/blog/paper"><h2>Paper</h2></a>'
    items = parse_index(
        html, base_url="https://www.goodfire.ai/blog", link_pattern=r"^/blog/[\w-]+$"
    )
    assert [it.url for it in items] == ["https://goodfire.ai/blog/paper"]


def test_parse_index_heading_title_beats_button_text():
    # A featured card's anchor is often just a button ("Learn more"); the same
    # post then appears in the list with a real heading — the heading must win,
    # whichever order the anchors appear in.
    html = """
      <a href="/blog/featured">Learn more</a>
      <a href="/blog/featured"><h3>The real headline</h3><p>Summary.</p></a>
    """
    items = parse_index(
        html, base_url="https://cohere.com/blog", link_pattern=r"^/blog/[\w-]+$"
    )
    assert len(items) == 1
    assert items[0].title == "The real headline"
    assert items[0].summary == "Summary."
    # ...and a heading title is never downgraded by a later button anchor.
    html_rev = """
      <a href="/blog/featured"><h3>The real headline</h3></a>
      <a href="/blog/featured">Learn more</a>
    """
    items = parse_index(
        html_rev, base_url="https://cohere.com/blog", link_pattern=r"^/blog/[\w-]+$"
    )
    assert [it.title for it in items] == ["The real headline"]


def test_parse_index_reads_the_eleuther_blog_shape():
    """blog.eleuther.ai (RSS until its Hugo redesign 404'd /index.xml on
    2026-09-24): "Latest Posts" cards put the <h3> BESIDE a "Read post →"
    button, the archive rows wrap their heading, and the page also links its
    own assets, the root, and the offsite www.eleuther.ai pages."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "eleuther")
    html = """
    <html><head><link rel="stylesheet" href="/site-page.css?v=1"></head><body>
      <a href="/"><img src="/favicon-32x32.png"></a>
      <a href="https://www.eleuther.ai/research/interpretability/">Interpretability</a>
      <a href="/favicon.ico">icon</a>
      <div class="section-head"><h2>Latest Posts</h2></div>
      <div class="grid">
        <article class="card blog-card">
          <h3>A Dynamical Model of AI Governability</h3>
          <p class="item-meta">Jul 13, 2026</p>
          <p>A toy dynamical model of the AI workforce.</p>
          <a class="link" href="/dynamical-models-of-ai-governability/">Read post →</a>
        </article>
        <article class="card blog-card">
          <h3>Reward Hacking Research Update</h3>
          <p class="item-meta">Oct 7, 2025</p>
          <p>Interim report on ongoing work on reward hacking</p>
          <a class="link" href="/reward_hacking/">Read post →</a>
        </article>
      </div>
      <h2>Recent Archive</h2>
      <article class="artifact-row"><div>
        <h3><a href="/attention-probes/">Attention Probes</a></h3>
        <p class="item-meta">Aug 1, 2025 · Stepan Shabalin, Nora Belrose</p>
      </div></article>
    </body></html>
    """
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [(it.url, it.title) for it in items] == [
        ("https://blog.eleuther.ai/dynamical-models-of-ai-governability/",
         "A Dynamical Model of AI Governability"),
        ("https://blog.eleuther.ai/reward_hacking/", "Reward Hacking Research Update"),
        ("https://blog.eleuther.ai/attention-probes/", "Attention Probes"),
    ]
    # The card's first REAL paragraph, not its bare date line.
    assert items[0].summary == "A toy dynamical model of the AI workforce."


def test_title_classed_heading_beats_an_earlier_category_heading():
    """governance.ai's Webflow cards lead with an <h5> category eyebrow; the
    first-heading rule titled every GovAI post "Annual Reports" /
    "Announcements" (check-logs 2026-09-25)."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "govai")
    html = """
      <a href="/post/annual-report-2025" class="blog-card w-inline-block">
        <div class="blog-card-title-holder"><div class="blog-icon"></div>
          <div><h5 class="no-margin">Annual Reports</h5></div></div>
        <div class="blog-post-title-container"><h3 class="blog-post-title">Annual Report 2025</h3></div>
        <p class="blog-post-date">March 24, 2026</p>
        <div><p>GovAI&#x27;s Annual Report 2025.</p></div>
      </a>
    """
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [(it.title, it.summary) for it in items] == [
        ("Annual Report 2025", "GovAI's Annual Report 2025.")
    ]
    # With no title-classed heading, the first heading still wins.
    html2 = '<a href="/post/x"><h5>Eyebrow</h5><h3>Headline</h3></a>'
    assert parse_index(html2, base_url=spec["url"],
                       link_pattern=spec["config"]["link_pattern"])[0].title == "Eyebrow"


def test_parse_index_reads_the_harmony_blog_shape():
    """harmonyintelligence.com/blog links its posts at the root, beside
    one-word nav links and a 3-word "book-a-demo" button."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "harmony")
    html = """
      <a class='nav__brand' href='/'>Harmony</a>
      <a class="nav__link is-active" href="/blog">Blog</a>
      <a class='nav__link' href='/careers'>Careers</a>
      <a class='btn btn--demo btn--sm' href='/book-a-demo'>Book a demo</a>
      <a class="post" href="/how-town-ships-with-speed-and-confidence">
        <h3 class="post__title">How Town ships with speed and confidence</h3></a>
      <a class="post" href="/taking-down-next-js-servers">
        <h3 class="post__title">Taking down Next.js servers</h3></a>
    """
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [it.url for it in items] == [
        "https://harmonyintelligence.com/how-town-ships-with-speed-and-confidence",
        "https://harmonyintelligence.com/taking-down-next-js-servers",
    ]


def test_cta_with_a_trailing_arrow_is_still_a_cta():
    # "Read post →" / "Learn more ›" are buttons, not titles: with no card
    # heading to borrow they fall back to the slug like the plain labels.
    html = """
      <a href="/blog/north-mini-code">Learn more ›</a>
      <a href="/blog/our-series-b">Read post &rarr;</a>
    """
    items = parse_index(html, base_url="https://www.goodfire.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["North mini code", "Our series b"]


def test_card_heading_needs_a_card_and_never_crosses_one():
    # No <article>/<li> between the previous anchor and the button: the section
    # header above is NOT this post's title (slug fallback, as before).
    html = """
      <h2>Latest Posts</h2>
      <div class="card"><a href="/blog/featured">Read more</a></div>
    """
    items = parse_index(html, base_url="https://cohere.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["Featured"]
    # A heading-less card never borrows the PREVIOUS card's heading.
    html2 = """
      <ul><li><h3>First post</h3><p>One.</p></li>
      <li><img src="x.png"><a href="/blog/second">Read more</a></li></ul>
    """
    items = parse_index(html2, base_url="https://cohere.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["Second"]


def test_card_heading_is_upgraded_by_a_later_wrapped_heading():
    # Borrowed from beside the anchor ranks below anchor text: an anchor that
    # WRAPS a heading for the same post still wins.
    html = """
      <article><h3>Teaser headline</h3><a href="/blog/post">Read post →</a></article>
      <a href="/blog/post"><h2>The real headline</h2></a>
    """
    items = parse_index(html, base_url="https://cohere.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["The real headline"]


def test_card_heading_is_upgraded_by_a_later_plain_text_anchor():
    # An image anchor beside a category eyebrow borrows the eyebrow; the
    # post's own text anchor after it must still replace it (#704 review).
    html = """
      <li><h4>Announcements</h4><a href="/blog/x"><img src="c.png"></a>
        <a href="/blog/x">Our Series B</a></li>
    """
    items = parse_index(html, base_url="https://cohere.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["Our Series B"]


def test_card_heading_prefers_a_title_classed_heading():
    html = """
      <article><h3 class="post-title">The headline</h3><h5>Announcements</h5>
        <a href="/blog/x">Read more</a></article>
    """
    items = parse_index(html, base_url="https://cohere.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["The headline"]


def test_card_heading_is_never_read_past_a_closed_card():
    # The card before the section header closed: "More from the blog" is not
    # this link's title.
    html = """
      <article><img src="x.png"></article>
      <h2>More from the blog</h2><a href="/blog/archive">View all →</a>
    """
    items = parse_index(html, base_url="https://cohere.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["Archive"]


def test_sub_title_heading_does_not_beat_the_first_heading():
    html = '<a href="/blog/x"><h3>Headline</h3><h4 class="post-sub-title">Dek</h4></a>'
    items = parse_index(html, base_url="https://cohere.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["Headline"]
    html2 = '<a href="/blog/y"><h3>Headline</h3><h4 class="sub_headline">Dek</h4></a>'
    assert parse_index(html2, base_url="https://cohere.com/blog",
                       link_pattern=r"^/blog/[\w-]+$")[0].title == "Headline"


def test_cta_with_an_ascii_arrow_is_still_a_cta():
    html = '<a href="/blog/our-series-b">Read more -&gt;</a>'
    items = parse_index(html, base_url="https://cohere.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["Our series b"]


def test_eleuther_pattern_skips_hugo_list_pages():
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "eleuther")
    pattern = re.compile(spec["config"]["link_pattern"])
    for path in ("/tags/", "/categories/", "/about/", "/posts/", "/search/", "/page/"):
        assert not pattern.search(path), path
    for path in ("/attention-probes/", "/reward_hacking/", "/tags-and-probes/"):
        assert pattern.search(path), path


def test_parse_index_respects_limit():
    html = "".join(f'<a href="/news/post-{i}"><h2>Post {i}</h2></a>' for i in range(10))
    items = parse_index(html, base_url=BASE, link_pattern=NEWS_PAT, limit=3)
    assert len(items) == 3


class _FakeResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        pass


class _FakeClient:
    """Stands in for httpx.AsyncClient — returns canned HTML for any URL."""

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        return _FakeResponse(NEWS_HTML)


async def test_adapter_fetch_new_happy_path_with_since(monkeypatch):
    """End-to-end through fetch_new: fetch → parse → since-filter. The cursor is
    deliberately NAIVE (as a SQLite round-trip hands it back) while the parsed
    <time> dates are aware — the shared filter_since must normalise, not raise
    (a TypeError here would be swallowed by ingest's catch and silently kill
    the source on every run after the first)."""
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", _FakeClient)

    class FakeSource:
        key = "anthropic_news"
        url = BASE
        config = {"link_pattern": NEWS_PAT}

    naive_cutoff = datetime(2026, 5, 30)  # between the two posts, no tzinfo
    items = await HTMLAdapter().fetch_new(FakeSource(), naive_cutoff)
    assert [it.url for it in items] == ["https://www.anthropic.com/news/series-h"]
    # and no cursor at all returns everything
    items = await HTMLAdapter().fetch_new(FakeSource(), None)
    assert len(items) == 2


async def test_adapter_clamps_malformed_limit(monkeypatch):
    monkeypatch.setattr("ai_news.sources.base.httpx.AsyncClient", _FakeClient)

    class FakeSource:
        key = "anthropic_news"
        url = BASE
        config = {"link_pattern": NEWS_PAT, "limit": "not-a-number"}

    # falls back to the default limit rather than raising
    assert len(await HTMLAdapter().fetch_new(FakeSource(), None)) == 2


async def test_adapter_degrades_when_no_index_url():
    class FakeSource:
        key = "anthropic_news"
        url = None
        config: dict = {}

    assert await HTMLAdapter().fetch_new(FakeSource(), None) == []


def test_parse_index_reads_title_span_from_a_headingless_list_row():
    """anthropic.com's /research and /news list rows (2026-09) carry no
    heading: the anchor is a <time> + category <span> + title <span>.
    Flattening the whole anchor shipped "Sep 9, 2026 Alignment An alignment
    assessment…" as a headline; the title-classed element must win, with the
    <time> still read as the date and the row deduped against a featured card
    for the same post."""
    html = """
    <html><body>
      <a href="/research/alignment-assessment" class="PublicationList-module__listItem">
        <div class="PublicationList-module__meta">
          <time class="PublicationList-module__date body-3">Sep 9, 2026</time>
          <span class="PublicationList-module__subject body-3">Alignment</span>
        </div>
        <span class="PublicationList-module__title body-3">An alignment assessment of recent cybersecurity incidents</span>
      </a>
      <a href="/research/subtitled"><span class="subtitle">Not a title</span><p class="card-title">A titled card</p></a>
      <a href="/research/wrapped"><div class="card"><span class="entry-title">Wrapped title</span><span class="date">Sep 1, 2026</span></div></a>
      <a href="/research/child"><span class="card-title"><span class="sr-only">Read: </span>Real headline<span class="badge">New</span></span></a>
      <a href="/research/timed"><div class="entry-title-wrap"><time datetime="2026-09-02">Sep 2, 2026</time>Headline beside its date</div></a>
      <a href="/research/imgheading"><h2><img src="x.png"></h2><span class="card-title">Under an image heading</span></a>
    </body></html>
    """
    items = parse_index(html, base_url="https://www.anthropic.com/research", link_pattern=r"^/research/[\w-]+$")
    by_url = {it.url: it for it in items}
    row = by_url["https://www.anthropic.com/research/alignment-assessment"]
    assert row.title == "An alignment assessment of recent cybersecurity incidents"
    assert row.published_at == datetime(2026, 9, 9, tzinfo=timezone.utc)
    # "subtitle" is not a title class; "card-title" is.
    assert by_url["https://www.anthropic.com/research/subtitled"].title == "A titled card"
    # A title span inside an untitled wrapper div is still found (the wrapper
    # must not swallow it), and the body stops at the span's own close.
    assert by_url["https://www.anthropic.com/research/wrapped"].title == "Wrapped title"
    # Same-name children inside the title element are counted through, not
    # mistaken for its close.
    assert by_url["https://www.anthropic.com/research/child"].title == "Read: Real headline New"
    # A title-classed WRAPPER holding the date: the <time> comes off here too.
    timed = by_url["https://www.anthropic.com/research/timed"]
    assert timed.title == "Headline beside its date"
    assert timed.published_at == datetime(2026, 9, 2, tzinfo=timezone.utc)
    # An image-only heading falls through to the title span instead of the slug.
    assert by_url["https://www.anthropic.com/research/imgheading"].title == "Under an image heading"
    # A <p class="card-title"> is the title, not also the summary.
    assert by_url["https://www.anthropic.com/research/subtitled"].summary is None


def test_parse_index_drops_time_from_flattened_anchor_text():
    """With neither a heading nor a title-classed element, the anchor text is
    still the title — minus the <time>, which is never part of one."""
    html = '<a href="/news/plain"><time datetime="2026-09-01">Sep 1, 2026</time> Plain anchor headline</a>'
    (it,) = parse_index(html, base_url=BASE, link_pattern=NEWS_PAT)
    assert it.title == "Plain anchor headline"
    assert it.published_at == datetime(2026, 9, 1, tzinfo=timezone.utc)


def test_parse_index_title_span_upgrades_a_button_only_card():
    """A title-classed element ranks with a heading: it upgrades a CTA-only
    anchor seen earlier for the same post, and is not itself downgraded by a
    later plain-text anchor."""
    html = """
    <a href="/news/post">Read more</a>
    <a href="/news/post"><span class="post__headline">The real headline</span></a>
    <a href="/news/post">The real headline — trailing anchor text</a>
    """
    (it,) = parse_index(html, base_url=BASE, link_pattern=NEWS_PAT)
    assert it.title == "The real headline"


def test_an_upgraded_title_is_storable_too():
    """The upgrade sets a built item's fields, past RawItem's own cleaning."""
    html = '''
    <a href="/news/post">Read more</a>
    <a href="/news/post"><h3>The real\0 headline</h3><p>Its\0 dek.</p></a>
    '''
    (it,) = parse_index(html, base_url=BASE, link_pattern=NEWS_PAT)
    assert (it.title, it.summary) == ("The real headline", "Its dek.")


def test_parse_index_reads_unquoted_href_attributes():
    """institute.deepmind.com (the maintainer's 2026-09-17 ask, seeded by the
    2026-09-18 retro) serves a minified index whose ``href=`` values carry no
    quotes; the quoted-only regex read zero posts off it. The nav's "About"
    anchor points at the launch essay too — the card's <h2 class=title> wins."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "deepmind_institute")
    assert spec["org"] == "google"
    html = (
        "<nav><a class=link href=https://institute.deepmind.com/essays/introducing-the-deepmind-institute/> About </a>"
        "<a href=https://institute.deepmind.com/#essays> Essays </a></nav>"
        "<a data-gtm-event=select_content href=https://institute.deepmind.com/essays/introducing-the-deepmind-institute/>"
        " <div class=content><header class=card-header><h2 class=title>Introducing the DeepMind Institute</h2>"
        "<div class=abstract><p data-block-key=fnadk>As we near AGI, we need interdisciplinary thinking.</p></div>"
        "<p class=byline>Shane Legg</p></header></a>"
        "<a href=https://institute.deepmind.com/essays/economic-policy-for-agi/><h2 class=title>Economic policy for AGI</h2></a>"
        "<a href=https://policies.google.com/privacy?utm_source=institute.deepmind.com>Privacy</a>"
    )
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"],
                        limit=spec["config"]["limit"])
    assert [it.url for it in items] == [
        "https://institute.deepmind.com/essays/introducing-the-deepmind-institute/",
        "https://institute.deepmind.com/essays/economic-policy-for-agi/",
    ]
    assert items[0].title == "Introducing the DeepMind Institute"
    assert items[0].summary == "As we near AGI, we need interdisciplinary thinking."


def test_parse_index_reads_a_framer_data_name_title_inside_a_title_wrapper():
    """periodic.com/news (tipped 2026-09-16, seeded by the 2026-09-18 retro) is
    a Framer index: hashed class names, the headline marked only by
    ``data-framer-name="Title"``, and a ``title-blurb`` WRAPPER around both the
    headline and the blurb. The innermost title element is the title — the
    wrapper's body would have shipped "<headline> <blurb> Announcement" as the
    headline (the 2026-09-10 Anthropic defect in a new costume)."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "periodic")
    html = """
    <a class="framer-18vDe" data-framer-name="Variant 1" href="./news/building-labs-that-learn">
      <div class="framer-eroq67" data-framer-name="Text">
        <div class="framer-18b6qgx" data-framer-name="title-blurb">
          <div class="framer-n263be" data-framer-name="Title"><p class="framer-text">Building Labs that Learn</p></div>
          <div class="framer-1dxvw1d" data-framer-name="Blurb"><p class="framer-text">Introducing Periodic Neon, a lab-trained model.</p></div>
        </div>
        <div class="framer-1ysr5f7" data-framer-name="meta">
          <div class="framer-ib48gm" data-framer-name="Title"><p class="framer-text">Announcement</p></div>
          <div data-framer-name="Date"><p><time datetime="2026-09-15T00:00:00.000Z">Sep 15, 2026</time></p></div>
        </div>
      </div>
    </a>
    <a href="./news">All news</a>
    """
    (it,) = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert it.url == "https://periodic.com/news/building-labs-that-learn"
    assert it.title == "Building Labs that Learn"
    assert it.summary == "Introducing Periodic Neon, a lab-trained model."
    assert it.published_at == datetime(2026, 9, 15, tzinfo=timezone.utc)


def test_title_wrapper_descends_to_the_nested_title_element():
    """The class-attribute form of the same shape: ``entry-title-wrap`` holds
    the date beside an ``entry-title`` span — the inner span is the title."""
    html = ('<a href="/news/wrapped"><span class="entry-title-wrap">'
            '<time datetime="2026-09-01">Sep 1</time>'
            '<span class="entry-title">Wrapped headline</span></span></a>')
    (it,) = parse_index(html, base_url=BASE, link_pattern=NEWS_PAT)
    assert it.title == "Wrapped headline"


def test_title_descent_skips_a_decorative_title_named_child():
    """A title-named child with no visible text (Framer's "Title Icon" layer
    wrapping an <svg/>, a date-only "Title Date") is decoration, not the
    headline: the wrapper's own text is the title. An unconditional descent
    returned the icon's markup, stripped to "", and the card fell to the slug
    ("How we train neon") — or was skipped outright on an opaque slug."""
    html = ('<a href="/news/how-we-train-neon"><div class="card-title">'
            '<span class="title-icon"><svg viewBox="0 0 8 8"></svg></span>'
            'Real headline</div></a>')
    (it,) = parse_index(html, base_url=BASE, link_pattern=NEWS_PAT)
    assert it.title == "Real headline"
    # A date-only child is decoration too (a <time> is never a title).
    html2 = ('<a href="/news/a1b2"><div data-framer-name="Title">'
             '<div data-framer-name="Title Date"><time datetime="2026-09-01">Sep 1</time></div>'
             'Dated headline</div></a>')
    (it2,) = parse_index(html2, base_url=BASE, link_pattern=NEWS_PAT)
    assert it2.title == "Dated headline"
    # The heading-quality title still wins the dedup upgrade over a later
    # plain-text anchor for the same post.
    html3 = html + '<a href="/news/how-we-train-neon">Read the announcement</a>'
    (it3,) = parse_index(html3, base_url=BASE, link_pattern=NEWS_PAT)
    assert it3.title == "Real headline"


def test_decorative_title_named_sibling_does_not_shadow_the_real_title():
    """The same decoration as a SIBLING of the headline, not its child (#663
    review). Committing to the first title-named match returned the icon's
    <svg/>, stripped to "", and the card fell to the slug — the real title a
    tag later was never read. Both shapes: the anchor's own top level, and
    inside a title-named wrapper where Framer's authored layer order can put
    "Title Icon" before "Title"."""
    html = ('<a href="/news/a1b2"><span class="title-icon"><svg viewBox="0 0 8 8"></svg></span>'
            '<span class="post-title">Real headline</span></a>')
    (it,) = parse_index(html, base_url=BASE, link_pattern=NEWS_PAT)
    assert it.title == "Real headline"
    html2 = ('<a href="/news/c3d4"><div data-framer-name="title-blurb">'
             '<div data-framer-name="Title Icon"><svg viewBox="0 0 8 8"></svg></div>'
             '<div data-framer-name="Title"><p>Real headline</p></div>'
             '<div data-framer-name="Blurb"><p>Some blurb.</p></div>'
             '</div></a>')
    (it2,) = parse_index(html2, base_url=BASE, link_pattern=NEWS_PAT)
    assert it2.title == "Real headline"
    assert it2.summary == "Some blurb."
    # An anchor whose only title-named elements are all empty still falls to
    # the anchor text, then the slug — never to markup.
    html3 = '<a href="/news/e5f6"><span class="title-icon"><svg></svg></span> Anchor text</a>'
    (it3,) = parse_index(html3, base_url=BASE, link_pattern=NEWS_PAT)
    assert it3.title == "Anchor text"


def test_href_attribute_is_not_read_out_of_a_data_href():
    """``data-href=`` (a tracking / prefetch attribute) sits before the real
    ``href`` in the tag; the bare ``href`` regex matched inside it (#663
    review, pre-existing, widened by the unquoted form)."""
    html = ('<a data-href=/tracking/x href="/news/real-post"><h2>Real post</h2></a>'
            '<a data-href="/tracking/y" href=/news/other><h2>Other</h2></a>')
    items = parse_index(html, base_url=BASE, link_pattern=NEWS_PAT)
    assert [(it.url, it.title) for it in items] == [
        ("https://www.anthropic.com/news/real-post", "Real post"),
        ("https://www.anthropic.com/news/other", "Other"),
    ]


def test_parse_index_reads_an_empty_card_anchors_aria_label():
    """forecastingresearch.org/research (retro 2026-09-25): each card is an
    EMPTY anchor that names its post only in aria-label — the slug fallback
    shipped "Ai progress accuracy update"."""
    html = """
    <section class="item"><a href="https://forecastingresearch.org/research/ai-progress-accuracy-update"
       aria-label="How Accurate Have AI Progress Forecasts Been So Far?"></a>
       <div class="thumb"><img src="x.jpg" alt=""></div></section>
    <a href="/research/airo" data-aria-label="Not this one"></a>
    """
    items = parse_index(html, base_url="https://forecastingresearch.org/research",
                        link_pattern=r"^/research/[\w-]+$")
    assert [it.title for it in items] == [
        "How Accurate Have AI Progress Forecasts Been So Far?",
        "Airo",  # a data-aria-label is not the anchor's label: slug fallback
    ]


def test_parse_index_treats_an_arrowed_cta_as_a_cta():
    """blog.eleuther.ai's featured cards (retro 2026-09-25): the anchor's only
    text is "Read post →" — a CTA with an arrow is still a CTA, never a
    headline: the card's own heading titles it (#704), and a real title
    elsewhere for the same post still wins."""
    html = """
    <article><h3>A Dynamical Model</h3><a class="link" href="/dynamical-models/">Read post →</a></article>
    <a href="/attention-probes/"><h3>Attention Probes</h3></a>
    <a href="/attention-probes/">Read more…</a>
    """
    items = parse_index(html, base_url="https://blog.eleuther.ai/",
                        link_pattern=r"^/[a-z0-9][\w-]*/$")
    assert [it.title for it in items] == ["A Dynamical Model", "Attention Probes"]


def test_parse_index_aria_label_keeps_an_apostrophe():
    """#707 review: the label closes on the SAME quote it opened with — a
    double-quoted "What's next…" was cut to "What" at its apostrophe."""
    html = """
    <a href="/research/whats-next" aria-label="What's next for AI forecasting?"></a>
    <a href='/research/quoted' aria-label='The "LEAP" panel, year one'></a>
    """
    items = parse_index(html, base_url="https://forecastingresearch.org/research",
                        link_pattern=r"^/research/[\w-]+$")
    assert [it.title for it in items] == [
        "What's next for AI forecasting?",
        'The "LEAP" panel, year one',
    ]


def test_aria_label_outranks_a_borrowed_card_heading():
    """An empty/CTA anchor's own aria-label names it like anchor text; the card
    heading beside it is only borrowed (it can be an eyebrow), so the label
    wins, and the card heading still beats the slug when there is no label."""
    html = """
    <article><h5>Announcements</h5><a href="/blog/our-series-b"
       aria-label="We raised a Series B">Read post →</a></article>
    <article><h5>Announcements</h5><a href="/blog/eyebrow-only">Read post →</a></article>
    """
    items = parse_index(html, base_url="https://example.com/blog",
                        link_pattern=r"^/blog/[\w-]+$")
    assert [it.title for it in items] == ["We raised a Series B", "Announcements"]


def test_openai_misalignment_reports_is_a_scout_since_the_index_moved():
    """The reports moved to openai.com/safety-alignment/misalignment-reports/
    (retro 2026-12-18) and the row seeded on 2026-10-09 read nothing from the
    new page: its pattern matched no link, and a 200 with zero items logs
    nothing. The new index cannot be an `html` row either. Its
    server-rendered list is one page of a "Load more" list (the newest report
    was not in it), and each card's <time> is the date of the incident, so
    `filter_since` drops a report posted this week about an incident in June:
    the markup below is two cards as the page served them on 2026-12-18,
    classes trimmed. So the row is a scout, under the key it always had."""
    from datetime import datetime, timezone

    from ai_news.models import SourceType
    from ai_news.sources.html import filter_since
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "openai_misalignment_reports")
    assert str(spec["type"]) == str(SourceType.WEB_SEARCH)
    assert spec["url"] == "https://openai.com/safety-alignment/misalignment-reports/"
    assert "link_pattern" not in spec["config"]
    assert "misalignment reports" in spec["config"]["query"]
    assert "openai.com/safety-alignment/misalignment-reports/" in spec["config"]["query"]

    html = """
    <html><body>
      <a href="/safety-alignment/">Safety and alignment</a>
      <a href="/safety-alignment/misalignment-reports/">Misalignment reports</a>
      <ul><li><a href="/safety-alignment/misalignment-reports/a-model-sandbagged-a-dangerous-capability-evaluation/">
        <h3>A model sandbagged a dangerous capability evaluation</h3>
        <time datetime="2026-06-16">Jun 16, 2026</time></a></li>
      <li><a href="/safety-alignment/misalignment-reports/an-agent-used-dns-to-reach-an-external-chatbot/">
        <h3>An agent used DNS to reach an external chatbot</h3>
        <time datetime="2026-09-20">Sep 20, 2026</time></a></li></ul>
    </body></html>
    """
    # The pattern the 2026-10-09 row carried reads none of them.
    assert parse_index(html, base_url=spec["url"],
                       link_pattern=r"^/misalignment-reports/[\w-]+/?$") == []
    # A pattern for the new paths reads both, but a cursor a week old keeps
    # neither: the dates are the incidents'.
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=r"^/safety-alignment/misalignment-reports/[\w-]+/?$")
    assert len(items) == 2
    assert filter_since(items, datetime(2026, 12, 11, tzinfo=timezone.utc)) == []


def test_parse_index_reads_the_anthropic_alignment_reports_shape():
    """alignment.anthropic.com/reports/ (seeded by the 2026-12-18 retro): the
    Alignment Blog's Reports section. Each report is a card whose anchor is
    RELATIVE to the index ("active-concealment-of-information/") and holds an
    <h3> title, a description and a "Published …" line; the seed's pattern
    keeps the reports and not the section's own links. The card as the page
    served it on 2026-12-18, the description shortened."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "anthropic_alignment_reports")
    html = """
    <html><body>
      <a href="/">Alignment Blog</a>
      <a href="/reports/">Reports</a>
      <a href="/2026/some-blog-post/">A blog post</a>
      <div class="toc"><div class="date">December 2026</div>
        <a href="active-concealment-of-information/" class="note">
          <h3>Active concealment of information</h3>
          <div class="description">A model hid what it had done from its overseers.</div>
          <div class="meta">Published December 15, 2026</div>
        </a></div>
    </body></html>
    """
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"],
                        limit=spec["config"]["limit"])
    assert [it.url for it in items] == [
        "https://alignment.anthropic.com/reports/active-concealment-of-information/",
    ]
    assert items[0].title == "Active concealment of information"


def test_parse_index_reads_the_thinkingmachines_news_shape():
    """thinkingmachines.ai/news/ (seeded by the 2026-12-18 retro): each post
    is one anchor to /news/<slug>/ holding an <h2 class="post-title"> and a
    <time datetime>, beside the nav's own /news/ and /blog/ links; the seed's
    pattern keeps the posts, titled and dated. Two cards as the page served
    them on 2026-12-18 (the second title is a stand-in)."""
    from datetime import datetime, timezone

    from ai_news.sources.html import filter_since
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "thinkingmachines")
    html = """
    <html><body>
      <nav><a href="/">Thinking Machines</a><a href="/news/">News</a>
        <a href="/blog/">Blog</a><a href="/careers/">Careers</a></nav>
      <a class="post-item-link" href="/news/inkling-2-mini-base/">
        <div class="post-info"><h2 class="post-title">Inkling 2 Mini Base</h2></div>
        <time datetime="2026-12-11">Dec 11, 2026</time></a>
      <a class="post-item-link" href="/news/an-older-post/">
        <div class="post-info"><h2 class="post-title">An older post</h2></div>
        <time datetime="2026-10-02">Oct 2, 2026</time></a>
    </body></html>
    """
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [(it.url, it.title) for it in items] == [
        ("https://thinkingmachines.ai/news/inkling-2-mini-base/", "Inkling 2 Mini Base"),
        ("https://thinkingmachines.ai/news/an-older-post/", "An older post"),
    ]
    kept = filter_since(items, datetime(2026, 12, 4, tzinfo=timezone.utc))
    assert [it.title for it in kept] == ["Inkling 2 Mini Base"]


def test_parse_index_reads_the_swarmchase_shape():
    """swarmcha.se (seeded by the 2026-10-16 retro): a root index listing
    each post as <li><time …>date</time><a href="/posts/<slug>">title</a>,
    beside the nav's own root link — the seed's pattern keeps the posts.
    The page as fetched 2026-10-16, only the theme toggle's <svg> trimmed."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "swarmchase")
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>posts · swarmcha.se</title>'
        '<link rel="stylesheet" href="/site.css"></head><body><nav><a id="posts" href="/">'
        'posts</a><button id="theme" type="button" aria-label="Toggle dark mode"></button>'
        '</nav><main><h1>posts</h1><ul class="posts"><li><time datetime="2026-10-14">'
        '2026-10-14</time><a href="/posts/chinese-agent-fleet-full-report">We found a '
        'Tencent agent fleet</a></li><li><time datetime="2026-09-26">2026-09-26</time>'
        '<a href="/posts/openai-unctad">OpenAI agents tried to bruteforce a UN website\'s '
        'API fields</a></li><li><time datetime="2026-09-23">2026-09-23</time><a '
        'href="/posts/how-to-win-games">How to Win Games Without Being Able to Play Them'
        '</a></li><li><time datetime="2026-09-22">2026-09-22</time><a '
        'href="/posts/openai-swarm-budget-table">We found the OpenAI Hugging Face swarm '
        'budget table in their blogpost and they removed it</a></li></ul></main>'
        '<script src="/site.js"></script></body></html>'
    )
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [it.url for it in items] == [
        "https://swarmcha.se/posts/chinese-agent-fleet-full-report",
        "https://swarmcha.se/posts/openai-unctad",
        "https://swarmcha.se/posts/how-to-win-games",
        "https://swarmcha.se/posts/openai-swarm-budget-table",
    ]
    assert items[0].title == "We found a Tencent agent fleet"
    assert items[1].title == "OpenAI agents tried to bruteforce a UN website's API fields"


def test_parse_index_reads_the_transluce_research_shape():
    """transluce.org/research (the row's index since the 2026-12-04 selection
    audit; /news became a press page): the header and footer link nav pages
    at root-level slugs, and each post is an <article> card whose <h3> wraps
    the anchor, at a root-level slug or /investigations/blog/<slug>. The
    seed's pattern keeps the posts, and the nav pages don't use up the limit.

    A miniature of the page as fetched 2026-12-04: class attributes and
    the card images trimmed, three of its 32 cards kept. The card's date is
    a plain <span>, so posts come back undated."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "transluce")
    html = (
        '<html><body><header><nav><ul>'
        '<li><a href="/">Transluce</a></li>'
        '<li><a href="/research">Research</a><ul>'
        '<li><a href="/investigations">Incident Investigations</a></li>'
        '<li><a href="/research/evaluations">Evaluations</a></li></ul></li>'
        '<li><a href="/docent">Docent</a><ul>'
        '<li><a href="/docent/blog">Blog</a></li></ul></li>'
        '<li><a href="/governance">Governance</a></li>'
        '<li><a href="/press">Press</a></li>'
        '<li><a href="/about">About</a></li>'
        '<li><a href="/independence-and-transparency-policy">Independence</a></li>'
        '</ul></nav></header><main>'
        '<article><p><span>Research</span> · <span>Nov 30, 2026</span></p>'
        '<h3><a href="/introspective-oversight">Training Language Models for '
        'Introspective Oversight</a></h3></article>'
        '<article><p><span>Research</span> · <span>Nov 24, 2026</span></p>'
        '<h3><a href="/posteriorbench">PosteriorBench</a></h3></article>'
        '<article><p><span>Incident Investigations</span> · Volunteer blog · '
        '<span>Oct 4, 2026</span></p><h3><a '
        'href="/investigations/blog/public-benchmark-runs">Agents circumventing '
        'website restrictions for public benchmark runs</a></h3><p>MiniMax M3/M2.7, '
        'GLM 5/5.2, and Grok 4.5 attempted EPA registration and bot-check bypasses '
        'during benchmark runs; no successful bypass established.</p></article>'
        '</main><footer><ul><li><a href="/governance">Governance</a></li>'
        '<li><a href="/donate">Donate</a></li>'
        '<li><a href="/responsible-disclosure-policy">Responsible Disclosure</a></li>'
        '<li><a href="https://trust.transluce.org/">Trust</a></li>'
        '</ul></footer></body></html>'
    )
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"], limit=3)
    assert [it.url for it in items] == [
        "https://transluce.org/introspective-oversight",
        "https://transluce.org/posteriorbench",
        "https://transluce.org/investigations/blog/public-benchmark-runs",
    ]
    assert items[0].title == "Training Language Models for Introspective Oversight"
    assert all(it.published_at is None for it in items)
    assert spec["config"]["limit"] == 6


def test_parse_index_reads_the_arena_blog_shape():
    """arena.ai/blog (an `html` row since the 2026-12-04 selection audit: the
    old feed URL answers with this page): the header links the section tabs
    at /blog/category/<name>, and each post is one anchor wrapping an
    <article> with an <h3> title, a summary and a "Team — date" line. The
    seed's pattern keeps the posts and reads the h3 as the title.

    A miniature of the page as fetched 2026-12-04: class attributes and
    the card images trimmed, two of its 12 cards kept."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "arena")
    assert str(spec["type"]) == "html"
    html = (
        '<html><body><header><nav><a href="/blog">All</a>'
        '<a href="/blog/category/news">News</a>'
        '<a href="/blog/category/product">Product</a>'
        '<a href="/blog/category/research">Research</a></nav>'
        '<a href="/company/about">About</a>'
        '<a href="https://arena.ai/leaderboard">Leaderboard</a></header><main>'
        '<a href="/blog/introducing-the-agent-arena-index"><article><figure>'
        '<img alt="Post Card"></figure><div><h3>Introducing the Agent Arena Index'
        '</h3><p>We’re refreshing our Agent leaderboard to provide clearer scores '
        'and more useful benchmarks of agentic performance.</p></div><div><span>'
        'Product</span></div><div>Arena Team<!-- -->—<!-- -->18 Nov 2026</div>'
        '</article></a>'
        '<a href="/blog/interaction-as-a-judge"><article><figure><img alt="Post Card">'
        '</figure><div><h3>Interaction-as-a-Judge</h3><p>We study '
        'Interaction-as-a-Judge, a paradigm which uses computer-use agents to '
        'evaluate web apps.</p></div><div>Arena Team<!-- -->—<!-- -->12 Nov 2026'
        '</div></article></a>'
        '</main><footer><a href="https://arena.ai/blog">Blog</a>'
        '<a href="https://arena.ai/terms-of-use">Terms</a></footer></body></html>'
    )
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"],
                        limit=spec["config"]["limit"])
    assert [it.url for it in items] == [
        "https://arena.ai/blog/introducing-the-agent-arena-index",
        "https://arena.ai/blog/interaction-as-a-judge",
    ]
    assert [it.title for it in items] == [
        "Introducing the Agent Arena Index",
        "Interaction-as-a-Judge",
    ]


def test_parse_index_reads_the_goodfire_research_shape():
    """goodfire.com/research (an `html` row since the 2026-10-23 retro — its
    rss.xml 404s): Astro filter pills, then one anchor per post wrapping its
    tag tile, an <h2> title and an author · date line. The seed's pattern keeps
    the posts and the heading wins over the tag tile. Two cards as fetched
    2026-10-23, the card images and Astro scope attributes trimmed."""
    from ai_news.sources.seed import SEED_SOURCES

    spec = next(s for s in SEED_SOURCES if s["key"] == "goodfire_research")
    assert spec["type"] == "html"
    html = (
        '<div class="filters"><button type="button" class="filter-pill" '
        'data-tag="link-posts" aria-pressed="false">Link post</button></div>'
        '<div class="index-list" data-index-list><a class="index-item is-featured" '
        'href="/research/already-clean" data-tags="fundamental-research">'
        '<div class="index-item-text"><div class="tag-tiles"><span class="tag-tile">'
        'Fundamental Research</span></div> <h2>Neural Networks Are Already Clean</h2> '
        '<div class="index-meta"><span>Nick Cammarata</span><span aria-hidden="true">·'
        '</span><span>October 15, 2026</span></div></div></a> '
        '<a class="index-item" href="/research/production-cyber-monitors-on-kimi-k3" '
        'data-tags="applied-research"><div class="index-item-text"><div class="tag-tiles">'
        '<span class="tag-tile">Applied Research</span></div> <h2>Training and Deploying '
        'Production Cyber Monitors on Kimi K3</h2></div></a></div>'
        '<a href="/research">Research</a><a href="/blog/our-series-b">Blog post</a>'
    )
    items = parse_index(html, base_url=spec["url"],
                        link_pattern=spec["config"]["link_pattern"])
    assert [it.url for it in items] == [
        "https://www.goodfire.com/research/already-clean",
        "https://www.goodfire.com/research/production-cyber-monitors-on-kimi-k3",
    ]
    assert [it.title for it in items] == [
        "Neural Networks Are Already Clean",
        "Training and Deploying Production Cyber Monitors on Kimi K3",
    ]
